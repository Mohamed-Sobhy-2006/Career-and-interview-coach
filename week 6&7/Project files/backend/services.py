from pathlib import Path
import json
import logging
import os
import re

#from openai import OpenAI

from dotenv import load_dotenv
from pydantic import ValidationError
from pypdf import PdfReader
from docx import Document

from groq import Groq
from google import genai
from huggingface_hub import InferenceClient

from langchain_text_splitters import RecursiveCharacterTextSplitter

import chromadb
from sentence_transformers import SentenceTransformer

try:
    from .models import CareerAdviceAnalysis, ResumeAnalysis
except ImportError:
    from models import CareerAdviceAnalysis, ResumeAnalysis


# ============================================================
# Configuration
# ============================================================

BASE_DIR = Path(__file__).resolve().parent
ENV_PATH = BASE_DIR.parent / ".env"
load_dotenv(dotenv_path=ENV_PATH, override=False)

LLM_PROVIDER = os.getenv("LLM_PROVIDER", "groq").strip().lower()
GROQ_API_KEY = os.getenv("GROQ_API_KEY", "")
GROQ_MODEL = os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile")
HF_TOKEN = os.getenv("HF_TOKEN", "")
HF_MODEL = os.getenv("HF_MODEL", "Qwen/Qwen3-0.6B")
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "")
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-2.0-flash")
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "BAAI/bge-base-en-v1.5")

logger = logging.getLogger(__name__)
_groq_client = None
_hf_client = None
_gemini_client = None


# ============================================================
# LLM Generation
# ============================================================

def generate_text_with_provider(
    prompt: str,
    *,
    json_mode: bool = False,
    max_tokens: int = 1500,
    metadata: dict | None = None,
) -> tuple[str, str]:
    """Return generated text and provider while logging only response metadata."""
    global _groq_client, _hf_client, _gemini_client
    response_metadata = metadata if metadata is not None else {}

    def call_groq():
        global _groq_client
        if not GROQ_API_KEY:
            raise RuntimeError("Groq is not configured.")
        if _groq_client is None:
            _groq_client = Groq(api_key=GROQ_API_KEY, timeout=30, max_retries=1)
        request = {
            "model": GROQ_MODEL,
            "messages": [{"role": "user", "content": prompt}],
            "max_tokens": max_tokens,
            "temperature": 0.2,
        }
        if json_mode:
            request["response_format"] = {"type": "json_object"}
        response = _groq_client.chat.completions.create(**request)
        choice = response.choices[0]
        response_metadata["finish_reason"] = choice.finish_reason
        response_metadata["provider"] = "groq"
        content = choice.message.content
        if not content:
            raise RuntimeError("Groq returned an empty response.")
        return content.strip()

    def call_hugging_face():
        global _hf_client
        if not HF_TOKEN:
            raise RuntimeError("Hugging Face is not configured.")
        if _hf_client is None:
            _hf_client = InferenceClient(api_key=HF_TOKEN, timeout=30)
        response = _hf_client.chat.completions.create(
            model=HF_MODEL,
            messages=[{"role": "user", "content": prompt}],
            max_tokens=max_tokens,
        )
        choice = response.choices[0]
        response_metadata["finish_reason"] = getattr(choice, "finish_reason", None)
        response_metadata["provider"] = "huggingface"
        content = choice.message.content
        if not content:
            raise RuntimeError("Hugging Face returned an empty response.")
        return content.strip()

    def call_gemini():
        global _gemini_client
        if not GEMINI_API_KEY:
            raise RuntimeError("Gemini is not configured.")
        if _gemini_client is None:
            _gemini_client = genai.Client(api_key=GEMINI_API_KEY)
        response = _gemini_client.models.generate_content(
            model=GEMINI_MODEL,
            contents=prompt,
        )
        response_metadata["finish_reason"] = None
        response_metadata["provider"] = "gemini"
        if not response.text:
            raise RuntimeError("Gemini returned an empty response.")
        return response.text.strip()

    providers = {
        "groq": (("groq", call_groq), ("huggingface", call_hugging_face)),
        "huggingface": (("huggingface", call_hugging_face), ("groq", call_groq)),
        "hf": (("huggingface", call_hugging_face), ("groq", call_groq)),
        "gemini": (
            ("gemini", call_gemini),
            ("groq", call_groq),
            ("huggingface", call_hugging_face),
        ),
    }
    for provider_name, provider in providers.get(LLM_PROVIDER, providers["groq"]):
        response_metadata.clear()
        try:
            content = provider()
            return content, provider_name
        except Exception as error:
            logger.warning(
                "LLM provider failed: provider=%s prompt_chars=%d error_type=%s",
                provider_name,
                len(prompt),
                type(error).__name__,
            )
    raise RuntimeError("All configured LLM providers are unavailable.")


def generate_text(prompt: str, *, json_mode: bool = False, max_tokens: int = 1500) -> str:
    """Generate text using the configured provider and its fallback chain."""
    text, _ = generate_text_with_provider(
        prompt,
        json_mode=json_mode,
        max_tokens=max_tokens,
    )
    return text


# ============================================================
# JSON Parser
# ============================================================

def parse_json(response: str):
    response = response.strip()
    fenced_json = re.search(
        r"```(?:json)?\s*(.*?)```",
        response,
        flags=re.IGNORECASE | re.DOTALL,
    )
    if fenced_json:
        response = fenced_json.group(1).strip()

    try:
        return json.loads(response)
    except json.JSONDecodeError as full_error:
        in_string = False
        escaped = False
        depth = 0
        object_start = None

        for index, character in enumerate(response):
            if depth == 0:
                if character == "{":
                    object_start = index
                    depth = 1
                continue

            if in_string:
                if escaped:
                    escaped = False
                elif character == "\\":
                    escaped = True
                elif character == '"':
                    in_string = False
                continue

            if character == '"':
                in_string = True
            elif character == "{":
                depth += 1
            elif character == "}" and depth:
                depth -= 1
                if depth == 0 and object_start is not None:
                    try:
                        return json.loads(response[object_start:index + 1])
                    except json.JSONDecodeError as error:
                        raise ValueError(
                            f"Invalid JSON object at character {error.pos}: {error.msg}."
                        ) from error

        if depth:
            raise ValueError("JSON object is incomplete or truncated.")
        raise ValueError(
            f"No complete JSON object found; {full_error.msg} at character {full_error.pos}."
        ) from full_error


# ============================================================
# Resume Text Extraction
# ============================================================

def extract_resume_text(
    file_path: Path
) -> str:

    extension = file_path.suffix.lower()

    if extension == ".pdf":

        reader = PdfReader(
            str(file_path)
        )

        pages = []

        for page in reader.pages:

            text = page.extract_text()

            if text:
                pages.append(text)

        resume_text = "\n".join(
            pages
        )

    elif extension == ".docx":

        document = Document(
            str(file_path)
        )

        paragraphs = [
            paragraph.text
            for paragraph in document.paragraphs
            if paragraph.text.strip()
        ]

        resume_text = "\n".join(
            paragraphs
        )

    else:

        raise ValueError(
            "Only PDF and DOCX files are supported."
        )

    if not resume_text.strip():

        raise ValueError(
            "No readable text was found in the resume."
        )

    return resume_text.strip()


# ============================================================
# Resume Analysis
# ============================================================

RESUME_ANALYSIS_CHUNK_CHARS = 8000
MAX_RESUME_ANALYSIS_CHARS = 80000


def split_resume_text(text: str, max_chars: int = RESUME_ANALYSIS_CHUNK_CHARS):
    chunks = []
    start = 0
    while start < len(text):
        end = min(start + max_chars, len(text))
        if end < len(text):
            boundary = max(
                text.rfind("\n", start + max_chars // 2, end),
                text.rfind(" ", start + max_chars // 2, end),
            )
            if boundary > start:
                end = boundary
        chunks.append(text[start:end])
        start = end
    return chunks


def parse_resume_analysis(response: str):
    try:
        raw_result = parse_json(response)
    except ValueError as error:
        logger.warning("Resume analysis JSON parsing failed: %s", error)
        raise

    try:
        return ResumeAnalysis.model_validate(raw_result).model_dump()
    except ValidationError as error:
        field_errors = [
            f"{'.'.join(str(part) for part in item['loc'])}:{item['type']}"
            for item in error.errors(include_input=False)
        ]
        logger.warning("Resume analysis schema validation failed: %s", ", ".join(field_errors))
        raise ValueError(
            "Resume analysis has invalid fields: " + ", ".join(field_errors)
        ) from error


def generate_resume_json(prompt: str, max_tokens: int = 4096):
    metadata = {}
    response, provider = generate_text_with_provider(
        prompt,
        json_mode=True,
        max_tokens=max_tokens,
        metadata=metadata,
    )
    finish_reason = metadata.get("finish_reason")
    if finish_reason == "length":
        logger.warning(
            "Resume JSON response truncated: provider=%s prompt_chars=%d response_chars=%d finish_reason=length max_tokens=%d",
            provider,
            len(prompt),
            len(response),
            max_tokens,
        )
        raise ValueError(
            f"{provider} truncated the JSON response at max_tokens={max_tokens}."
        )
    return response


def _analyze_resume_chunk(resume_text: str):

    prompt = f"""
You are an expert Resume Analyzer.

Analyze the resume carefully.

Do NOT invent information.

Your main goal is to extract the candidate's skills
in a clean and structured way for job matching.

==================================================
SKILL EXTRACTION RULES
==================================================

1. PROGRAMMING LANGUAGES

Put actual programming languages in:

"programming_languages"

Examples:

Python
SQL
Java
C++
C#
JavaScript
TypeScript
R
Go
PHP

IMPORTANT:

If Python is explicitly mentioned anywhere in the resume,
you MUST return:

"Python"

inside "programming_languages".

If SQL is explicitly mentioned, return:

"SQL"

inside "programming_languages".

Do NOT hide programming languages inside another skill.

--------------------------------------------------

2. TECHNICAL SKILLS

Put technologies, frameworks, libraries, tools,
methods, and technical concepts in:

"technical_skills"

Examples:

Machine Learning
Deep Learning
TensorFlow
PyTorch
Keras
Scikit-Learn
Pandas
NumPy
Docker
FastAPI
Git
GitHub
Computer Vision
NLP
Transformers
MLflow
Feature Engineering

Each skill must be a separate item.

Bad:

"Machine Learning: Classification, Regression, Random Forest"

Good:

[
    "Machine Learning",
    "Classification",
    "Regression",
    "Random Forest"
]

Bad:

"Frameworks & Libraries: TensorFlow, PyTorch, Keras"

Good:

[
    "TensorFlow",
    "PyTorch",
    "Keras"
]

--------------------------------------------------

3. DO NOT MIX CATEGORIES

Programming languages must go into:

"programming_languages"

Frameworks, libraries, tools, technologies,
and technical concepts must go into:

"technical_skills"

For example:

Python -> programming_languages

SQL -> programming_languages

TensorFlow -> technical_skills

PyTorch -> technical_skills

FastAPI -> technical_skills

Docker -> technical_skills

Machine Learning -> technical_skills

--------------------------------------------------

4. DO NOT INFER SKILLS

Only include skills that are explicitly mentioned
or clearly demonstrated in the resume.

Do NOT assume:

TensorFlow -> Python

Django -> Python

React -> JavaScript

Do not infer a programming language from a framework.

--------------------------------------------------

5. INDIVIDUAL SKILLS

Every skill must be a separate string.

Do not create long category strings.

--------------------------------------------------

6. PRESERVE THE ACTUAL SKILL NAME

Use standard readable names.

Examples:

"machine-learning" -> "Machine Learning"

"fast api" -> "FastAPI"

"deep-learning" -> "Deep Learning"

--------------------------------------------------

7. EXTRACT COMPLETE, EVIDENCE-BASED HISTORY

Include each distinct work role, project, accomplishment, and education entry
that is explicitly present in this resume. Keep each entry concise, but do not
silently omit entries because they use a repeated format. Use an empty array
only when the resume contains no evidence for that field.

Write a short summary grounded in the resume. Never invent facts.

STRENGTHS AND WEAKNESSES

"strengths" and "weaknesses" MUST be JSON arrays, each with 3 to 5 short,
specific strings grounded only in this resume and the selected job, if any.
Strengths must cite demonstrated evidence. Weaknesses must describe observable
resume gaps (for example, an achievement without a result), never assumed
personal deficiencies or skills. If the resume does not support three distinct
items, return only the supported items rather than inventing details.

==================================================
OUTPUT FORMAT
==================================================

Return ONLY valid JSON.

Return exactly this structure:

{{
    "summary": "",
    "programming_languages": [],
    "technical_skills": [],
    "soft_skills": [],
    "education": [],
    "experience": [],
    "strengths": [],
    "weaknesses": []
}}

Resume:

{resume_text}
"""

    try:
        return parse_resume_analysis(generate_resume_json(prompt))
    except ValueError as first_error:
        previous_error = str(first_error)
        logger.warning("Retrying resume analysis after a recoverable output error: %s", previous_error)

    retry_prompt = (
        prompt
        + f"\n\nThe previous response failed with this error: {previous_error}\n"
        + "Retry once. Return only one valid JSON object with the requested keys. "
        + "Use a string for summary and arrays of strings for every other field. "
        + "Do not include markdown, comments, or text outside the JSON object."
    )
    try:
        return parse_resume_analysis(generate_resume_json(retry_prompt, max_tokens=6144))
    except ValueError as retry_error:
        logger.error("Resume analysis retry failed: %s", retry_error)
        raise ValueError(
            "The AI could not produce a valid resume analysis after retrying. "
            "Try a shorter or clearer resume, then upload again."
        ) from retry_error


def analyze_resume(resume_text: str):
    if not isinstance(resume_text, str) or not resume_text.strip():
        raise ValueError("No readable text was found in the resume.")
    if len(resume_text) > MAX_RESUME_ANALYSIS_CHARS:
        raise ValueError(
            "This resume contains too much text to analyze safely. "
            "Please upload a shorter version (80,000 characters or fewer)."
        )

    chunks = split_resume_text(resume_text)
    analyses = [_analyze_resume_chunk(chunk) for chunk in chunks]
    if len(analyses) == 1:
        return analyses[0]

    merged = {"summary": "", **{field: [] for field in ResumeAnalysis.model_fields if field != "summary"}}
    summaries = []
    for analysis in analyses:
        summary = analysis["summary"].strip()
        if summary and summary not in summaries:
            summaries.append(summary)
        for field in merged:
            if field == "summary":
                continue
            for item in analysis[field]:
                if item.casefold() not in {existing.casefold() for existing in merged[field]}:
                    merged[field].append(item)
    merged["summary"] = " ".join(summaries)
    return ResumeAnalysis.model_validate(merged).model_dump()


# ============================================================
# Job Analysis
# ============================================================

def analyze_job(
    job_description: str,
    job_title: str = ""
):

    prompt = f"""
You are an expert Job Description Analyzer.

Analyze the following job description.

Extract the skills required for the position.

Required skills are skills explicitly required
by the employer.

Preferred skills are skills described as preferred,
nice-to-have, bonus, or similar.

Do NOT invent skills.

Return ONLY valid JSON.

Return exactly:

{{
    "required_skills": [],
    "preferred_skills": [],
    "experience_years": 0,
    "education": [],
    "seniority": "",
    "job_keywords": []
}}

Job Title:

{job_title}

Job Description:

{job_description}
"""

    response = generate_text(
        prompt
    )

    return parse_json(
        response
    )



# ============================================================
# AI Job Matching
# ============================================================

def analyze_job_match(
    resume_programming_languages,
    resume_technical_skills,
    required_programming_languages,
    required_technical_skills,
    preferred_programming_languages=None,
    preferred_technical_skills=None,
    job_title="",
):
    """
    Compute skill coverage deterministically; use the LLM only for advice.
    """

    preferred_programming_languages = (
        preferred_programming_languages or []
    )

    preferred_technical_skills = (
        preferred_technical_skills or []
    )

    # --------------------------------------------------------
    # Combine candidate skills
    # --------------------------------------------------------

    candidate_skills = (
        (resume_programming_languages or [])
        + (resume_technical_skills or [])
    )

    # --------------------------------------------------------
    # Combine job skills
    # --------------------------------------------------------

    required_skills = (
        (required_programming_languages or [])
        + (required_technical_skills or [])
    )

    preferred_skills = (
        preferred_programming_languages
        + preferred_technical_skills
    )

    result = compute_skill_match(
        candidate_skills,
        required_skills,
        preferred_skills,
    )
    if not result["skill_data_available"]:
        result["explanation"] = (
            "This job listing has no required or preferred skills, "
            "so a match percentage cannot be calculated."
        )
        result["improvement_plan"] = []
        return result

    if not result["missing_skills"]:
        result["explanation"] = (
            f"Your resume lists all {len(required_skills)} required skills "
            "for this job."
        )
        result["improvement_plan"] = []
        return result

    result["explanation"] = (
        f"Your resume lists {len(result['matched_skills'])} of "
        f"{len(required_skills)} required skills and "
        f"{len(result['preferred_matched_skills'])} of "
        f"{len(preferred_skills)} preferred skills."
    )

    prompt = f"""
You are a career coach. The skill comparison below has already been computed
deterministically. Do not change the score or skill lists, and do not infer
skills outside the supplied data.

Job title: {job_title}
Required skills matched: {result["matched_skills"]}
Required skills missing: {result["missing_skills"]}
Preferred skills matched: {result["preferred_matched_skills"]}
Preferred skills missing: {result["missing_preferred_skills"]}
Computed match percentage: {result["match_score"]}

Return JSON with:
{{
    "explanation": "A short, clear explanation of the computed result.",
    "improvement_plan": [
        {{"skill": "one exact missing required skill", "action": "a specific, practical next step"}}
    ]
}}

Give 3 to 5 concise, specific actions based on the missing required skills.
Each action must name a supplied missing skill and describe something the
candidate can do. Do not repeat generic advice. Return JSON only.
"""

    try:
        response, _ = generate_text_with_provider(
            prompt,
            json_mode=True,
            max_tokens=1200,
        )
        advice = parse_json(response)
        if not isinstance(advice, dict):
            raise ValueError("Job match advice must be a JSON object.")

        explanation = advice.get("explanation")
        if isinstance(explanation, str) and explanation.strip():
            result["explanation"] = explanation.strip()

        allowed_missing = {
            normalize_skill_key(skill): skill
            for skill in result["missing_skills"]
        }
        plan = []
        raw_plan = advice.get("improvement_plan", [])
        if isinstance(raw_plan, list):
            for item in raw_plan:
                if not isinstance(item, dict):
                    continue
                skill = item.get("skill")
                action = item.get("action")
                canonical = normalize_skill_key(skill)
                if (
                    canonical in allowed_missing
                    and isinstance(action, str)
                    and len(action.strip()) >= 20
                ):
                    display_skill = allowed_missing[canonical]
                    action_text = action.strip()
                    action_key = re.sub(
                        r"[\W_]+", " ", action_text.casefold()
                    ).strip()
                    skill_key = re.sub(
                        r"[\W_]+", " ", display_skill.casefold()
                    ).strip()
                    action_verbs = (
                        "build", "create", "complete", "practice", "implement",
                        "test", "publish", "deploy", "measure", "document",
                        "apply", "use", "design", "write",
                    )
                    if (
                        skill_key not in action_key
                        and not (skill_terms(display_skill) & skill_terms(action_text))
                    ):
                        continue
                    if not any(
                        re.search(rf"\b{verb}\w*\b", action_key)
                        for verb in action_verbs
                    ):
                        continue
                    if display_skill.casefold() not in action_text.casefold():
                        action_text = f"{display_skill}: {action_text}"
                    plan.append(action_text)
                if len(plan) == 5:
                    break

        if not 3 <= len(plan) <= 5:
            plan = build_skill_improvement_plan(result["missing_skills"])
        result["improvement_plan"] = plan
    except Exception as error:
        logger.warning(
            "Job match advice unavailable; using computed results: error_type=%s",
            type(error).__name__,
        )
        result["improvement_plan"] = build_skill_improvement_plan(
            result["missing_skills"]
        )
        result["explanation"] = (
            f"Your resume lists {len(result['matched_skills'])} of "
            f"{len(required_skills)} required skills and "
            f"{len(result['preferred_matched_skills'])} of "
            f"{len(preferred_skills)} preferred skills. "
            "The percentage is computed from those lists."
        )

    return result


def normalize_skill_key(skill):
    if not isinstance(skill, str):
        return ""
    key = re.sub(r"[\W_]+", " ", skill.casefold()).strip()
    return "|".join(sorted(skill_terms(key)))


def skill_terms(skill):
    key = re.sub(r"[\W_]+", " ", str(skill).casefold()).strip()
    aliases = {
        "machine learning": ("machine learning", "ml"),
        "deep learning": ("deep learning", "dl"),
        "scikit learn": ("scikit learn", "sklearn"),
        "pytorch": ("pytorch", "torch"),
        "tensorflow": ("tensorflow",),
        "python": ("python",),
        "sql": ("sql",),
        "git": ("git",),
        "version control": ("version control",),
        "docker": ("docker",),
        "mlops": ("mlops",),
        "natural language processing": ("natural language processing", "nlp"),
        "computer vision": ("computer vision",),
        "fastapi": ("fastapi", "fast api"),
        "cloud platforms": ("cloud platform", "cloud platforms"),
        "model evaluation metrics": (
            "model evaluation metrics",
            "evaluation metrics",
        ),
        "database": ("database", "databases"),
    }
    found = set()
    for canonical, variants in aliases.items():
        if any(
            re.search(rf"(?<!\w){re.escape(variant)}(?!\w)", key)
            for variant in variants
        ):
            found.add(canonical)

    if found:
        return found

    key = re.sub(
        r"^(?:strong|good|solid|excellent)\s+",
        "",
        key,
    )
    key = re.sub(
        r"^(?:(?:experience|knowledge|familiarity|understanding|proficiency)"
        r"\s+(?:with|of|in)\s+)",
        "",
        key,
    )
    key = re.sub(r"\s+(?:programming\s+)?skills?$", "", key)
    key = re.sub(r"\s+", " ", key).strip()
    return {key} if key else set()


def unique_skills(skills):
    if isinstance(skills, str):
        skills = [skills]
    if not isinstance(skills, (list, tuple, set)):
        return []

    result = []
    seen = set()
    for skill in skills:
        if not isinstance(skill, str):
            continue
        label = skill.strip()
        key = normalize_skill_key(label)
        if label and key and key not in seen:
            result.append(label)
            seen.add(key)
    return result


def compute_skill_match(candidate_skills, required_skills, preferred_skills):
    candidates = unique_skills(candidate_skills)
    required = unique_skills(required_skills)
    preferred = unique_skills(preferred_skills)
    candidate_terms = set()
    for skill in candidates:
        candidate_terms.update(skill_terms(skill))

    def requirement_is_matched(skill):
        normalized_text = re.sub(r"[\W_]+", " ", skill.casefold())
        conjunctions = re.split(r"\band\b", normalized_text)
        for conjunction in conjunctions:
            alternatives = re.split(r"\bor\b", conjunction)
            if not any(
                bool(terms := skill_terms(alternative))
                and terms <= candidate_terms
                for alternative in alternatives
            ):
                return False
        return bool(conjunctions)

    matched = [
        skill for skill in required
        if requirement_is_matched(skill)
    ]
    missing = [
        skill for skill in required
        if not requirement_is_matched(skill)
    ]
    preferred_matched = [
        skill for skill in preferred
        if requirement_is_matched(skill)
    ]
    preferred_missing = [
        skill for skill in preferred
        if not requirement_is_matched(skill)
    ]

    required_coverage = len(matched) / len(required) if required else None
    preferred_coverage = (
        len(preferred_matched) / len(preferred)
        if preferred else None
    )
    if required_coverage is not None and preferred_coverage is not None:
        score = 80 * required_coverage + 20 * preferred_coverage
        score_label = "Weighted skill match"
    elif required_coverage is not None:
        score = 100 * required_coverage
        score_label = "Required skill match"
    elif preferred_coverage is not None:
        score = 100 * preferred_coverage
        score_label = "Preferred skill coverage"
    else:
        score = None
        score_label = ""

    has_required = bool(required)
    is_suitable = has_required and required_coverage >= 0.6
    if not required and not preferred:
        suitability = "No job skills specified"
    elif not required:
        suitability = "Preferred skills only"
    else:
        suitability = "Suitable" if is_suitable else "Needs development"

    return {
        "skill_data_available": bool(required or preferred),
        "match_score": round(score * 100) / 100 if score is not None else None,
        "score_label": score_label,
        "is_suitable": is_suitable,
        "suitability": suitability,
        "matched_skills": matched,
        "missing_skills": missing,
        "preferred_matched_skills": preferred_matched,
        "missing_preferred_skills": preferred_missing,
    }


def build_skill_improvement_plan(missing_skills):
    templates = [
        "Complete a focused exercise using {skill} and save the working result.",
        "Build a small portfolio project with {skill}; document the use case and outcome.",
        "Add a tested {skill} example to your portfolio and describe your own contribution.",
    ]
    plan = []
    for index, skill in enumerate(unique_skills(missing_skills)[:5]):
        plan.append(templates[index % len(templates)].format(skill=skill))
    template_index = 0
    while plan and len(plan) < 3:
        skill = unique_skills(missing_skills)[0]
        plan.append(templates[template_index + 1].format(skill=skill))
        template_index += 1
    return plan[:5]


# ============================================================
# RAG Configuration
# ============================================================

PROJECT_DIR = BASE_DIR.parent
KNOWLEDGE_BASE_DIR = PROJECT_DIR / "knowledge_base"
CHROMA_DIR = PROJECT_DIR / "chroma_db"


# ============================================================
# ChromaDB
# ============================================================

_chroma_client = None
_collection = None
_embedding_model = None


def _get_collection():
    global _chroma_client, _collection
    if _collection is None:
        CHROMA_DIR.mkdir(parents=True, exist_ok=True)
        _chroma_client = chromadb.PersistentClient(path=str(CHROMA_DIR))
        _collection = _chroma_client.get_or_create_collection(name="career_knowledge")
    return _collection


def _get_embedding_model():
    global _embedding_model
    if _embedding_model is None:
        _embedding_model = SentenceTransformer(EMBEDDING_MODEL)
    return _embedding_model


# ============================================================
# RAG - Build Knowledge Base
# ============================================================

def initialize_knowledge_base():

    KNOWLEDGE_BASE_DIR.mkdir(
        exist_ok=True
    )

    documents = []
    metadatas = []
    ids = []

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=500,
        chunk_overlap=50
    )

    counter = 0

    for file_path in KNOWLEDGE_BASE_DIR.glob(
        "*.txt"
    ):

        text = file_path.read_text(
            encoding="utf-8"
        )

        chunks = splitter.split_text(
            text
        )

        for chunk in chunks:

            documents.append(
                chunk
            )

            metadatas.append({
                "source": file_path.name
            })

            ids.append(
                f"{file_path.stem}_{counter}"
            )

            counter += 1

    if not documents:
        return

    embeddings = _get_embedding_model().encode(
        documents,
        normalize_embeddings=True
    )

    _get_collection().upsert(
        ids=ids,
        documents=documents,
        metadatas=metadatas,
        embeddings=embeddings.tolist()
    )


# ============================================================
# RAG - Retrieve Knowledge
# ============================================================

def retrieve_knowledge(
    query: str,
    top_k: int = 5
):

    collection = _get_collection()
    if collection.count() == 0:
        initialize_knowledge_base()
        collection = _get_collection()

    if collection.count() == 0:
        return []

    query_embedding = _get_embedding_model().encode(
        [query],
        normalize_embeddings=True
    )[0]

    result = collection.query(
        query_embeddings=[
            query_embedding.tolist()
        ],
        n_results=min(max(1, top_k), collection.count())
    )

    return result.get(
        "documents",
        [[]]
    )[0]


# ============================================================
# RAG - Career Advice
# ============================================================

def generate_rag_career_advice(
    resume_text,
    technical_skills,
    soft_skills,
    strengths,
    weaknesses,
    missing_skills,
    job_title="",
    matched_required_skills=None,
    missing_preferred_skills=None,
    matched_preferred_skills=None,
):

    matched_required_skills = unique_skills(matched_required_skills or [])
    missing_skills = unique_skills(missing_skills or [])
    missing_preferred_skills = unique_skills(missing_preferred_skills or [])
    matched_preferred_skills = unique_skills(matched_preferred_skills or [])
    allowed_gaps = unique_skills(missing_skills + missing_preferred_skills)

    query = f"""
Career learning plan for {job_title or "a career transition"}.

Technical Skills:
{technical_skills}

Computed missing required skills: {missing_skills}
Computed missing preferred skills: {missing_preferred_skills}
"""

    knowledge = retrieve_knowledge(
        query,
        top_k=5
    )

    context = "\n\n".join(
        item for item in knowledge if isinstance(item, str)
    )

    prompt = f"""
You are a practical career advisor. The skill gaps below were computed by
Python from the resume skills and the selected job. Do not recalculate,
change, or add skill gaps.

Target job: {job_title or "Not selected"}
Matched required skills: {matched_required_skills}
Missing required skills: {missing_skills}
Matched preferred skills: {matched_preferred_skills}
Missing preferred skills: {missing_preferred_skills}
Other resume evidence is provided only for context. Do not infer skills that
are absent from the computed lists.

Knowledge base:
{context}

Resume context:
{resume_text[:12000]}

Technical skills: {technical_skills}
Soft skills: {soft_skills}
Strengths: {strengths}
Weaknesses: {weaknesses}

Return one JSON object with exactly these fields and types:
{{
    "career_advice": "Short, friendly summary.",
    "priority_gaps": [
        {{"skill": "exact skill from missing lists", "why_it_matters": "job-grounded reason", "how_to_learn": "specific action"}}
    ],
    "roadmap": [
        {{"skill": "exact skill from missing lists", "step": "one ordered action", "timeframe": "for example Week 1"}}
    ],
    "certifications": [
        {{"name": "a certification name stated in the knowledge base", "provider": "provider stated in the knowledge base", "link": "exact URL copied from the knowledge base or empty string", "search_keywords": ""}}
    ],
    "learning_resources": [
        {{"name": "a resource name stated in the knowledge base", "provider": "provider stated in the knowledge base or empty string", "link": "exact URL copied from the knowledge base or empty string", "search_keywords": "keywords if no verified URL exists"}}
    ],
    "resume_improvements": []
}}

Include only recommendations grounded in the knowledge base. Never invent
certification names, providers, or URLs. A link must be copied exactly from
the knowledge base; otherwise leave it empty and provide search keywords.
Priority gaps and roadmap steps must refer only to the computed missing skills.
Return JSON only.
"""

    fallback = build_career_advice_fallback(
        job_title,
        missing_skills,
        missing_preferred_skills,
    )

    try:
        response, _ = generate_text_with_provider(
            prompt,
            json_mode=True,
            max_tokens=4096,
        )
        parsed = parse_json(response)
        analysis = CareerAdviceAnalysis.model_validate(parsed)
        result = analysis.model_dump()

        gap_labels = {
            normalize_skill_key(skill): skill
            for skill in allowed_gaps
        }
        validated_gaps = []
        for gap in result["priority_gaps"]:
            canonical = normalize_skill_key(gap["skill"])
            if canonical not in gap_labels:
                continue
            gap["skill"] = gap_labels[canonical]
            if not gap["why_it_matters"].strip() or not gap["how_to_learn"].strip():
                continue
            validated_gaps.append(gap)
        validated_gap_keys = {
            normalize_skill_key(gap["skill"])
            for gap in validated_gaps
        }
        for gap in fallback["priority_gaps"]:
            canonical = normalize_skill_key(gap["skill"])
            if canonical not in validated_gap_keys:
                validated_gaps.append(gap)
                validated_gap_keys.add(canonical)
        result["priority_gaps"] = validated_gaps

        allowed_gap_keys = {normalize_skill_key(skill) for skill in allowed_gaps}
        validated_roadmap = []
        for step in result["roadmap"]:
            canonical = normalize_skill_key(step["skill"])
            if (
                canonical in allowed_gap_keys
                and step["step"].strip()
                and step["timeframe"].strip()
            ):
                step["skill"] = gap_labels[canonical]
                validated_roadmap.append(step)
        roadmap_gap_keys = {
            normalize_skill_key(step["skill"])
            for step in validated_roadmap
        }
        validated_roadmap.extend(
            step for step in fallback["roadmap"]
            if normalize_skill_key(step["skill"]) not in roadmap_gap_keys
        )
        result["roadmap"] = validated_roadmap

        known_urls = {
            url.rstrip(".,;)")
            for url in re.findall(r"https?://[^\s<>\"']+", context)
        }

        def validate_recommendations(recommendations):
            validated = []
            for recommendation in recommendations:
                name = recommendation["name"].strip()
                if not name or name.casefold() not in context.casefold():
                    continue
                recommendation["provider"] = (
                    recommendation["provider"]
                    if recommendation["provider"].casefold() in context.casefold()
                    else ""
                )
                if recommendation["link"] not in known_urls:
                    recommendation["link"] = ""
                if (
                    not recommendation["link"]
                    and not recommendation["search_keywords"].strip()
                ):
                    recommendation["search_keywords"] = (
                        f"{name} {job_title or 'learning resource'}"
                    ).strip()
                validated.append(recommendation)
            return validated

        result["certifications"] = validate_recommendations(
            result["certifications"]
        )
        result["learning_resources"] = validate_recommendations(
            result["learning_resources"]
        )
        result["ai_fallback"] = False
        result["message"] = ""
        if not result["career_advice"].strip():
            result["career_advice"] = fallback["career_advice"]
        result["skills_to_learn"] = [
            gap["skill"] for gap in result["priority_gaps"]
        ]
        result["learning_roadmap"] = result.pop("roadmap")
        return result
    except Exception as error:
        logger.warning(
            "Career-advice generation unavailable; using computed gaps: error_type=%s",
            type(error).__name__,
        )
        fallback["ai_fallback"] = True
        fallback["message"] = (
            "AI recommendations are temporarily unavailable. "
            "This starter plan is based on your computed skill gaps. "
            "You can retry for more tailored advice."
        )
        fallback["skills_to_learn"] = [
            gap["skill"] for gap in fallback["priority_gaps"]
        ]
        fallback["learning_roadmap"] = fallback.pop("roadmap")
        return fallback


def build_career_advice_fallback(job_title, missing_required, missing_preferred):
    priority_gaps = []
    for skill in unique_skills(missing_required):
        priority_gaps.append({
            "skill": skill,
            "why_it_matters": (
                f"{skill} is listed as a required skill for {job_title or 'the target job'}, "
                "but it is not listed among the resume skills."
            ),
            "how_to_learn": (
                f"Complete a focused {skill} exercise, then build a small project "
                "that demonstrates the result."
            ),
        })
    for skill in unique_skills(missing_preferred):
        priority_gaps.append({
            "skill": skill,
            "why_it_matters": (
                f"{skill} is listed as a preferred skill for {job_title or 'the target job'}."
            ),
            "how_to_learn": (
                f"Try {skill} in a short practical exercise and document what you learn."
            ),
        })

    roadmap = []
    for skill in unique_skills(missing_required + missing_preferred):
        roadmap.extend([
            {
                "skill": skill,
                "timeframe": "Week 1",
                "step": f"Learn the core concepts of {skill} and complete guided exercises.",
            },
            {
                "skill": skill,
                "timeframe": "Week 2",
                "step": f"Build and test a small project that uses {skill}.",
            },
            {
                "skill": skill,
                "timeframe": "Week 3",
                "step": f"Document the {skill} project and add its outcome to your resume.",
            },
        ])

    advice = (
        f"Start with {len(unique_skills(missing_required))} required and "
        f"{len(unique_skills(missing_preferred))} preferred skill gaps for "
        f"{job_title or 'your selected job'}."
        if priority_gaps
        else "No skill gaps were identified from the selected job requirements."
    )
    return {
        "career_advice": advice,
        "priority_gaps": priority_gaps,
        "roadmap": roadmap,
        "certifications": [],
        "learning_resources": [],
        "resume_improvements": [],
    }


# ============================================================
# Career Advice
# ============================================================

def generate_career_advice(
    resume_text,
    technical_skills,
    soft_skills,
    strengths,
    weaknesses,
    missing_skills
):

    return generate_rag_career_advice(
        resume_text=resume_text,
        technical_skills=technical_skills,
        soft_skills=soft_skills,
        strengths=strengths,
        weaknesses=weaknesses,
        missing_skills=missing_skills
    )


# ============================================================
# AI AGENT 1 - Resume Analyzer
# ============================================================

class ResumeAnalyzerAgent:

    def run(
        self,
        resume_text: str
    ):

        return analyze_resume(
            resume_text
        )


# ============================================================
# AI AGENT 2 - Job Matching
# ============================================================

class JobMatchingAgent:

    def run(
        self,
        programming_languages,
        technical_skills,
        required_skills,
        preferred_skills=None
    ):

        return analyze_job_match(
            resume_programming_languages=programming_languages,
            resume_technical_skills=technical_skills,
            required_programming_languages=required_skills,
            required_technical_skills=[],
            preferred_programming_languages=preferred_skills,
            preferred_technical_skills=[],
        )


# ============================================================
# AI AGENT 3 - Career Advisor
# ============================================================

class CareerAdvisorAgent:

    def run(
        self,
        resume_text,
        technical_skills,
        soft_skills,
        strengths,
        weaknesses,
        missing_skills
    ):

        return generate_rag_career_advice(
            resume_text=resume_text,
            technical_skills=technical_skills,
            soft_skills=soft_skills,
            strengths=strengths,
            weaknesses=weaknesses,
            missing_skills=missing_skills
        )


# ============================================================
# Agent Instances
# ============================================================

resume_analyzer_agent = ResumeAnalyzerAgent()

job_matching_agent = JobMatchingAgent()

career_advisor_agent = CareerAdvisorAgent()
