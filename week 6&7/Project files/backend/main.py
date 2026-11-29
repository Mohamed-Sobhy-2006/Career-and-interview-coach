from pathlib import Path
import json
import logging
import os
import sqlite3
import uuid

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException, UploadFile, File, Form
from fastapi.middleware.cors import CORSMiddleware

load_dotenv(dotenv_path=Path(__file__).resolve().parent.parent / ".env", override=False)

if __package__:
    from .database import (
        add_missing_job_columns,
        get_db_connection,
        init_app_tables,
        init_coach_tables,
    )
    from .models import RegisterRequest, LoginRequest, LLMTestRequest, JobRequest
    from .routes import router as coach_router
    from .services import (
        analyze_job,
        analyze_job_match,
        analyze_resume,
        build_career_advice_fallback,
        compute_skill_match,
        extract_resume_text,
        generate_text_with_provider,
        generate_rag_career_advice,
        LLM_PROVIDER,
        MAX_RESUME_ANALYSIS_CHARS,
    )
else:
    from database import (
        add_missing_job_columns,
        get_db_connection,
        init_app_tables,
        init_coach_tables,
    )
    from models import RegisterRequest, LoginRequest, LLMTestRequest, JobRequest
    from routes import router as coach_router
    from services import (
        analyze_job,
        analyze_job_match,
        analyze_resume,
        build_career_advice_fallback,
        compute_skill_match,
        extract_resume_text,
        generate_text_with_provider,
        generate_rag_career_advice,
        LLM_PROVIDER,
        MAX_RESUME_ANALYSIS_CHARS,
    )

import bcrypt
from starlette.concurrency import run_in_threadpool


# ============================================================
# FastAPI App
# ============================================================

app = FastAPI(
    title="AI Resume Analyzer",
    description="An AI-powered resume analyzer that provides insights and suggestions for improving resumes.",
    version="1.0.0"
)
logger = logging.getLogger(__name__)


# ============================================================
# CORS
# ============================================================

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"]
)


# ============================================================
# Career & Interview Coach (HAI routes: /coach/*)
# ============================================================

init_app_tables()
add_missing_job_columns()
init_coach_tables()
app.include_router(coach_router)


# ============================================================
# Upload Directory
# ============================================================

BASE_DIR = Path(__file__).resolve().parent
UPLOAD_DIR = BASE_DIR.parent / "uploads"
UPLOAD_DIR.mkdir(parents=True, exist_ok=True)


# ============================================================
# Programming Languages
# ============================================================

PROGRAMMING_LANGUAGES = {
    "python",
    "sql",
    "java",
    "c",
    "c++",
    "c#",
    "javascript",
    "typescript",
    "go",
    "rust",
    "php",
    "ruby",
    "swift",
    "kotlin",
    "r",
    "matlab",
    "scala",
    "dart",
    "bash",
    "shell"
}


# ============================================================
# Helper Functions
# ============================================================

def normalize_json_list(value):
    """
    Safely convert database JSON fields into a Python list.
    """

    if not value:
        return []

    split_legacy_csv = False

    if isinstance(value, list):
        items = value

    elif isinstance(value, tuple):
        items = list(value)

    elif isinstance(value, str):

        try:
            parsed = json.loads(value)

            # Handle double encoded JSON
            if isinstance(parsed, str):

                try:
                    parsed = json.loads(parsed)
                except (json.JSONDecodeError, TypeError):
                    pass

            if isinstance(parsed, list):
                items = parsed

            else:
                items = [parsed]

        except (json.JSONDecodeError, TypeError):
            items = [value]
            split_legacy_csv = True

    else:
        items = [value]

    result = []

    for item in items:

        if not isinstance(item, str):
            continue

        parts = item.split(",") if split_legacy_csv else [item]

        for part in parts:

            skill = part.strip()

            if skill and skill not in result:
                result.append(skill)

    return result


def classify_programming_languages(skills):
    """
    Separate programming languages from technical skills.
    """

    programming_languages = []
    technical_skills = []

    for skill in normalize_json_list(skills):

        normalized = skill.strip().lower()

        if normalized in PROGRAMMING_LANGUAGES:

            if skill not in programming_languages:
                programming_languages.append(skill)

        else:

            if skill not in technical_skills:
                technical_skills.append(skill)

    return programming_languages, technical_skills


def parse_job_skills(required_skills_text):
    """
    Supports:

    {
        "required": [],
        "preferred": []
    }

    and the extended format:

    {
        "required": [],
        "preferred": [],
        "required_programming_languages": [],
        "required_technical_skills": [],
        "preferred_programming_languages": [],
        "preferred_technical_skills": []
    }

    Also supports old comma-separated strings.
    """

    if not required_skills_text:
        return [], []

    if isinstance(required_skills_text, dict):

        required = required_skills_text.get(
            "required",
            []
        )

        preferred = required_skills_text.get(
            "preferred",
            []
        )

        return (
            normalize_json_list(required),
            normalize_json_list(preferred)
        )

    try:

        data = json.loads(required_skills_text)

        # Handle double JSON encoding
        if isinstance(data, str):

            try:
                data = json.loads(data)
            except (json.JSONDecodeError, TypeError):
                pass

        if isinstance(data, dict):

            required = data.get(
                "required",
                []
            )

            preferred = data.get(
                "preferred",
                []
            )

            categories = parse_job_skill_categories(data)
            required = normalize_json_list(required)
            preferred = normalize_json_list(preferred)
            categorized_required = (
                categories["required_programming_languages"]
                + categories["required_technical_skills"]
            )
            categorized_preferred = (
                categories["preferred_programming_languages"]
                + categories["preferred_technical_skills"]
            )

            def merge_skills(primary, fallback):
                result = list(primary)
                seen = {skill.casefold() for skill in result}
                for skill in fallback:
                    if skill.casefold() not in seen:
                        result.append(skill)
                        seen.add(skill.casefold())
                return result

            return (
                merge_skills(required, categorized_required),
                merge_skills(preferred, categorized_preferred),
            )

    except (json.JSONDecodeError, TypeError):
        pass

    # Old comma-separated format
    if isinstance(required_skills_text, str):

        return (
            normalize_json_list(
                required_skills_text
            ),
            []
        )

    return [], []


def parse_job_skill_categories(required_skills_text):
    """
    Return all job skill categories.

    Works with the new structured JSON and
    also supports old job records.
    """

    if not required_skills_text:
        return {
            "required_programming_languages": [],
            "required_technical_skills": [],
            "preferred_programming_languages": [],
            "preferred_technical_skills": []
        }

    data = required_skills_text

    if isinstance(data, str):

        try:
            data = json.loads(data)

            if isinstance(data, str):
                try:
                    data = json.loads(data)
                except (json.JSONDecodeError, TypeError):
                    pass

        except (json.JSONDecodeError, TypeError):
            data = None

    if isinstance(data, dict):

        # New structured format
        if any(
            key in data
            for key in [
                "required_programming_languages",
                "required_technical_skills",
                "preferred_programming_languages",
                "preferred_technical_skills"
            ]
        ):
            required_languages = normalize_json_list(
                data.get("required_programming_languages", [])
            )
            required_technical = normalize_json_list(
                data.get("required_technical_skills", [])
            )
            preferred_languages = normalize_json_list(
                data.get("preferred_programming_languages", [])
            )
            preferred_technical = normalize_json_list(
                data.get("preferred_technical_skills", [])
            )

            fallback_required_languages, fallback_required_technical = (
                classify_programming_languages(data.get("required", []))
            )
            fallback_preferred_languages, fallback_preferred_technical = (
                classify_programming_languages(data.get("preferred", []))
            )

            def merge_skills(primary, fallback):
                result = list(primary)
                seen = {skill.casefold() for skill in result}
                for skill in fallback:
                    if skill.casefold() not in seen:
                        result.append(skill)
                        seen.add(skill.casefold())
                return result

            return {
                "required_programming_languages":
                    merge_skills(required_languages, fallback_required_languages),

                "required_technical_skills":
                    merge_skills(required_technical, fallback_required_technical),

                "preferred_programming_languages":
                    merge_skills(preferred_languages, fallback_preferred_languages),

                "preferred_technical_skills":
                    merge_skills(preferred_technical, fallback_preferred_technical)
            }

        # Old format
        required = normalize_json_list(
            data.get("required", [])
        )

        preferred = normalize_json_list(
            data.get("preferred", [])
        )

        required_languages, required_technical = (
            classify_programming_languages(required)
        )

        preferred_languages, preferred_technical = (
            classify_programming_languages(preferred)
        )

        return {
            "required_programming_languages":
                required_languages,

            "required_technical_skills":
                required_technical,

            "preferred_programming_languages":
                preferred_languages,

            "preferred_technical_skills":
                preferred_technical
        }

    # Old comma-separated format
    skills = normalize_json_list(
        required_skills_text
    )

    languages, technical = (
        classify_programming_languages(skills)
    )

    return {
        "required_programming_languages": languages,
        "required_technical_skills": technical,
        "preferred_programming_languages": [],
        "preferred_technical_skills": []
    }


# ============================================================
# Home
# ============================================================

@app.get("/")
def home():

    return {
        "message": "Welcome to the AI Resume Analyzer API!"
    }


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/llm/test")
def test_llm_provider(request: LLMTestRequest):
    connection = get_db_connection()
    try:
        account = connection.execute(
            "SELECT id FROM users WHERE id = ?",
            (request.user_id,),
        ).fetchone()
    except sqlite3.Error:
        logger.exception("Could not verify the account for the LLM test.")
        raise HTTPException(status_code=500, detail="Could not verify the account.")
    finally:
        connection.close()

    if account is None:
        raise HTTPException(
            status_code=401,
            detail="Sign in with a registered account before testing the AI provider.",
        )

    try:
        response_text, provider = generate_text_with_provider(
            "Reply with exactly: LLM connection successful."
        )
    except RuntimeError:
        logger.warning("The LLM provider test failed; all configured providers are unavailable.")
        raise HTTPException(
            status_code=503,
            detail="The AI provider is unavailable. Check backend configuration and provider connectivity.",
        )

    if not response_text.strip():
        raise HTTPException(status_code=503, detail="The AI provider returned an empty response.")

    configured_provider = {"hf": "huggingface"}.get(LLM_PROVIDER, LLM_PROVIDER)
    return {
        "status": "ok",
        "provider": provider,
        "fallback_used": provider != configured_provider,
        "message": "The AI provider responded successfully.",
    }


# ============================================================
# Authentication
# ============================================================

@app.post("/register")
def register(user: RegisterRequest):
    password_bytes = user.password.encode("utf-8")
    if len(password_bytes) > 72:
        raise HTTPException(status_code=422, detail="Password must be 72 UTF-8 bytes or fewer.")

    connection = get_db_connection()
    # Hash password before storing it in the database
    hashed_password = bcrypt.hashpw(
        password_bytes,
        bcrypt.gensalt()
    ).decode("utf-8")

    try:

        cursor = connection.cursor()

        cursor.execute(
            """
            INSERT INTO users (
                name,
                email,
                password
            )
            VALUES (?, ?, ?)
            """,
            (
                user.full_name,
                user.email,
                hashed_password
            )
        )

        connection.commit()

        return {
            "message": "User registered successfully!"
        }

    except sqlite3.IntegrityError:

        connection.rollback()

        raise HTTPException(
            status_code=409,
            detail="This email is already registered."
        )
    except Exception:
        connection.rollback()
        logger.exception("Could not register user.")
        raise HTTPException(status_code=500, detail="Could not register the account right now.")

    finally:

        connection.close()


@app.post("/login")
def login(user: LoginRequest):
    password_bytes = user.password.encode("utf-8")
    if len(password_bytes) > 72:
        raise HTTPException(status_code=401, detail="Invalid email or password.")

    connection = get_db_connection()

    try:

        cursor = connection.cursor()

        # Get user by email
        cursor.execute(
            """
            SELECT
                id,
                name AS full_name,
                email,
                password
            FROM users
            WHERE email = ?
            """,
            (user.email,)
        )

        user_data = cursor.fetchone()

        # User not found
        if not user_data:

            raise HTTPException(
                status_code=401,
                detail="Invalid email or password."
            )

        # Verify entered password against stored hash
        password_is_valid = bcrypt.checkpw(
            password_bytes,
            user_data["password"].encode("utf-8")
        )

        # Wrong password
        if not password_is_valid:

            raise HTTPException(
                status_code=401,
                detail="Invalid email or password."
            )

        # Successful login
        return {
            "message": "User logged in successfully!",
            "user": {
                "id": user_data["id"],
                "full_name": user_data["full_name"],
                "email": user_data["email"]
            }
        }

    except HTTPException:

        raise

    except Exception:

        raise HTTPException(
            status_code=500,
            detail="Error occurred while logging in."
        )

    finally:

        connection.close()


# ============================================================
# Resume Upload + AI Analysis
# ============================================================

@app.post("/resume/upload")
async def upload_resume(
    user_id: int = Form(...),
    file: UploadFile = File(...)
):
    if not file.filename:
        raise HTTPException(status_code=400, detail="File name is missing.")

    original_filename = Path(file.filename).name
    file_extension = Path(original_filename).suffix.lower()
    if file_extension not in {".pdf", ".docx"}:
        raise HTTPException(status_code=415, detail="Only PDF and DOCX files are supported.")

    file_content = await file.read(10 * 1024 * 1024 + 1)
    if not file_content:
        raise HTTPException(status_code=400, detail="The uploaded file is empty.")
    if len(file_content) > 10 * 1024 * 1024:
        raise HTTPException(status_code=413, detail="Resume files must be 10 MB or smaller.")

    stored_filename = f"{uuid.uuid4().hex}{file_extension}"
    file_path = UPLOAD_DIR / stored_filename
    file_path.write_bytes(file_content)

    try:
        resume_text = await run_in_threadpool(extract_resume_text, file_path)
    except ValueError as error:
        file_path.unlink(missing_ok=True)
        raise HTTPException(status_code=422, detail=str(error))
    except Exception:
        file_path.unlink(missing_ok=True)
        logger.exception("Could not extract text from the uploaded resume.")
        raise HTTPException(
            status_code=422,
            detail="Could not read this file. Upload a valid, text-based PDF or DOCX resume.",
        )

    if len(resume_text) > MAX_RESUME_ANALYSIS_CHARS:
        file_path.unlink(missing_ok=True)
        raise HTTPException(
            status_code=413,
            detail=(
                "This resume contains too much text to analyze safely. "
                f"Please upload a shorter version ({MAX_RESUME_ANALYSIS_CHARS:,} characters or fewer)."
            ),
        )

    try:
        analysis = await run_in_threadpool(analyze_resume, resume_text)
    except ValueError as error:
        file_path.unlink(missing_ok=True)
        logger.warning("Resume analysis could not be completed: %s", error)
        raise HTTPException(
            status_code=503,
            detail=str(error),
        )
    except Exception:
        file_path.unlink(missing_ok=True)
        logger.exception("Resume analysis failed.")
        raise HTTPException(status_code=503, detail="Resume analysis is unavailable right now. Please try again.")

    # Make sure lists exist
    programming_languages = normalize_json_list(
        analysis.get(
            "programming_languages",
            []
        )
    )

    technical_skills = normalize_json_list(
        analysis.get(
            "technical_skills",
            []
        )
    )

    connection = get_db_connection()

    try:

        cursor = connection.cursor()

        cursor.execute(
            """
            INSERT INTO resumes (
                user_id,
                filename,
                file_name,
                file_path,
                resume_text,
                extracted_text,
                summary,
                programming_languages,
                technical_skills,
                soft_skills,
                education,
                experience,
                strengths,
                weaknesses
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                user_id,
                original_filename,
                original_filename,
                str(file_path),
                resume_text,
                resume_text,

                analysis.get(
                    "summary",
                    ""
                ),

                json.dumps(
                    programming_languages
                ),

                json.dumps(
                    technical_skills
                ),

                json.dumps(
                    analysis.get(
                        "soft_skills",
                        []
                    )
                ),

                json.dumps(
                    analysis.get(
                        "education",
                        []
                    )
                ),

                json.dumps(
                    analysis.get(
                        "experience",
                        []
                    )
                ),

                json.dumps(
                    analysis.get(
                        "strengths",
                        []
                    )
                ),

                json.dumps(
                    analysis.get(
                        "weaknesses",
                        []
                    )
                )
            )
        )

        connection.commit()

        resume_id = cursor.lastrowid

        return {
            "message": "Resume uploaded successfully",
            "resume_id": resume_id,
            "file_name": original_filename,
            "text_preview": resume_text[:200],
            "analysis": analysis
        }

    finally:

        connection.close()


# ============================================================
# Get Resume
# ============================================================

@app.get("/resume/{resume_id}")
def get_resume(resume_id: int):

    connection = get_db_connection()

    try:

        cursor = connection.cursor()

        cursor.execute(
            """
            SELECT *
            FROM resumes
            WHERE id = ?
            """,
            (resume_id,)
        )

        resume = cursor.fetchone()

        if resume is None:
            raise HTTPException(status_code=404, detail="Resume not found.")

        resume_data = dict(resume)

        resume_data["programming_languages"] = (
            normalize_json_list(
                resume_data.get(
                    "programming_languages"
                )
            )
        )

        resume_data["technical_skills"] = (
            normalize_json_list(
                resume_data.get(
                    "technical_skills"
                )
            )
        )

        resume_data["soft_skills"] = (
            normalize_json_list(
                resume_data.get(
                    "soft_skills"
                )
            )
        )

        resume_data["education"] = (
            normalize_json_list(
                resume_data.get(
                    "education"
                )
            )
        )

        resume_data["experience"] = (
            normalize_json_list(
                resume_data.get(
                    "experience"
                )
            )
        )

        resume_data["strengths"] = (
            normalize_json_list(
                resume_data.get(
                    "strengths"
                )
            )
        )

        resume_data["weaknesses"] = (
            normalize_json_list(
                resume_data.get(
                    "weaknesses"
                )
            )
        )

        return resume_data

    finally:

        connection.close()


# ============================================================
# Create Job
# ============================================================

@app.post("/jobs")
def create_job(job: JobRequest):

    # AI analyzes the job
    try:
        job_analysis = analyze_job(
            job_description=job.description,
            job_title=job.title
        )
    except Exception:
        logger.exception("Job analysis failed; using the manually supplied skill list.")

        manual_required_skills = normalize_json_list(job.required_skills)

        job_analysis = {
            "required_skills": manual_required_skills,
            "preferred_skills": [],
            "required_programming_languages": [],
            "required_technical_skills": manual_required_skills,
            "preferred_programming_languages": [],
            "preferred_technical_skills": [],
            "experience_years": 0,
            "education": [],
            "seniority": "",
            "job_keywords": []
        }

    if not isinstance(job_analysis, dict):
        job_analysis = {}

    manual_required_skills = normalize_json_list(job.required_skills)
    required_skills = normalize_json_list(
        job_analysis.get(
            "required_skills",
            []
        )
    )
    required_keys = {skill.casefold() for skill in required_skills}
    for skill in manual_required_skills:
        if skill.casefold() not in required_keys:
            required_skills.append(skill)
            required_keys.add(skill.casefold())

    preferred_skills = normalize_json_list(
        job_analysis.get(
            "preferred_skills",
            []
        )
    )

    job_analysis["required_skills"] = required_skills
    job_analysis["preferred_skills"] = preferred_skills

    required_programming_languages = (
        normalize_json_list(
            job_analysis.get(
                "required_programming_languages",
                []
            )
        )
    )

    required_technical_skills = (
        normalize_json_list(
            job_analysis.get(
                "required_technical_skills",
                []
            )
        )
    )

    preferred_programming_languages = (
        normalize_json_list(
            job_analysis.get(
                "preferred_programming_languages",
                []
            )
        )
    )

    preferred_technical_skills = (
        normalize_json_list(
            job_analysis.get(
                "preferred_technical_skills",
                []
            )
        )
    )

    # Store complete AI analysis
    skills_data = json.dumps(
        {
            "required": required_skills,
            "preferred": preferred_skills,

            "required_programming_languages":
                required_programming_languages,

            "required_technical_skills":
                required_technical_skills,

            "preferred_programming_languages":
                preferred_programming_languages,

            "preferred_technical_skills":
                preferred_technical_skills
        }
    )

    connection = get_db_connection()

    try:

        cursor = connection.cursor()

        cursor.execute(
            """
            INSERT INTO jobs (
                title,
                company,
                location,
                description,
                required_skills,
                salary,
                job_type
            )
            VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (
                job.title,
                job.company,
                job.location,
                job.description,
                skills_data,
                job.salary,
                job.job_type
            )
        )

        connection.commit()

        return {
            "message": "Job added successfully",
            "job_id": cursor.lastrowid,
            "analysis": job_analysis
        }

    finally:

        connection.close()


# ============================================================
# Get All Jobs
# ============================================================

@app.get("/jobs")
def get_jobs():

    connection = get_db_connection()

    try:

        cursor = connection.cursor()

        cursor.execute(
            """
            SELECT *
            FROM jobs
            ORDER BY created_at DESC
            """
        )

        jobs = cursor.fetchall()

        result = []

        for job in jobs:

            job_data = dict(job)

            categories = parse_job_skill_categories(
                job_data.get(
                    "required_skills"
                )
            )

            required_skills, preferred_skills = parse_job_skills(
                job_data.get("required_skills")
            )
            job_data["required_skills"] = required_skills
            job_data["preferred_skills"] = preferred_skills
            job_data["skill_data_available"] = bool(
                required_skills or preferred_skills
            )

            job_data.update(categories)

            result.append(job_data)

        return {
            "jobs": result
        }

    finally:

        connection.close()


# ============================================================
# Search Jobs
#
# IMPORTANT:
# This endpoint MUST come before /jobs/{job_id}
# ============================================================

@app.get("/jobs/search")
def search_jobs(
    title: str = "",
    location: str = "",
    skill: str = ""
):

    connection = get_db_connection()

    try:

        cursor = connection.cursor()

        query = """
            SELECT *
            FROM jobs
            WHERE 1 = 1
        """

        parameters = []

        if title:

            query += """
                AND title LIKE ?
            """

            parameters.append(
                f"%{title}%"
            )

        if location:

            query += """
                AND location LIKE ?
            """

            parameters.append(
                f"%{location}%"
            )

        if skill:

            query += """
                AND required_skills LIKE ?
            """

            parameters.append(
                f"%{skill}%"
            )

        query += """
            ORDER BY created_at DESC
        """

        cursor.execute(
            query,
            parameters
        )

        jobs = cursor.fetchall()

        return {
            "jobs": [
                dict(job)
                for job in jobs
            ]
        }

    finally:

        connection.close()


# ============================================================
# Match Resume With Job
# ============================================================

@app.post("/jobs/{job_id}/match")
def match_resume_with_job(
    job_id: int,
    resume_id: int
):

    connection = get_db_connection()

    try:

        cursor = connection.cursor()

        # ----------------------------------------------------
        # Get resume
        # ----------------------------------------------------

        cursor.execute(
            """
            SELECT
                programming_languages,
                technical_skills
            FROM resumes
            WHERE id = ?
            """,
            (resume_id,)
        )

        resume = cursor.fetchone()

        if resume is None:
            raise HTTPException(status_code=404, detail="Resume not found.")

        # ----------------------------------------------------
        # Get job
        # ----------------------------------------------------

        cursor.execute(
            """
            SELECT
                title,
                required_skills
            FROM jobs
            WHERE id = ?
            """,
            (job_id,)
        )

        job = cursor.fetchone()

        if job is None:
            raise HTTPException(status_code=404, detail="Job not found.")

        # ----------------------------------------------------
        # Parse resume skills
        # ----------------------------------------------------

        resume_programming_languages = (
            normalize_json_list(
                resume["programming_languages"]
            )
        )

        resume_technical_skills = (
            normalize_json_list(
                resume["technical_skills"]
            )
        )

        # ----------------------------------------------------
        # Parse job skills
        # ----------------------------------------------------

        job_categories = parse_job_skill_categories(
            job["required_skills"]
        )

        required_programming_languages = (
            job_categories[
                "required_programming_languages"
            ]
        )

        required_technical_skills = (
            job_categories[
                "required_technical_skills"
            ]
        )

        preferred_programming_languages = (
            job_categories[
                "preferred_programming_languages"
            ]
        )

        preferred_technical_skills = (
            job_categories[
                "preferred_technical_skills"
            ]
        )

        # ----------------------------------------------------
        # AI Job Matching
        #
        # LLM decides suitability and recommends improvements:
        # - matched skills
        # - missing skills
        # - improvement plan
        # - explanation
        # ----------------------------------------------------

        match_result = analyze_job_match(
            resume_programming_languages=
                resume_programming_languages,

            resume_technical_skills=
                resume_technical_skills,

            required_programming_languages=
                required_programming_languages,

            required_technical_skills=
                required_technical_skills,

            preferred_programming_languages=
                preferred_programming_languages,

            preferred_technical_skills=
                preferred_technical_skills,

            job_title=job["title"],
        )

        # ----------------------------------------------------
        # Read LLM result
        # ----------------------------------------------------

        is_suitable = bool(
            match_result.get(
                "is_suitable",
                False
            )
        )

        score = match_result.get(
            "match_score",
            0
        )

        suitability = match_result.get(
            "suitability",
            "Suitable" if is_suitable else "Needs development"
        )

        matched = match_result.get(
            "matched_skills",
            []
        )

        missing = match_result.get(
            "missing_skills",
            []
        )

        matched_preferred = match_result.get(
            "preferred_matched_skills",
            []
        )

        improvement_plan = match_result.get(
            "improvement_plan",
            []
        )

        explanation = match_result.get(
            "explanation",
            ""
        )

        # ----------------------------------------------------
        # Save match
        # ----------------------------------------------------

        cursor.execute(
            """
            INSERT INTO job_matches (
                resume_id,
                job_id,
                match_score,
                explanation,
                matched_skills,
                missing_skills,
                preferred_matched_skills,
                improvement_plan,
                suitability,
                is_suitable,
                match_status
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)

            ON CONFLICT(resume_id, job_id)
            DO UPDATE SET
                match_score =
                    excluded.match_score,

                explanation =
                    excluded.explanation,

                matched_skills =
                    excluded.matched_skills,

                missing_skills =
                    excluded.missing_skills,

                preferred_matched_skills =
                    excluded.preferred_matched_skills,

                improvement_plan =
                    excluded.improvement_plan,

                suitability =
                    excluded.suitability,

                is_suitable =
                    excluded.is_suitable,

                match_status =
                    excluded.match_status
            """,
            (
                resume_id,
                job_id,
                score,
                explanation,
                json.dumps(matched),
                json.dumps(missing),
                json.dumps(matched_preferred),
                json.dumps(improvement_plan),
                suitability,
                int(is_suitable),
                "completed"
            )
        )

        connection.commit()

        return {
            "resume_id": resume_id,
            "job_id": job_id,
            "job_title": job["title"],
            "match_score": score,
            "score_label": match_result.get("score_label", "Skill match"),
            "skill_data_available": match_result.get(
                "skill_data_available",
                False,
            ),
            "is_suitable": is_suitable,
            "suitability": suitability,
            "matched_skills": matched,
            "missing_skills": missing,
            "preferred_matched_skills":
                matched_preferred,
            "missing_preferred_skills": match_result.get(
                "missing_preferred_skills",
                [],
            ),
            "improvement_plan": improvement_plan,
            "explanation": explanation
        }

    except RuntimeError as error:
        logger.exception("Could not calculate resume-job match.")
        raise HTTPException(
            status_code=503,
            detail="Job matching is unavailable right now. Please try again.",
        ) from error

    finally:

        connection.close()


# ============================================================
# Get Resume Matches
# ============================================================

@app.get("/resume/{resume_id}/matches")
def get_resume_matches(resume_id: int):

    connection = get_db_connection()

    try:

        cursor = connection.cursor()

        cursor.execute(
            """
            SELECT
                job_matches.id,
                job_matches.resume_id,
                job_matches.job_id,
                job_matches.match_score,
                job_matches.explanation,
                job_matches.matched_skills,
                job_matches.missing_skills,
                job_matches.preferred_matched_skills,

                jobs.title,
                jobs.company,
                jobs.location,
                jobs.required_skills

            FROM job_matches

            JOIN jobs
                ON job_matches.job_id = jobs.id

            WHERE job_matches.resume_id = ?

            ORDER BY job_matches.match_score DESC
            """,
            (resume_id,)
        )

        matches = cursor.fetchall()

        result = []

        for match in matches:

            match_data = dict(match)

            match_data["matched_skills"] = (
                normalize_json_list(
                    match_data[
                        "matched_skills"
                    ]
                )
            )

            match_data["missing_skills"] = (
                normalize_json_list(
                    match_data[
                        "missing_skills"
                    ]
                )
            )

            match_data[
                "preferred_matched_skills"
            ] = normalize_json_list(
                match_data.get(
                    "preferred_matched_skills"
                )
            )

            result.append(match_data)

        return {
            "resume_id": resume_id,
            "matches": result
        }

    finally:

        connection.close()


# ============================================================
# Career Advisor
# ============================================================

@app.post("/resume/{resume_id}/career-advice")
def get_career_advice(resume_id: int, job_id: int | None = None):

    connection = get_db_connection()

    try:

        cursor = connection.cursor()

        # ----------------------------------------------------
        # Get resume information
        # ----------------------------------------------------

        cursor.execute(
            """
            SELECT
                extracted_text,
                programming_languages,
                technical_skills,
                soft_skills,
                strengths,
                weaknesses
            FROM resumes
            WHERE id = ?
            """,
            (resume_id,)
        )

        resume = cursor.fetchone()

        if resume is None:
            raise HTTPException(status_code=404, detail="Resume not found.")

        programming_languages = (
            normalize_json_list(
                resume[
                    "programming_languages"
                ]
            )
        )

        technical_skills = (
            normalize_json_list(
                resume[
                    "technical_skills"
                ]
            )
        )

        soft_skills = (
            normalize_json_list(
                resume[
                    "soft_skills"
                ]
            )
        )

        strengths = (
            normalize_json_list(
                resume[
                    "strengths"
                ]
            )
        )

        weaknesses = (
            normalize_json_list(
                resume[
                    "weaknesses"
                ]
            )
        )

        selected_job = None
        if job_id is not None:
            cursor.execute(
                "SELECT id, title, required_skills FROM jobs WHERE id = ?",
                (job_id,),
            )
            selected_job = cursor.fetchone()
            if selected_job is None:
                raise HTTPException(status_code=404, detail="Job not found.")

        if selected_job is None:
            analysis = build_career_advice_fallback("", [], [])
            analysis.update({
                "ai_fallback": False,
                "message": "Choose a target job to calculate skill gaps and build a roadmap.",
                "skills_to_learn": [],
                "learning_roadmap": [],
            })
            match_result = {
                "matched_skills": [],
                "missing_skills": [],
                "preferred_matched_skills": [],
                "missing_preferred_skills": [],
                "skill_data_available": False,
            }
        else:
            required_skills, preferred_skills = parse_job_skills(
                selected_job["required_skills"]
            )
            match_result = compute_skill_match(
                programming_languages + technical_skills,
                required_skills,
                preferred_skills,
            )
            all_technical_skills = programming_languages + technical_skills
            analysis = generate_rag_career_advice(
                resume_text=resume["extracted_text"] or "",
                technical_skills=all_technical_skills,
                soft_skills=soft_skills,
                strengths=strengths,
                weaknesses=weaknesses,
                missing_skills=match_result["missing_skills"],
                job_title=selected_job["title"],
                matched_required_skills=match_result["matched_skills"],
                missing_preferred_skills=match_result[
                    "missing_preferred_skills"
                ],
                matched_preferred_skills=match_result[
                    "preferred_matched_skills"
                ],
            )

        return {
            "resume_id": resume_id,
            "target_job": (
                {
                    "id": selected_job["id"],
                    "title": selected_job["title"],
                }
                if selected_job is not None
                else None
            ),
            "programming_languages": programming_languages,
            "technical_skills": technical_skills,
            "career_advice": analysis["career_advice"],
            "priority_gaps": analysis["priority_gaps"],
            "skills_to_learn": analysis["skills_to_learn"],
            "resume_improvements": analysis["resume_improvements"],
            "certifications": analysis["certifications"],
            "learning_resources": analysis["learning_resources"],
            "roadmap": analysis["learning_roadmap"],
            "learning_roadmap": analysis["learning_roadmap"],
            "ai_fallback": analysis["ai_fallback"],
            "message": analysis["message"],
            "matched_required_skills": match_result["matched_skills"],
            "missing_skills": match_result["missing_skills"],
            "preferred_matched_skills": match_result[
                "preferred_matched_skills"
            ],
            "missing_preferred_skills": match_result[
                "missing_preferred_skills"
            ],
            "skill_data_available": match_result["skill_data_available"],
        }

    finally:

        connection.close()


# ============================================================
# Get Single Job
# ============================================================

@app.get("/jobs/{job_id}")
def get_job(job_id: int):

    connection = get_db_connection()

    try:

        cursor = connection.cursor()

        cursor.execute(
            """
            SELECT *
            FROM jobs
            WHERE id = ?
            """,
            (job_id,)
        )

        job = cursor.fetchone()

        if job is None:
            raise HTTPException(status_code=404, detail="Job not found.")

        job_data = dict(job)

        required_skills, preferred_skills = (
            parse_job_skills(
                job_data.get(
                    "required_skills"
                )
            )
        )

        categories = (
            parse_job_skill_categories(
                job_data.get(
                    "required_skills"
                )
            )
        )

        job_data["required_skills"] = (
            required_skills
        )

        job_data["preferred_skills"] = (
            preferred_skills
        )
        job_data["skill_data_available"] = bool(
            required_skills or preferred_skills
        )

        job_data.update(
            categories
        )

        return job_data

    finally:

        connection.close()


# ============================================================
# Update Job
# ============================================================

@app.put("/jobs/{job_id}")
def update_job(
    job_id: int,
    job: JobRequest
):

    # Analyze updated job
    try:
        job_analysis = analyze_job(
            job_description=job.description,
            job_title=job.title
        )
    except Exception:
        logger.exception("Updated job analysis failed; using manually supplied skills.")

        manual_required_skills = normalize_json_list(job.required_skills)

        job_analysis = {
            "required_skills": manual_required_skills,
            "preferred_skills": [],
            "required_programming_languages": [],
            "required_technical_skills": manual_required_skills,
            "preferred_programming_languages": [],
            "preferred_technical_skills": []
        }

    if not isinstance(job_analysis, dict):
        job_analysis = {}

    manual_required_skills = normalize_json_list(job.required_skills)
    required_skills = normalize_json_list(
        job_analysis.get(
            "required_skills",
            []
        )
    )
    required_keys = {skill.casefold() for skill in required_skills}
    for skill in manual_required_skills:
        if skill.casefold() not in required_keys:
            required_skills.append(skill)
            required_keys.add(skill.casefold())

    preferred_skills = normalize_json_list(
        job_analysis.get(
            "preferred_skills",
            []
        )
    )

    required_programming_languages = (
        normalize_json_list(
            job_analysis.get(
                "required_programming_languages",
                []
            )
        )
    )

    required_technical_skills = (
        normalize_json_list(
            job_analysis.get(
                "required_technical_skills",
                []
            )
        )
    )

    preferred_programming_languages = (
        normalize_json_list(
            job_analysis.get(
                "preferred_programming_languages",
                []
            )
        )
    )

    preferred_technical_skills = (
        normalize_json_list(
            job_analysis.get(
                "preferred_technical_skills",
                []
            )
        )
    )

    job_analysis["required_skills"] = required_skills
    job_analysis["preferred_skills"] = preferred_skills

    skills_data = json.dumps(
        {
            "required": required_skills,
            "preferred": preferred_skills,

            "required_programming_languages":
                required_programming_languages,

            "required_technical_skills":
                required_technical_skills,

            "preferred_programming_languages":
                preferred_programming_languages,

            "preferred_technical_skills":
                preferred_technical_skills
        }
    )

    connection = get_db_connection()

    try:

        cursor = connection.cursor()

        cursor.execute(
            """
            UPDATE jobs
            SET
                title = ?,
                company = ?,
                location = ?,
                description = ?,
                required_skills = ?,
                salary = ?,
                job_type = ?

            WHERE id = ?
            """,
            (
                job.title,
                job.company,
                job.location,
                job.description,
                skills_data,
                job.salary,
                job.job_type,
                job_id
            )
        )

        connection.commit()

        if cursor.rowcount == 0:
            raise HTTPException(status_code=404, detail="Job not found.")

        return {
            "message": "Job updated successfully",
            "job_id": job_id,
            "analysis": job_analysis
        }

    finally:

        connection.close()


# ============================================================
# Delete Job
# ============================================================

@app.delete("/jobs/{job_id}")
def delete_job(job_id: int):

    connection = get_db_connection()

    try:

        cursor = connection.cursor()

        cursor.execute(
            """
            DELETE FROM job_matches
            WHERE job_id = ?
            """,
            (job_id,)
        )

        cursor.execute(
            """
            DELETE FROM jobs
            WHERE id = ?
            """,
            (job_id,)
        )

        connection.commit()

        if cursor.rowcount == 0:
            raise HTTPException(status_code=404, detail="Job not found.")

        return {
            "message": "Job deleted successfully",
            "job_id": job_id
        }

    finally:

        connection.close()


# ============================================================
# User Resumes
# ============================================================

@app.get("/resumes")
def get_user_resumes(user_id: int):

    connection = get_db_connection()

    try:

        cursor = connection.cursor()

        cursor.execute(
            """
            SELECT
                id,
                user_id,
                COALESCE(file_name, filename, 'Untitled resume') AS file_name,
                summary,
                created_at
            FROM resumes
            WHERE user_id = ?
            ORDER BY created_at DESC, id DESC
            """,
            (user_id,)
        )

        return {
            "resumes": [
                dict(resume)
                for resume in cursor.fetchall()
            ]
        }

    finally:

        connection.close()


@app.delete("/resume/{resume_id}")
def delete_resume(
    resume_id: int,
    user_id: int
):

    connection = get_db_connection()

    try:

        cursor = connection.cursor()

        cursor.execute(
            """
            SELECT file_path
            FROM resumes
            WHERE id = ?
            AND user_id = ?
            """,
            (resume_id, user_id)
        )

        resume = cursor.fetchone()

        if resume is None:
            raise HTTPException(
                status_code=404,
                detail="Resume not found for this account."
            )

        cursor.execute(
            """
            DELETE FROM job_matches
            WHERE resume_id = ?
            """,
            (resume_id,)
        )

        cursor.execute(
            """
            DELETE FROM resumes
            WHERE id = ?
            AND user_id = ?
            """,
            (resume_id, user_id)
        )

        connection.commit()

        file_path = resume["file_path"]

        if file_path:
            stored_file = Path(file_path)

            if stored_file.exists():
                stored_file.unlink()

        return {
            "message": "Resume deleted successfully.",
            "resume_id": resume_id
        }

    finally:

        connection.close()