from typing import Dict, List, Literal, Optional

from pydantic import BaseModel, ConfigDict, EmailStr, Field, field_validator

class RegisterRequest(BaseModel):
    full_name: str = Field(..., min_length=2, max_length=100)
    email: EmailStr
    password: str = Field(..., min_length=8, max_length=72)

class LoginRequest(BaseModel):
    email: EmailStr
    password: str = Field(..., min_length=1, max_length=72)


class LLMTestRequest(BaseModel):
    user_id: int = Field(..., gt=0)


class ResumeAnalysis(BaseModel):
    model_config = ConfigDict(extra="ignore")

    summary: str = ""
    programming_languages: List[str] = Field(default_factory=list)
    technical_skills: List[str] = Field(default_factory=list)
    soft_skills: List[str] = Field(default_factory=list)
    education: List[str] = Field(default_factory=list)
    experience: List[str] = Field(default_factory=list)
    strengths: List[str] = Field(default_factory=list)
    weaknesses: List[str] = Field(default_factory=list)

    @field_validator("summary", mode="before")
    @classmethod
    def normalize_summary(cls, value):
        if value is None:
            return ""
        if isinstance(value, (str, int, float)):
            return str(value)
        return ""

    @field_validator(
        "programming_languages",
        "technical_skills",
        "soft_skills",
        "education",
        "experience",
        "strengths",
        "weaknesses",
        mode="before",
    )
    @classmethod
    def normalize_string_lists(cls, value):
        if value is None:
            return []
        if isinstance(value, str):
            return [value] if value.strip() else []
        if not isinstance(value, (list, tuple, set)):
            value = [value]
        return [
            str(item).strip()
            for item in value
            if isinstance(item, (str, int, float)) and str(item).strip()
        ]


class JobRequest(BaseModel):
    title: str = Field(..., min_length=1, max_length=150)
    company: str = Field(..., min_length=1, max_length=200)
    location: str = Field(..., max_length=150)
    description: str = Field(..., min_length=1, max_length=12000)
    required_skills: str = Field("", max_length=3000)
    salary: str = Field("", max_length=100)
    job_type: str = Field("", max_length=100)


class PriorityGap(BaseModel):
    skill: str = ""
    why_it_matters: str = ""
    how_to_learn: str = ""


class RoadmapStep(BaseModel):
    skill: str = ""
    step: str = ""
    timeframe: str = ""


class LearningRecommendation(BaseModel):
    name: str = ""
    provider: str = ""
    link: str = ""
    search_keywords: str = ""


class CareerAdviceAnalysis(BaseModel):
    model_config = ConfigDict(extra="ignore")

    career_advice: str = ""
    priority_gaps: List[PriorityGap] = Field(default_factory=list)
    roadmap: List[RoadmapStep] = Field(default_factory=list)
    certifications: List[LearningRecommendation] = Field(default_factory=list)
    learning_resources: List[LearningRecommendation] = Field(default_factory=list)
    resume_improvements: List[str] = Field(default_factory=list)

    @field_validator(
        "priority_gaps",
        "roadmap",
        "certifications",
        "learning_resources",
        "resume_improvements",
        mode="before",
    )
    @classmethod
    def normalize_advice_lists(cls, value):
        if value is None:
            return []
        if isinstance(value, (str, dict)):
            return [value] if value else []
        return value if isinstance(value, (list, tuple)) else []


# ============================================================
# Career & Interview Coach (HAI)
# ============================================================

class CoachTurn(BaseModel):
    role: Literal["user", "assistant"]
    content: str = Field(..., max_length=2000)


class CoachChatRequest(BaseModel):
    message: str = Field(..., min_length=1, max_length=4000)
    session_id: Optional[str] = Field(None, min_length=16, max_length=64)
    user_id: Optional[int] = Field(None, gt=0)
    resume_id: Optional[int] = Field(None, gt=0)
    job_description: str = Field("", max_length=4000)
    interview_question: str = Field("", max_length=500)
    focus: Literal["clarity", "relevance", "evidence"] = "clarity"
    plain_language: bool = False
    language: Literal["auto", "en", "ar"] = "auto"
    history: List[CoachTurn] = Field(default_factory=list)


class CoachModeRequest(BaseModel):
    session_id: str = Field(..., min_length=16, max_length=64)
    persona_id: Literal["auto", "mariam", "daniel", "aiko"]


class CoachRubricRequest(BaseModel):
    session_id: str = Field(..., min_length=16, max_length=64)
    weights: Dict[str, int]


class CoachChatResponse(BaseModel):
    response_id: str
    type: str
    answer: str
    explanation: str
    evidence: List[str]
    criterion: str
    focus: str
    level: Optional[str] = None
    limitations: str
    next_action: str
    warnings: List[str]
    plain_language: bool
    language: str
    ai_generated: bool
    evidence_verified: Optional[bool] = None
    session_id: Optional[str] = None
    persona_id: str = "mariam"
    persona_confidence: float = 0
    persona_rationale: str = ""
    manual_override: bool = False
    intent: str = "unclear"
    intent_confidence: float = 0
    missing_info: List[str] = Field(default_factory=list)
    resume_source: Optional[str] = None
    reason: str = ""
    rewritten_line: Optional[str] = None
    issues: List[str] = Field(default_factory=list)
    rubric_used: bool = False
    rubric_criteria: List[Dict[str, object]] = Field(default_factory=list)
    rubric_weights: Optional[Dict[str, int]] = None
    criterion_scores: Optional[Dict[str, str]] = None
    practice_score: Optional[int] = None
    interview_progress: Optional[Dict[str, object]] = None
    persona_signals: List[str] = Field(default_factory=list)


class CoachRatingRequest(BaseModel):
    response_id: str = Field(..., min_length=8, max_length=64)
    rating: Literal["up", "down"]
    reason: str = Field("", max_length=500)
    focus: str = Field("", max_length=20)


class CoachChallengeRequest(BaseModel):
    response_id: str = Field(..., min_length=8, max_length=64)
    category: Literal["unsupported", "incorrect", "unfair", "other"]
    reason: str = Field(..., min_length=5, max_length=800)
    focus: str = Field("", max_length=20)
