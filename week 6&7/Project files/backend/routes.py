"""
Career & Interview Coach routes (HAI).

GET  /coach/greeting   Inform: AI disclosure, can / cannot do, onboarding samples
GET  /coach/rubric     Explain: rubric criteria and level descriptions
POST /coach/chat       Feedback with explanation, evidence, criterion, focus, limits
POST /coach/feedback   Enable feedback: thumbs up / down (anonymous)
POST /coach/challenge  Enable feedback: challenge weak or unsupported feedback
"""

import logging
import json
import re
import uuid

from fastapi import APIRouter, HTTPException

from . import coach
from .database import get_db_connection
from .models import (
    CoachChallengeRequest,
    CoachChatRequest,
    CoachChatResponse,
    CoachModeRequest,
    CoachRatingRequest,
    CoachRubricRequest,
)

logger = logging.getLogger("coach")

router = APIRouter(prefix="/coach", tags=["Career & Interview Coach"])

_RESPONSE_ID = re.compile(r"[0-9a-f]{32}")
_SESSION_ID = re.compile(r"[0-9a-f-]{16,64}", re.I)
MAX_TOTAL_INPUT = 9000
MAX_RESUME_CONTEXT_CHARS = 16000
RESUME_INTENTS = {"cv_summary", "cv_review", "skills_or_career_advice"}


def _check_session_id(session_id: str):
    if not _SESSION_ID.fullmatch(session_id):
        raise HTTPException(status_code=422, detail="Invalid session id.")


def _load_session(connection, session_id: str):
    row = connection.execute(
        "SELECT * FROM coach_sessions WHERE session_id = ?",
        (session_id,),
    ).fetchone()
    if row is None:
        return {
            "session_id": session_id,
            "persona_id": "mariam",
            "confidence": 0.0,
            "rationale": "I have not seen enough to adapt yet.",
            "persona_scores": {"mariam": 0.333333, "daniel": 0.333333, "aiko": 0.333334},
            "persona_signals": [],
            "persona_clarification_asked": 0,
            "override_persona_id": None,
            "rubric_weights": dict(coach.DEFAULT_RUBRIC_WEIGHTS),
            "interview_count": 0,
            "interview_started": 0,
        }
    session = dict(row)
    try:
        weights = json.loads(session["rubric_weights"])
        if set(weights) != set(coach.FOCUS_OPTIONS):
            raise ValueError("Invalid rubric criteria")
        session["rubric_weights"] = weights
    except (TypeError, ValueError, json.JSONDecodeError):
        logger.warning("Invalid stored rubric for a coach session; using defaults.")
        session["rubric_weights"] = dict(coach.DEFAULT_RUBRIC_WEIGHTS)
    try:
        scores = json.loads(session.get("persona_scores") or "{}")
        if not isinstance(scores, dict) or set(scores) != {"mariam", "daniel", "aiko"}:
            raise ValueError("Invalid persona scores")
        session["persona_scores"] = scores
    except (TypeError, ValueError, json.JSONDecodeError):
        logger.warning("Invalid stored persona scores; using even defaults.")
        session["persona_scores"] = {"mariam": 0.333333, "daniel": 0.333333, "aiko": 0.333334}
    try:
        signals = json.loads(session.get("persona_signals") or "[]")
        session["persona_signals"] = signals if isinstance(signals, list) else []
    except (TypeError, ValueError, json.JSONDecodeError):
        session["persona_signals"] = []
    return session


def _save_session(connection, session):
    connection.execute(
        """
        INSERT INTO coach_sessions (
            session_id, persona_id, confidence, rationale, override_persona_id,
            persona_scores, persona_signals, persona_clarification_asked,
            rubric_weights, interview_count, interview_started, updated_at
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, CURRENT_TIMESTAMP)
        ON CONFLICT(session_id) DO UPDATE SET
            persona_id = excluded.persona_id,
            confidence = excluded.confidence,
            rationale = excluded.rationale,
            override_persona_id = excluded.override_persona_id,
            persona_scores = excluded.persona_scores,
            persona_signals = excluded.persona_signals,
            persona_clarification_asked = excluded.persona_clarification_asked,
            rubric_weights = excluded.rubric_weights,
            interview_count = excluded.interview_count,
            interview_started = excluded.interview_started,
            updated_at = CURRENT_TIMESTAMP
        """,
        (
            session["session_id"],
            session["persona_id"],
            session["confidence"],
            session["rationale"],
            session["override_persona_id"],
            json.dumps(session["persona_scores"]),
            json.dumps(session["persona_signals"]),
            session["persona_clarification_asked"],
            json.dumps(session["rubric_weights"]),
            session["interview_count"],
            session["interview_started"],
        ),
    )


def _check_response_id(response_id: str):
    if not _RESPONSE_ID.fullmatch(response_id):
        raise HTTPException(status_code=422, detail="Invalid response id.")


def _resume_value(value):
    if value is None:
        return []
    if isinstance(value, (list, dict)):
        return value
    if not isinstance(value, str) or not value.strip():
        return []
    try:
        return json.loads(value)
    except (TypeError, ValueError):
        return [value.strip()]


def _resume_context(resume):
    resume_text = resume.get("extracted_text") or resume.get("resume_text") or ""
    resume_text = coach.redact_pii(resume_text)
    if len(resume_text) > MAX_RESUME_CONTEXT_CHARS:
        resume_text = resume_text[:MAX_RESUME_CONTEXT_CHARS] + "\n[Resume text shortened for this request.]"

    analysis = {}
    stored = _resume_value(resume.get("analysis_json"))
    if isinstance(stored, dict):
        analysis.update(stored)
    for field in (
        "summary", "programming_languages", "technical_skills", "soft_skills",
        "education", "experience", "strengths", "weaknesses",
    ):
        value = _resume_value(resume.get(field))
        if value:
            analysis[field] = value
    analysis_text = coach.redact_pii(json.dumps(analysis, ensure_ascii=False))

    sections = []
    if resume_text.strip():
        sections.append("Extracted resume text:\n" + resume_text.strip())
    if analysis_text != "{}":
        sections.append("Stored resume analysis:\n" + analysis_text)
    return "\n\n".join(sections)


def _contains_pasted_resume(message: str) -> bool:
    if len(message) >= 450 or len(message.splitlines()) >= 4:
        return True
    pasted = re.search(r"\b(?:cv|resume)\s*:\s*(.{80,})", message, re.I | re.S)
    return bool(pasted)


def _resume_clarification(intent: str, language: str) -> str:
    if language == "ar":
        return "لا أرى سيرة نشطة. ارفع سيرتك أو الصق نصا منقحا هنا لأجيب بناء عليها."
    if intent == "skills_or_career_advice":
        return "Upload a resume or paste redacted CV text so I can tailor the skills advice."
    return "I don't have an active resume. Upload one or paste redacted CV text here so I can answer from it."


@router.get("/greeting")
def greeting(language: str = "en"):
    return coach.get_greeting(language)


@router.get("/rubric")
def rubric(language: str = "en"):
    return coach.get_rubric(language)


@router.get("/session/{session_id}")
def get_session(session_id: str):
    _check_session_id(session_id)
    connection = get_db_connection()
    try:
        session = _load_session(connection, session_id)
        return {
            "session_id": session_id,
            "persona_id": session["override_persona_id"] or session["persona_id"],
            "confidence": 1.0 if session["override_persona_id"] else session["confidence"],
            "rationale": (
                f"You chose {session['override_persona_id'].title()} mode; automatic detection is paused."
                if session["override_persona_id"] else session["rationale"]
            ),
            "persona_signals": (
                ["Style is manually selected; automatic detection is paused."]
                if session["override_persona_id"] else session["persona_signals"]
            ),
            "manual_override": bool(session["override_persona_id"]),
            "rubric_weights": session["rubric_weights"],
            "interview_count": session["interview_count"],
            "interview_started": bool(session["interview_started"]),
        }
    finally:
        connection.close()


@router.post("/mode")
def set_mode(payload: CoachModeRequest):
    _check_session_id(payload.session_id)
    connection = get_db_connection()
    try:
        session = _load_session(connection, payload.session_id)
        if payload.persona_id == "auto":
            session["override_persona_id"] = None
            persona_id = session["persona_id"]
            confidence = session["confidence"]
            rationale = session["rationale"]
            manual_override = False
        else:
            session["override_persona_id"] = payload.persona_id
            persona_id = payload.persona_id
            confidence = 1.0
            rationale = f"You chose {persona_id.title()} mode; automatic detection is paused."
            manual_override = True
            session["interview_count"] = 0
            session["interview_started"] = 0
        _save_session(connection, session)
        connection.commit()
        return {
            "persona_id": persona_id,
            "confidence": confidence,
            "rationale": rationale,
            "persona_signals": (
                ["Style is manually selected; automatic detection is paused."]
                if manual_override else session["persona_signals"]
            ),
            "manual_override": manual_override,
            "rubric_weights": session["rubric_weights"],
        }
    except Exception:
        connection.rollback()
        logger.exception("Could not save coach mode.")
        raise HTTPException(status_code=500, detail="Could not save the selected mode. Please try again.")
    finally:
        connection.close()


@router.post("/rubric")
def update_rubric(payload: CoachRubricRequest):
    _check_session_id(payload.session_id)
    if set(payload.weights) != set(coach.FOCUS_OPTIONS):
        raise HTTPException(
            status_code=422,
            detail="Provide weights for clarity, relevance, and evidence.",
        )
    weights = payload.weights
    if any(not isinstance(value, int) or value < 0 or value > 100 for value in weights.values()):
        raise HTTPException(status_code=422, detail="Each rubric weight must be a whole number from 0 to 100.")
    if sum(weights.values()) != 100:
        raise HTTPException(status_code=422, detail="Rubric weights must add up to 100.")

    connection = get_db_connection()
    try:
        session = _load_session(connection, payload.session_id)
        if (session["override_persona_id"] or session["persona_id"]) != "aiko":
            raise HTTPException(status_code=403, detail="Choose Aiko mode to edit the advanced rubric.")
        session["rubric_weights"] = weights
        _save_session(connection, session)
        connection.commit()
        return {"rubric_weights": weights, "message": "Your rubric weights are saved for this session."}
    except HTTPException:
        raise
    except Exception:
        connection.rollback()
        logger.exception("Could not save rubric weights.")
        raise HTTPException(status_code=500, detail="Could not save rubric weights. Please try again.")
    finally:
        connection.close()


@router.post("/chat", response_model=CoachChatResponse)
def chat(request: CoachChatRequest):
    message = request.message.strip()
    if not message:
        raise HTTPException(status_code=422, detail="Please type a message first.")

    history = [
        {"role": t.role, "content": t.content.strip()}
        for t in request.history[-coach.MAX_HISTORY_TURNS:]
        if t.content.strip()
    ]

    total = len(message) + len(request.job_description) + len(request.interview_question) + sum(len(t["content"]) for t in history)
    if total > MAX_TOTAL_INPUT:
        raise HTTPException(status_code=422, detail="The text is too long. Please shorten it and try again.")

    session_id = request.session_id or uuid.uuid4().hex
    _check_session_id(session_id)
    connection = get_db_connection()
    try:
        session = _load_session(connection, session_id)
        safety_rule = coach.check_safety(
            message,
            extra_text=(
                f"{request.job_description}\n{request.interview_question}\n"
                + "\n".join(turn["content"] for turn in history)
            ),
        )
        intent_result = (
            {"intent": "unclear", "confidence": 0.0, "missing_info": []}
            if safety_rule else coach.classify_intent(message, history)
        )
        detected = coach.classify_persona(
            message,
            history,
            session["persona_scores"],
            session["persona_id"],
            allow_llm=not safety_rule,
        )
        session.update({
            "persona_id": detected["persona_id"],
            "confidence": detected["confidence"],
            "rationale": detected["rationale"],
            "persona_scores": detected["scores"],
            "persona_signals": detected["signal_reasons"],
        })
        if session["override_persona_id"]:
            persona_id = session["override_persona_id"]
            confidence = 1.0
            rationale = f"You chose {persona_id.title()} mode; automatic detection is paused."
            persona_signals = ["Style is manually selected; automatic detection is paused."]
        else:
            persona_id = detected["persona_id"]
            confidence = detected["confidence"]
            rationale = detected["rationale"]
            persona_signals = detected["signal_reasons"]

        language = coach.detect_language(message) if request.language == "auto" else request.language
        resume_source = None
        resume_context = ""
        resume_evidence_text = ""
        if request.resume_id is not None:
            if request.user_id is None:
                raise HTTPException(status_code=422, detail="A signed-in user is required to select a resume.")
            resume = connection.execute(
                "SELECT * FROM resumes WHERE id = ? AND user_id = ?",
                (request.resume_id, request.user_id),
            ).fetchone()
            if resume is None:
                raise HTTPException(
                    status_code=404,
                    detail="That resume is not available for this account. Choose another or upload it again.",
                )
            resume_data = dict(resume)
            resume_source = (
                resume_data.get("file_name")
                or resume_data.get("filename")
                or f"Resume {request.resume_id}"
            )
            resume_context = _resume_context(resume_data)
            resume_evidence_text = coach.redact_pii(
                resume_data.get("extracted_text") or resume_data.get("resume_text") or ""
            )

        if not safety_rule and not resume_source and intent_result["intent"] in RESUME_INTENTS:
            if _contains_pasted_resume(message):
                resume_context = coach.redact_pii(message)
                resume_source = "text you pasted"
                resume_evidence_text = resume_context
        if resume_context:
            intent_result["missing_info"] = [
                item for item in intent_result["missing_info"] if item != "resume"
            ]

        if safety_rule:
            response = coach.safe_response(
                safety_rule, request.focus, request.plain_language, language
            )
        elif intent_result["intent"] == "small_talk":
            response = coach.small_talk_response(
                language,
                persona_id,
                confidence,
                rationale,
                intent_result["confidence"],
            )
        elif intent_result["intent"] == "cv_line_feedback" and "cv_line" in intent_result["missing_info"]:
            response = coach.clarification_response(
                language,
                confidence,
                rationale,
                intent="cv_line_feedback",
                intent_confidence=intent_result["confidence"],
                missing_info=intent_result["missing_info"],
                resume_source=resume_source,
                answer=(
                    "Please paste the exact CV line you want me to fix."
                    if language != "ar" else "الصق سطر السيرة الذاتية الذي تريد تعديله."
                ),
            )
        elif (
            intent_result["intent"] == "interview_practice"
            and "interview_answer" in intent_result["missing_info"]
        ):
            response = coach.clarification_response(
                language,
                confidence,
                rationale,
                intent="interview_practice",
                intent_confidence=intent_result["confidence"],
                missing_info=intent_result["missing_info"],
                answer=(
                    "Paste your interview answer, or ask me to start with one practice question."
                    if language != "ar" else "الصق إجابتك أو اطلب مني بدء سؤال تدريبي واحد."
                ),
            )
        elif intent_result["intent"] == "unclear" or intent_result["confidence"] < 0.4:
            answer = None
            if session["persona_clarification_asked"]:
                answer = (
                    "Tell me the specific CV, interview, or career task you want to work on."
                    if language == "en" else "أخبرني بالمهمة المحددة في السيرة أو المقابلة أو المسار المهني."
                )
            else:
                session["persona_clarification_asked"] = 1
            response = coach.clarification_response(
                language,
                confidence,
                rationale,
                intent="unclear",
                intent_confidence=intent_result["confidence"],
                missing_info=intent_result["missing_info"],
                answer=answer or "",
            )
        elif (
            not safety_rule
            and not resume_context
            and intent_result["intent"] in RESUME_INTENTS
        ):
            intent_result["missing_info"] = ["resume"]
            response = coach.clarification_response(
                language,
                confidence,
                rationale,
                intent=intent_result["intent"],
                intent_confidence=intent_result["confidence"],
                missing_info=["resume"],
                answer=_resume_clarification(intent_result["intent"], language),
            )
        elif resume_source and not resume_context:
            intent_result["missing_info"] = ["resume_text"]
            response = coach.clarification_response(
                language,
                confidence,
                rationale,
                intent=intent_result["intent"],
                intent_confidence=intent_result["confidence"],
                missing_info=["resume_text"],
                resume_source=resume_source,
                answer=(
                    "This saved resume has no readable text. Upload it again or paste redacted CV text."
                    if language != "ar" else "لا يحتوي هذا الملف على نص مقروء. ارفعه مجددا أو الصق نصا منقحا."
                ),
            )
        else:
            if persona_id == "daniel" and not session["interview_started"] and coach.interview_start_requested(message):
                response = coach.interview_question_response(0, language, confidence, rationale)
                session["interview_started"] = 1
                session["interview_count"] = 0
            else:
                response = coach.run_coach(
                    message=message,
                    job_description=request.job_description.strip(),
                    interview_question=request.interview_question.strip(),
                    history=history,
                    focus=request.focus,
                    plain_language=request.plain_language or persona_id == "mariam",
                    language=request.language,
                    persona_id=persona_id,
                    rubric_weights=session["rubric_weights"],
                    intent=intent_result["intent"],
                    intent_confidence=intent_result["confidence"],
                    missing_info=intent_result["missing_info"],
                    resume_context=resume_context,
                    resume_source=resume_source,
                    resume_evidence_text=resume_evidence_text,
                )
                if persona_id == "daniel" and session["interview_started"] and response["type"] == "feedback":
                    completed = min(session["interview_count"] + 1, len(coach.INTERVIEW_QUESTIONS))
                    next_question = (
                        coach.INTERVIEW_QUESTIONS[completed]
                        if completed < len(coach.INTERVIEW_QUESTIONS) else None
                    )
                    session["interview_count"] = completed
                    response["interview_progress"] = {
                        "completed": completed,
                        "total": len(coach.INTERVIEW_QUESTIONS),
                        "next_question": next_question,
                    }
                    response["next_action"] = (
                        f"Next question ({completed + 1} of {len(coach.INTERVIEW_QUESTIONS)}): {next_question}"
                        if next_question
                        else "You completed all five practice questions. Review your tips and try again."
                    )

        response.update({
            "session_id": session_id,
            "persona_id": persona_id,
            "persona_confidence": confidence,
            "persona_rationale": rationale,
            "persona_signals": persona_signals,
            "manual_override": bool(session["override_persona_id"]),
            "intent": intent_result["intent"],
            "intent_confidence": intent_result["confidence"],
            "missing_info": intent_result["missing_info"],
            "resume_source": resume_source,
        })
        if response["persona_id"] == "aiko":
            response["rubric_weights"] = session["rubric_weights"]
        _save_session(connection, session)
        connection.commit()
        return response
    except coach.CoachError as error:
        raise HTTPException(status_code=error.status_code, detail=error.message)
    except HTTPException:
        raise
    except Exception:
        connection.rollback()
        logger.exception("Coach chat failed.")
        raise HTTPException(status_code=500, detail="The coach could not complete this request. Please try again.")
    finally:
        connection.close()


@router.post("/feedback")
def rate_response(payload: CoachRatingRequest):
    _check_response_id(payload.response_id)
    reason = coach.redact_pii(payload.reason.strip())[:500]

    connection = get_db_connection()
    try:
        connection.execute(
            "INSERT INTO coach_feedback (response_id, rating, reason, focus) VALUES (?, ?, ?, ?)",
            (payload.response_id, payload.rating, reason or None, payload.focus or None),
        )
        connection.commit()
    except Exception:
        logger.exception("Could not save rating")
        raise HTTPException(status_code=500, detail="Could not save your rating. Please try again.")
    finally:
        connection.close()

    return {"status": "saved", "message": "Thanks. Your rating was saved anonymously."}


@router.post("/challenge")
def challenge_response(payload: CoachChallengeRequest):
    _check_response_id(payload.response_id)
    reason = coach.redact_pii(payload.reason.strip())[:800]
    if len(reason) < 5:
        raise HTTPException(status_code=422, detail="Please explain what looks wrong in at least a few words.")

    connection = get_db_connection()
    try:
        cursor = connection.execute(
            "INSERT INTO coach_challenges (response_id, category, reason, focus) VALUES (?, ?, ?, ?)",
            (payload.response_id, payload.category, reason, payload.focus or None),
        )
        connection.commit()
        challenge_id = cursor.lastrowid
    except Exception:
        logger.exception("Could not save challenge")
        raise HTTPException(status_code=500, detail="Could not save your challenge. Please try again.")
    finally:
        connection.close()

    return {
        "status": "received",
        "challenge_id": challenge_id,
        "message": "Thanks. Your challenge was saved for the team to review. It does not change this answer automatically.",
    }
