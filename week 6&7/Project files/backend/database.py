import os
import shutil
import sqlite3
from pathlib import Path


BASE_DIR = Path(__file__).resolve().parent
DATABASE_PATH = Path(os.getenv("DATABASE_PATH", str(BASE_DIR / "database.db")))
LEGACY_DATABASE_PATH = BASE_DIR / "database.db"


# Keep existing data if the old database exists but database.db does not.
if not DATABASE_PATH.exists() and LEGACY_DATABASE_PATH.exists():
    shutil.copy2(LEGACY_DATABASE_PATH, DATABASE_PATH)


def get_db_connection():
    database_path = Path(DATABASE_PATH)
    database_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(database_path, timeout=30)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON;")
    return conn


def init_app_tables():
    """Create missing application tables without replacing existing data."""
    conn = get_db_connection()
    try:
        conn.executescript("""
            CREATE TABLE IF NOT EXISTS users (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                name TEXT NOT NULL,
                email TEXT NOT NULL UNIQUE,
                password TEXT NOT NULL,
                created_at TEXT DEFAULT CURRENT_TIMESTAMP
            );

            CREATE TABLE IF NOT EXISTS resumes (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                user_id INTEGER NOT NULL,
                filename TEXT NOT NULL,
                file_name TEXT,
                file_path TEXT NOT NULL,
                resume_text TEXT,
                extracted_text TEXT,
                summary TEXT,
                programming_languages TEXT,
                technical_skills TEXT,
                soft_skills TEXT,
                education TEXT,
                experience TEXT,
                strengths TEXT,
                weaknesses TEXT,
                created_at TEXT DEFAULT CURRENT_TIMESTAMP,
                FOREIGN KEY (user_id) REFERENCES users(id)
            );

            CREATE TABLE IF NOT EXISTS jobs (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                title TEXT NOT NULL,
                company TEXT NOT NULL,
                location TEXT,
                description TEXT,
                required_skills TEXT,
                salary TEXT,
                job_type TEXT,
                created_at TEXT DEFAULT CURRENT_TIMESTAMP
            );

            CREATE TABLE IF NOT EXISTS job_matches (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                resume_id INTEGER NOT NULL,
                job_id INTEGER NOT NULL,
                match_score REAL DEFAULT 0,
                explanation TEXT,
                matched_skills TEXT,
                missing_skills TEXT,
                preferred_matched_skills TEXT,
                improvement_plan TEXT,
                suitability TEXT,
                is_suitable INTEGER DEFAULT 0,
                match_status TEXT DEFAULT 'completed',
                UNIQUE (resume_id, job_id),
                FOREIGN KEY (resume_id) REFERENCES resumes(id),
                FOREIGN KEY (job_id) REFERENCES jobs(id)
            );
        """)
        conn.commit()
    finally:
        conn.close()


def init_coach_tables():
    """Anonymous feedback tables for the Career & Interview Coach."""
    conn = get_db_connection()
    try:
        conn.executescript("""
            CREATE TABLE IF NOT EXISTS coach_feedback (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                response_id TEXT NOT NULL,
                rating TEXT NOT NULL CHECK (rating IN ('up', 'down')),
                reason TEXT,
                focus TEXT,
                created_at TEXT DEFAULT CURRENT_TIMESTAMP
            );

            CREATE TABLE IF NOT EXISTS coach_challenges (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                response_id TEXT NOT NULL,
                category TEXT NOT NULL,
                reason TEXT NOT NULL,
                focus TEXT,
                status TEXT DEFAULT 'open',
                created_at TEXT DEFAULT CURRENT_TIMESTAMP
            );

            CREATE TABLE IF NOT EXISTS coach_sessions (
                session_id TEXT PRIMARY KEY,
                persona_id TEXT NOT NULL DEFAULT 'mariam',
                confidence REAL NOT NULL DEFAULT 0,
                rationale TEXT NOT NULL DEFAULT '',
                persona_scores TEXT NOT NULL DEFAULT '{"mariam":0.333333,"daniel":0.333333,"aiko":0.333334}',
                persona_signals TEXT NOT NULL DEFAULT '[]',
                persona_clarification_asked INTEGER NOT NULL DEFAULT 0,
                override_persona_id TEXT,
                rubric_weights TEXT NOT NULL DEFAULT '{"clarity":40,"relevance":30,"evidence":30}',
                interview_count INTEGER NOT NULL DEFAULT 0,
                interview_started INTEGER NOT NULL DEFAULT 0,
                updated_at TEXT DEFAULT CURRENT_TIMESTAMP
            );
        """)
        _add_columns(conn.cursor(), "coach_sessions", {
            "persona_scores": "TEXT NOT NULL DEFAULT '{\"mariam\":0.333333,\"daniel\":0.333333,\"aiko\":0.333334}'",
            "persona_signals": "TEXT NOT NULL DEFAULT '[]'",
            "persona_clarification_asked": "INTEGER NOT NULL DEFAULT 0",
        })
        conn.commit()
    finally:
        conn.close()


def _add_columns(cursor, table_name, columns):
    """Add missing SQLite columns without deleting existing data."""
    cursor.execute(f"PRAGMA table_info({table_name})")
    existing = {row["name"] for row in cursor.fetchall()}

    for column, column_type in columns.items():
        if column not in existing:
            cursor.execute(
                f"ALTER TABLE {table_name} ADD COLUMN {column} {column_type}"
            )


def add_missing_job_columns():
    """
    Non-destructive database migration.

    The application stores structured JSON in SQLite TEXT columns.
    Existing rows are preserved; only missing columns are added.
    """
    connection = get_db_connection()

    try:
        cursor = connection.cursor()

        _add_columns(cursor, "jobs", {
            "location": "TEXT",
            "salary": "TEXT",
            "job_type": "TEXT"
        })

        _add_columns(cursor, "resumes", {
            "filename": "TEXT",
            "file_name": "TEXT",
            "file_path": "TEXT",
            "resume_text": "TEXT",
            "extracted_text": "TEXT",
            "summary": "TEXT",
            "programming_languages": "TEXT",
            "technical_skills": "TEXT",
            "soft_skills": "TEXT",
            "education": "TEXT",
            "experience": "TEXT",
            "strengths": "TEXT",
            "weaknesses": "TEXT",
            "analysis_json": "TEXT"
        })

        _add_columns(cursor, "job_matches", {
            "matched_skills": "TEXT",
            "missing_skills": "TEXT",
            "preferred_matched_skills": "TEXT",
            "improvement_plan": "TEXT",
            "suitability": "TEXT",
            "is_suitable": "INTEGER DEFAULT 0",
            "match_status": "TEXT DEFAULT 'completed'"
        })

        cursor.execute(
            "UPDATE resumes SET file_name = filename WHERE file_name IS NULL AND filename IS NOT NULL"
        )
        cursor.execute(
            "UPDATE resumes SET extracted_text = resume_text WHERE extracted_text IS NULL AND resume_text IS NOT NULL"
        )

        connection.commit()

    finally:
        connection.close()
