"""
database.py - SQLite storage (parameterized queries only).

Privacy design: name, e-mail and phone are NEVER written to the database.
Only skills, section counts, the score and the feedback are stored.
"""
import json
import os
import secrets
import sqlite3
from datetime import datetime

import config

SCHEMA = """
CREATE TABLE IF NOT EXISTS resume_analysis (
    analysis_id       INTEGER PRIMARY KEY AUTOINCREMENT,
    candidate_demo_id TEXT NOT NULL,
    resume_filename   TEXT,
    upload_timestamp  TEXT NOT NULL,
    extracted_info    TEXT,
    quality_score     INTEGER,
    analysis_summary  TEXT
);
CREATE TABLE IF NOT EXISTS job_matching (
    match_id          INTEGER PRIMARY KEY AUTOINCREMENT,
    analysis_id       INTEGER,
    job_title         TEXT,
    job_description   TEXT,
    similarity_score  REAL,
    matching_skills   TEXT,
    missing_skills    TEXT,
    recommendations   TEXT,
    FOREIGN KEY (analysis_id) REFERENCES resume_analysis(analysis_id) ON DELETE CASCADE
);
CREATE TABLE IF NOT EXISTS feedback (
    feedback_id       INTEGER PRIMARY KEY AUTOINCREMENT,
    user_question     TEXT,
    feedback_type     TEXT NOT NULL,
    feedback_comment  TEXT,
    created_at        TEXT NOT NULL
);
"""


def get_connection(db_path=None):
    db_path = db_path or config.DB_PATH
    folder = os.path.dirname(db_path)
    if folder:
        os.makedirs(folder, exist_ok=True)
    conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    return conn


def init_db(db_path=None):
    """Create the tables if they do not exist."""
    with get_connection(db_path) as conn:
        conn.executescript(SCHEMA)


def _now():
    return datetime.now().isoformat(timespec="seconds")


def redact_info(info):
    """Keep only non-identifying parts of the extracted information."""
    return {
        "technical_skills": info.get("technical_skills", []),
        "soft_skills": info.get("soft_skills", []),
        "counts": {k: len(info.get(k) or []) for k in
                   ("education", "experience", "internships", "projects", "certifications")},
    }


def save_analysis(info, score, summary, filename=None, db_path=None):
    """Store one analysis (without personal data). Returns the new analysis_id."""
    shown_name = filename if (filename and config.STORE_RESUME_FILENAME) else "(not stored)"
    demo_id = "CAND-" + secrets.token_hex(4).upper()
    with get_connection(db_path) as conn:
        cur = conn.execute(
            "INSERT INTO resume_analysis (candidate_demo_id, resume_filename, upload_timestamp,"
            " extracted_info, quality_score, analysis_summary) VALUES (?, ?, ?, ?, ?, ?)",
            (demo_id, shown_name, _now(), json.dumps(redact_info(info)), int(score), summary))
        return cur.lastrowid


def save_job_match(analysis_id, job_title, job_description, similarity,
                   matching, missing, recommendations, db_path=None):
    with get_connection(db_path) as conn:
        cur = conn.execute(
            "INSERT INTO job_matching (analysis_id, job_title, job_description, similarity_score,"
            " matching_skills, missing_skills, recommendations) VALUES (?, ?, ?, ?, ?, ?, ?)",
            (analysis_id, job_title, job_description, float(similarity),
             json.dumps(matching), json.dumps(missing), json.dumps(recommendations)))
        return cur.lastrowid


def save_feedback(question, feedback_type, comment, db_path=None):
    if feedback_type not in ("helpful", "not_helpful"):
        raise ValueError("feedback_type must be 'helpful' or 'not_helpful'")
    with get_connection(db_path) as conn:
        cur = conn.execute(
            "INSERT INTO feedback (user_question, feedback_type, feedback_comment, created_at)"
            " VALUES (?, ?, ?, ?)", (question, feedback_type, comment, _now()))
        return cur.lastrowid


def delete_analysis(analysis_id, db_path=None):
    """User-controlled deletion. Returns True if a row was removed."""
    with get_connection(db_path) as conn:
        cur = conn.execute("DELETE FROM resume_analysis WHERE analysis_id = ?", (analysis_id,))
        return cur.rowcount > 0


def get_analysis(analysis_id, db_path=None):
    with get_connection(db_path) as conn:
        row = conn.execute("SELECT * FROM resume_analysis WHERE analysis_id = ?", (analysis_id,)).fetchone()
        return dict(row) if row else None


def count_rows(table, db_path=None):
    if table not in ("resume_analysis", "job_matching", "feedback"):
        raise ValueError("unknown table")
    with get_connection(db_path) as conn:
        return conn.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0]


if __name__ == "__main__":
    init_db()
    print("Database ready at:", config.DB_PATH)
