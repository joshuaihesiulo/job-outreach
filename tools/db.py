"""SQLite storage for the job-outreach pipeline (schema kept Postgres-compatible).

Usage:  from tools import db
        conn = db.connect(Path("data/jobs.db")); db.init_schema(conn)
        job_id, was_new = db.upsert_job(conn, job, content_hash)

.env variables:
  DB_PATH  database file, relative to project root (default data/jobs.db); read by callers
Files: data/*.db (gitignored).
State: all pipeline state lives in these tables.
Output: functions return values; nothing is printed. jobs.status is one of:
  pending, gated_out, digest_only, scored, drafted, queued, sent, send_failed, failed.
"""
import sqlite3
from pathlib import Path

from tools.models import JobPosting

SCHEMA = """
CREATE TABLE IF NOT EXISTS jobs (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    content_hash TEXT NOT NULL UNIQUE,
    source TEXT NOT NULL,
    source_url TEXT NOT NULL,
    company TEXT,
    title TEXT NOT NULL,
    location TEXT,
    body TEXT NOT NULL,
    salary_text TEXT,
    posted_at TEXT,
    employer_domain TEXT,
    external_id TEXT,
    status TEXT NOT NULL DEFAULT 'pending',
    reachability TEXT,
    gate_reason TEXT,
    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
);
CREATE TABLE IF NOT EXISTS job_scores (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    job_id INTEGER NOT NULL REFERENCES jobs(id),
    client TEXT NOT NULL,
    score INTEGER,
    rationale TEXT,
    model TEXT,
    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
);
CREATE TABLE IF NOT EXISTS contacts (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    job_id INTEGER NOT NULL REFERENCES jobs(id),
    address TEXT NOT NULL,
    confidence TEXT NOT NULL CHECK (confidence IN ('verified', 'unverified', 'rejected')),
    reason TEXT,
    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
);
CREATE TABLE IF NOT EXISTS outbox (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    job_id INTEGER NOT NULL REFERENCES jobs(id),
    client TEXT NOT NULL,
    to_email TEXT NOT NULL,
    subject TEXT NOT NULL,
    body TEXT NOT NULL,
    cv_path TEXT,
    status TEXT NOT NULL DEFAULT 'queued',
    error TEXT,
    scheduled_at TEXT,
    sent_at TEXT,
    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
);
CREATE TABLE IF NOT EXISTS company_cooldowns (
    client TEXT NOT NULL,
    company TEXT NOT NULL,
    last_sent_at TEXT NOT NULL,
    PRIMARY KEY (client, company)
);
CREATE TABLE IF NOT EXISTS model_calls (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    provider TEXT NOT NULL,
    model TEXT,
    task TEXT NOT NULL,
    prompt_tokens INTEGER,
    completion_tokens INTEGER,
    est_cost_usd REAL,
    ok INTEGER NOT NULL DEFAULT 1,
    error TEXT,
    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
);
CREATE TABLE IF NOT EXISTS run_metrics (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    run_id TEXT NOT NULL,
    stage TEXT NOT NULL,
    metric TEXT NOT NULL,
    value INTEGER NOT NULL,
    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
);
CREATE TABLE IF NOT EXISTS duplicates (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    job_id INTEGER NOT NULL REFERENCES jobs(id),
    source TEXT NOT NULL,
    source_url TEXT NOT NULL,
    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
);
"""


def connect(path: Path) -> sqlite3.Connection:
    conn = sqlite3.connect(str(path))
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    return conn


def init_schema(conn: sqlite3.Connection) -> None:
    conn.executescript(SCHEMA)
    # additive migration for databases created before jobs.gate_reason existed
    if not any(r[1] == "gate_reason" for r in conn.execute("PRAGMA table_info(jobs)")):
        conn.execute("ALTER TABLE jobs ADD COLUMN gate_reason TEXT")
    conn.commit()


def upsert_job(conn: sqlite3.Connection, job: JobPosting, content_hash: str) -> tuple[int, bool]:
    cur = conn.execute(
        """INSERT INTO jobs (content_hash, source, source_url, company, title, location,
               body, salary_text, posted_at, employer_domain, external_id)
           VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
           ON CONFLICT(content_hash) DO NOTHING""",
        (content_hash, job.source, job.source_url, job.company, job.title, job.location,
         job.body, job.salary_text,
         job.posted_at.isoformat() if job.posted_at else None,
         job.employer_domain, job.external_id))
    conn.commit()
    row = conn.execute("SELECT id FROM jobs WHERE content_hash = ?", (content_hash,)).fetchone()
    return row["id"], cur.rowcount == 1


def get_job(conn: sqlite3.Connection, job_id: int) -> dict | None:
    row = conn.execute("SELECT * FROM jobs WHERE id = ?", (job_id,)).fetchone()
    return dict(row) if row else None
