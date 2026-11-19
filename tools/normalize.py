"""Text cleaning and cross-source dedupe: the funnel every harvester feeds into.

Usage:  from tools import normalize
        stats = normalize.ingest(conn, jobs)   # {"new": int, "duplicate": int}
        h = normalize.content_hash(job); text = normalize.clean_text(raw)

.env variables: none.
Files: none (writes through tools.db to the jobs DB).
State: jobs rows keyed by content_hash; repeat sightings go to the duplicates table.
Output: functions return values; nothing is printed. List order is preserved, so the
  first source listed for a job wins. Jobs with no usable company (None, empty, or only a suffix like "Ltd") hash on body text instead.
"""
import hashlib
import html
import re
import sqlite3

from tools import db
from tools.models import JobPosting

_ZERO_WIDTH = re.compile("[\u200b\u200c\u200d\u2060\ufeff]")
_PUNCT = re.compile(r"[^\w\s]")
_SPACE = re.compile(r"\s+")
_COMPANY_SUFFIXES = {"ltd", "limited", "inc", "llc", "plc"}


def clean_text(raw: str) -> str:
    """Unescape HTML entities, drop zero-width characters, collapse whitespace."""
    text = _ZERO_WIDTH.sub("", html.unescape(raw))
    return _SPACE.sub(" ", text).strip()


def _norm(text: str) -> str:
    """Lowercase, strip punctuation, collapse whitespace."""
    return _SPACE.sub(" ", _PUNCT.sub(" ", clean_text(text).lower())).strip()


def _norm_company(company: str) -> str:
    return " ".join(w for w in _norm(company).split() if w not in _COMPANY_SUFFIXES)


def content_hash(job: JobPosting) -> str:
    """sha256 of normalized company|title|location; body text when company is absent or normalizes to nothing."""
    if not job.company or not _norm_company(job.company):
        key = _norm(job.body)
    else:
        key = "|".join([_norm_company(job.company), _norm(job.title), _norm(job.location or "")])
    return hashlib.sha256(key.encode("utf-8")).hexdigest()


def ingest(conn: sqlite3.Connection, jobs: list[JobPosting]) -> dict:
    """Upsert jobs in order; record repeat sightings in duplicates."""
    stats = {"new": 0, "duplicate": 0}
    for job in jobs:
        job_id, was_new = db.upsert_job(conn, job, content_hash(job))
        if was_new:
            stats["new"] += 1
            continue
        stats["duplicate"] += 1
        conn.execute("INSERT INTO duplicates (job_id, source, source_url) VALUES (?, ?, ?)",
                     (job_id, job.source, job.source_url))
        conn.commit()
    return stats
