"""The outbox: queue a checked draft for human review, and say which queued items may now be sent.

Usage:  from tools.queue_review import enqueue, due_for_send

.env variables: none.
Files:  data/jobs.db (reads and writes outbox; sets jobs.status = 'queued' on enqueue).
State:  outbox.status is one of
          queued       waiting out the review window (client.review_window_hours)
          approved     a human approved it in tools/review.py; sendable immediately
          rejected     a human rejected it; never sent
          held         the sender refused it (failed re-check, bad address, ...); never sent until a human acts
          sending      claimed by the sender; a send is in flight or its outcome is unknown; never retried
          sent         delivered; never selected again
          send_failed  Gmail definitely did not accept it; retried on the next run
Output: enqueue() returns the outbox id; due_for_send() returns outbox rows as dicts, oldest first.

due_for_send is the single definition of "may be sent now" (the sender adds the safety checks).
All times are UTC. created_at is stored as an ISO-8601 UTC string.
"""
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:  # allow `python tools/queue_review.py`
    sys.path.insert(0, str(ROOT))

from tools.models import ClientConfig  # noqa: E402

# Every status except 'rejected': a job in any of these is already spoken for.
LIVE = ("queued", "approved", "held", "send_failed", "sending", "sent")


def _utc(value: datetime) -> datetime:
    return value.replace(tzinfo=timezone.utc) if value.tzinfo is None else value.astimezone(timezone.utc)


def _stamp(value: datetime) -> str:
    return _utc(value).strftime("%Y-%m-%dT%H:%M:%S")


def _parse(text: str) -> datetime:
    """created_at as UTC, whether written by enqueue ('T') or by SQLite's CURRENT_TIMESTAMP (' ')."""
    return _utc(datetime.fromisoformat(text))


def enqueue(conn, job_id: int, client: ClientConfig, subject: str, body: str, cv_path: str,
            address: str, *, now: datetime | None = None) -> int:
    """Queue one draft. Returns the outbox id. A job already queued (or sent, held, ...) for this
    client is not queued twice: the existing row's id is returned, so one job can never be mailed
    twice. A rejected row does not block a re-queue."""
    existing = conn.execute(
        f"SELECT id FROM outbox WHERE job_id = ? AND client = ? AND status IN "
        f"({','.join('?' * len(LIVE))}) ORDER BY id LIMIT 1", (job_id, client.name, *LIVE)).fetchone()
    if existing:
        return existing["id"]
    created = _stamp(now or datetime.now(timezone.utc))
    cur = conn.execute(
        "INSERT INTO outbox (job_id, client, to_email, subject, body, cv_path, status, created_at) "
        "VALUES (?, ?, ?, ?, ?, ?, 'queued', ?)",
        (job_id, client.name, address, subject, body, cv_path, created))
    conn.execute("UPDATE jobs SET status = 'queued' WHERE id = ?", (job_id,))
    conn.commit()
    return cur.lastrowid


def due_for_send(conn, client: ClientConfig, now: datetime) -> list[dict]:
    """Outbox rows of `client` that may be sent at `now`, oldest first.

    SQL: SELECT * FROM outbox WHERE client = ? AND status IN ('approved', 'queued', 'send_failed')
         ORDER BY created_at, id
    then, for 'queued' rows only, the review window is applied in Python (created_at + window <= now),
    because created_at strings from different writers do not compare reliably as text.
      - client = ?               one client's queue only.
      - 'approved'               a human said yes: due immediately.
      - 'queued'                 due only once review_window_hours have passed, and never when the
                                 client requires operator approval (then only a human can release it).
      - 'send_failed'            Gmail rejected it earlier and it had already been released (approved or
                                 aged out): retried without waiting again.
      - everything else is absent: rejected, held, sent and sending are never returned.
    """
    now = _utc(now)
    statuses = ["approved", "send_failed"] if client.requires_operator_approval \
        else ["approved", "queued", "send_failed"]
    rows = conn.execute(
        f"SELECT * FROM outbox WHERE client = ? AND status IN ({','.join('?' * len(statuses))}) "
        "ORDER BY created_at, id", (client.name, *statuses)).fetchall()
    window = timedelta(hours=client.review_window_hours)
    due = []
    for row in rows:
        if row["status"] == "queued" and _parse(row["created_at"]) + window > now:
            continue
        due.append(dict(row))
    return due
