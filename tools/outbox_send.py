"""Send step for Claude-driven sending (option A): the pipeline never talks to Gmail; a Claude session
does, through the Composio Gmail tool, using these three commands so every send-time invariant of
send_queued.py still holds.

Usage:  python tools/outbox_send.py list  --client NAME     read-only: rows that may be sent now
        python tools/outbox_send.py claim --client NAME --id N   re-check + claim row N ('sending')
        python tools/outbox_send.py mark  --client NAME --id N --result sent|failed|unconfirmed [--error TEXT]
        from tools.outbox_send import list_due, claim, mark

.env variables: DB_PATH not used; pass --db for a non-default database.
Files:  data/jobs.db (outbox, jobs, company_cooldowns), clients/<name>.json, profiles/<name>.json.
State:  outbox.status: queued/approved/send_failed -> sending -> sent | send_failed | held.
Output: JSON on stdout. {"refused": reason} means nothing may be sent. Exit 0 always except usage errors.

Procedure for the Claude session (never skip a step, never send a row that `claim` did not return):
  1. `list`  -> rows (id, to, subject, body, cv_file). Empty list or "refused": stop.
  2. for each row, in order:  `claim --id N`  -> payload, or {"refused"}: skip the row.
  3. send the payload with GMAIL_SEND_EMAIL (account alias joshua-outreach), CV attached.
  4. `mark --id N --result sent`        when Composio reports success;
     `mark --id N --result failed --error ...`      when the tool reported a definite error (nothing sent);
     `mark --id N --result unconfirmed --error ...` when the outcome is unknown (timeout): never retried.
  A row left 'sending' (session died between claim and mark) is never resent: check the Gmail Sent folder.

Invariants kept from send_queued.py: nothing sends while the profile has needs_confirmation (or cannot be
read); the review window / operator approval is honoured (due_for_send); daily_cap counts rows sent today
(UTC) and `list`/`claim` refuse beyond it; the draft is re-checked right before claiming; the recipient must be
one plain address; the claim is atomic and at-most-once.
"""
import argparse
import json
import logging
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from dotenv import load_dotenv  # noqa: E402

from tools import db  # noqa: E402
from tools.draft_email import check  # noqa: E402
from tools.models import ClientConfig  # noqa: E402
from tools.queue_review import _utc, due_for_send  # noqa: E402
from tools.send_queued import _ADDRESS, _load_profile, _record_sent, _set  # noqa: E402

log = logging.getLogger("outbox_send")


def _sent_today(conn, client: ClientConfig, now: datetime) -> int:
    day = _utc(now).date().isoformat()
    return conn.execute("SELECT COUNT(*) FROM outbox WHERE client = ? AND status = 'sent' AND sent_at LIKE ?",
                        (client.name, day + "%")).fetchone()[0]


def _gate(conn, client: ClientConfig, now: datetime, profile=None):
    """(profile, None, remaining) when sending may proceed, else (None, reason, 0)."""
    profile, reason = _load_profile(client, profile)
    if reason:
        return None, reason, 0
    remaining = client.daily_cap - _sent_today(conn, client, now)
    if remaining <= 0:
        return None, f"daily cap of {client.daily_cap} already reached today", 0
    return profile, None, remaining


def _cv_file(item: dict) -> Path:
    cv = Path(item["cv_path"] or "")
    return cv if cv.is_absolute() else ROOT / cv


def _payload(item: dict) -> dict:
    cv = _cv_file(item)
    return {"id": item["id"], "to": item["to_email"], "subject": item["subject"], "body": item["body"],
            "cv_file": str(cv), "cv_name": cv.name}


def _problems(conn, item: dict, client: ClientConfig, profile) -> list[str]:
    job = db.get_job(conn, item["job_id"])
    if job is None:
        return ["job no longer exists"]
    if not _ADDRESS.match(item["to_email"] or ""):
        return ["recipient is not a single plain email address"]
    cv = _cv_file(item)
    if not cv.is_file() or cv.stat().st_size == 0:
        return [f"CV file {cv.name or '(none)'} is missing or empty"]
    return check({"subject": item["subject"], "body": item["body"]}, job, client, profile=profile)


def list_due(conn, client: ClientConfig, now: datetime | None = None, *, profile=None) -> dict:
    now = _utc(now or datetime.now(timezone.utc))
    profile, reason, remaining = _gate(conn, client, now, profile)
    if reason:
        return {"refused": reason, "rows": []}
    rows = [_payload(i) for i in due_for_send(conn, client, now)
            if not _problems(conn, i, client, profile)][:remaining]
    return {"refused": None, "remaining_today": remaining, "rows": rows}


def claim(conn, client: ClientConfig, outbox_id: int, now: datetime | None = None, *, profile=None) -> dict:
    now = _utc(now or datetime.now(timezone.utc))
    profile, reason, _ = _gate(conn, client, now, profile)
    if reason:
        return {"refused": reason}
    item = next((i for i in due_for_send(conn, client, now) if i["id"] == outbox_id), None)
    if item is None:
        return {"refused": f"outbox {outbox_id} is not due for client {client.name}"}
    problems = _problems(conn, item, client, profile)
    if problems:
        _set(conn, outbox_id, "held", ("failed re-check before sending: " + "; ".join(problems))[:500])
        return {"refused": "held: " + "; ".join(problems)}
    claimed = conn.execute("UPDATE outbox SET status = 'sending', error = NULL WHERE id = ? AND status = ?",
                           (outbox_id, item["status"])).rowcount
    conn.commit()
    if claimed != 1:
        return {"refused": f"outbox {outbox_id} was claimed by someone else"}
    return {"refused": None, **_payload(item)}


def mark(conn, client: ClientConfig, outbox_id: int, result: str, error: str | None = None,
         now: datetime | None = None) -> dict:
    now = _utc(now or datetime.now(timezone.utc))
    row = conn.execute("SELECT * FROM outbox WHERE id = ? AND client = ?", (outbox_id, client.name)).fetchone()
    if row is None or row["status"] != "sending":
        return {"ok": False, "error": f"outbox {outbox_id} is not in 'sending' for client {client.name}"}
    if result == "sent":
        _record_sent(conn, dict(row), client, now)
    elif result == "unconfirmed":
        _set(conn, outbox_id, "held", ("unconfirmed: " + (error or "outcome unknown"))[:300])
    elif result == "failed":
        _set(conn, outbox_id, "send_failed", (error or "send failed")[:300])
        conn.execute("UPDATE jobs SET status = 'send_failed' WHERE id = ?", (row["job_id"],))
        conn.commit()
    else:
        return {"ok": False, "error": f"unknown result {result!r}"}
    return {"ok": True}


def main(argv: list[str] | None = None) -> int:
    load_dotenv(ROOT / ".env")  # same database as the pipeline (Supabase when configured)
    ap = argparse.ArgumentParser(description="Claude-driven send step (see module docstring).")
    ap.add_argument("action", choices=["list", "claim", "mark"])
    ap.add_argument("--client", required=True)
    ap.add_argument("--id", type=int)
    ap.add_argument("--result", choices=["sent", "failed", "unconfirmed"])
    ap.add_argument("--error")
    ap.add_argument("--db", default=str(ROOT / "data" / "jobs.db"))
    args = ap.parse_args(argv)
    if args.action in ("claim", "mark") and args.id is None:
        ap.error("--id is required")
    if args.action == "mark" and not args.result:
        ap.error("--result is required")
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s", stream=sys.stderr)
    client = ClientConfig.load(ROOT / "clients" / f"{args.client}.json")
    conn = db.connect(Path(args.db))
    try:
        db.init_schema(conn)
        if args.action == "list":
            out = list_due(conn, client)
        elif args.action == "claim":
            out = claim(conn, client, args.id)
        else:
            out = mark(conn, client, args.id, args.result, args.error)
    finally:
        conn.close()
    print(json.dumps(out, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
