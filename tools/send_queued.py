"""Send the queued applications that are due, from the client's own Gmail, with the CV attached.

Usage:  python tools/send_queued.py --client NAME [--db PATH]
        python tools/send_queued.py --auth      one-time / repair: interactive Google login (browser)
        from tools.send_queued import run, send_one, gmail_service

.env variables: none. Secrets live in credentials.json (OAuth desktop client) and token.json
        (created by --auth); both are gitignored and neither is ever logged.
Files:  data/jobs.db (reads/writes outbox, company_cooldowns, jobs.status), clients/<name>.json,
        profiles/<name>.json, each outbox row's cv_path (a PDF).
State:  outbox.status: queued/approved/send_failed -> sending -> sent | send_failed | held.
Output: run() returns {"sent", "failed", "held", "refused"}; refused is None, or the reason nothing was
        attempted. The CLI prints it and exits 0, 1 on error, 2 when Gmail needs --auth.

Only the gmail.send scope is requested: this tool can send mail and cannot read any.

Safety rules, each of which exists because an email to an employer cannot be recalled:
  - NOTHING is sent while profiles/<name>.json has needs_confirmation set, or cannot be read.
  - The daily cap counts SUCCESSFUL sends only. A failure does not use a slot and the loop moves on;
    the quota is never padded: fewer qualifying items means fewer sends.
  - At most once. A row is claimed (status 'sending', committed) before Gmail is called, and only a
    claim that changes exactly one row proceeds. 'sending', 'sent', 'held' and 'rejected' rows are never
    selected. If the process dies mid-send, or the result cannot be recorded, the row stays 'sending'
    for a human; it is never resent. A failure whose outcome is unknown (timeout, dropped connection)
    is 'held' with an "unconfirmed" note, not retried; only failures where Gmail definitely did not
    accept the message (an API error, a missing CV) are 'send_failed' and retried next run.
  - The draft is re-checked (draft_email.check with the client's profile) immediately before sending;
    a draft that now fails is 'held' with the reasons.
  - The recipient must be one plain address; anything else is 'held'.
"""
import argparse
import base64
import http.client
import json
import logging
import re
import socket
import sys
from datetime import datetime, timezone
from email.message import EmailMessage
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:  # allow `python tools/send_queued.py`
    sys.path.insert(0, str(ROOT))

from google.auth.exceptions import RefreshError  # noqa: E402
from google.auth.transport.requests import Request  # noqa: E402
from google.oauth2.credentials import Credentials  # noqa: E402
from google_auth_oauthlib.flow import InstalledAppFlow  # noqa: E402
from googleapiclient.discovery import build  # noqa: E402
from googleapiclient.errors import HttpError  # noqa: E402

from tools import db  # noqa: E402
from tools.draft_email import check  # noqa: E402
from tools.extract_contact import cooldown_key  # noqa: E402
from tools.models import ClientConfig, MasterProfile  # noqa: E402
from tools.queue_review import _utc, due_for_send  # noqa: E402

log = logging.getLogger("send_queued")

SCOPES = ["https://www.googleapis.com/auth/gmail.send"]
TOKEN = ROOT / "token.json"
CREDENTIALS = ROOT / "credentials.json"
_ADDRESS = re.compile(r"^[^@\s,;<>()\[\]\"']+@[^@\s,;<>()\[\]\"']+\.[^@\s,;<>()\[\]\"']+$")
# The request may have reached Gmail before these were raised, so the message may have been delivered.
_UNCONFIRMED = (TimeoutError, socket.timeout, ConnectionResetError, ConnectionAbortedError,
                http.client.RemoteDisconnected, http.client.IncompleteRead, http.client.BadStatusLine)


class NeedsAuth(Exception):
    pass


def gmail_service(interactive: bool = False):
    """Gmail API client. Never opens a browser unless interactive=True (--auth)."""
    creds = Credentials.from_authorized_user_file(str(TOKEN), SCOPES) if TOKEN.exists() else None
    try:
        if creds and creds.valid:
            pass
        elif creds and creds.refresh_token:
            creds.refresh(Request())
            TOKEN.write_text(creds.to_json())
        else:
            raise RefreshError("no usable token")
    except RefreshError as exc:
        if not interactive:
            raise NeedsAuth(f"Google login expired or missing ({exc}). "
                            "Run: python tools/send_queued.py --auth") from exc
        flow = InstalledAppFlow.from_client_secrets_file(str(CREDENTIALS), SCOPES)
        creds = flow.run_local_server(port=0)
        TOKEN.write_text(creds.to_json())
    return build("gmail", "v1", credentials=creds, cache_discovery=False)


def _build_message(item: dict, client: ClientConfig) -> EmailMessage:
    msg = EmailMessage()
    msg["To"] = item["to_email"]
    msg["From"] = client.email
    msg["Subject"] = item["subject"]
    msg.set_content(item["body"])
    cv = Path(item["cv_path"] or "")
    cv = cv if cv.is_absolute() else ROOT / cv
    data = cv.read_bytes()  # FileNotFoundError / OSError when the CV is missing
    if not data:
        raise OSError(f"CV file {cv.name} is empty")
    msg.add_attachment(data, maintype="application", subtype="pdf", filename=cv.name)
    return msg


def send_one(service, item: dict, client: ClientConfig) -> dict:
    """Send one outbox row. {"ok": True, "error": None} or {"ok": False, "error": text}.
    An error starting "unconfirmed:" means Gmail may have delivered the message; never retry it."""
    try:
        raw = base64.urlsafe_b64encode(_build_message(item, client).as_bytes()).decode("ascii")
    except (OSError, ValueError) as exc:  # nothing has been sent
        return {"ok": False, "error": f"could not build the message: {type(exc).__name__}: {exc}"[:300]}
    try:
        service.users().messages().send(userId="me", body={"raw": raw}).execute()
    except HttpError as exc:
        return {"ok": False, "error": f"Gmail API error {getattr(exc.resp, 'status', '?')}: "
                                      f"{getattr(exc, 'reason', '') or ''}"[:300]}
    except _UNCONFIRMED as exc:
        return {"ok": False, "error": f"unconfirmed: {type(exc).__name__}: {exc}"[:300]}
    except Exception as exc:
        return {"ok": False, "error": f"{type(exc).__name__}: {exc}"[:300]}
    return {"ok": True, "error": None}


def _set(conn, outbox_id: int, status: str, error: str | None = None) -> None:
    conn.execute("UPDATE outbox SET status = ?, error = ? WHERE id = ?", (status, error, outbox_id))
    conn.commit()


def _record_sent(conn, item: dict, client: ClientConfig, now: datetime) -> None:
    """Mark the row sent, start the company cooldown and mark the job sent, in one transaction."""
    stamp = _utc(now).isoformat()
    conn.execute("UPDATE outbox SET status = 'sent', sent_at = ?, error = NULL WHERE id = ?",
                 (stamp, item["id"]))
    key = cooldown_key(conn, item["job_id"])  # opaque: a domain, an address or a company name
    if key:
        conn.execute("INSERT INTO company_cooldowns (client, company, last_sent_at) VALUES (?, ?, ?) "
                     "ON CONFLICT (client, company) DO UPDATE SET last_sent_at = excluded.last_sent_at",
                     (client.name, key, stamp))
    conn.execute("UPDATE jobs SET status = 'sent' WHERE id = ?", (item["job_id"],))
    conn.commit()


def _load_profile(client: ClientConfig, profile: MasterProfile | None):
    """(profile, None) when sending may proceed, else (None, the reason it may not)."""
    if profile is None:
        try:
            profile = MasterProfile.load(ROOT / "profiles" / f"{client.name}.json")
        except Exception as exc:
            return None, f"profile for {client.name} could not be read ({type(exc).__name__}); not sending"
    if profile.needs_confirmation:
        return None, (f"profile for {client.name} still has needs_confirmation set; nothing is sent "
                      "until the CV data is confirmed")
    return profile, None


def run(conn, client: ClientConfig, now: datetime | None = None, service=None, *,
        profile: MasterProfile | None = None) -> dict:
    """Send due items until client.daily_cap SUCCESSFUL sends. See the module docstring."""
    now = _utc(now or datetime.now(timezone.utc))
    stats = {"sent": 0, "failed": 0, "held": 0, "refused": None}
    profile, reason = _load_profile(client, profile)
    if reason:
        log.warning(reason)
        stats["refused"] = reason
        return stats
    if client.daily_cap <= 0:
        return stats
    for item in due_for_send(conn, client, now):
        if stats["sent"] >= client.daily_cap:
            break
        try:
            if service is None:
                service = gmail_service()
            outcome = _process(conn, item, client, profile, now, service)
        except NeedsAuth as exc:
            stats["refused"] = str(exc)
            log.error("%s", exc)
            break
        except Exception as exc:  # one bad item must not stop the others; its row stays unsent or 'sending'
            conn.rollback()
            log.error("outbox %s: unexpected %s: %s", item["id"], type(exc).__name__, exc)
            continue
        if outcome in stats:
            stats[outcome] += 1
    log.info("send run for %s: %s", client.name, stats)
    return stats


def _process(conn, item: dict, client: ClientConfig, profile: MasterProfile, now: datetime,
             service) -> str | None:
    """Handle one due row. Returns 'sent', 'failed', 'held', or None when it was skipped."""
    oid = item["id"]
    job = db.get_job(conn, item["job_id"])
    if job is None:
        _set(conn, oid, "held", "job no longer exists")
        return "held"
    if not _ADDRESS.match(item["to_email"] or ""):
        _set(conn, oid, "held", "recipient is not a single plain email address")
        return "held"
    problems = check({"subject": item["subject"], "body": item["body"]}, job, client, profile=profile)
    if problems:
        log.warning("outbox %s held at send time: %s", oid, "; ".join(problems))
        _set(conn, oid, "held", ("failed re-check before sending: " + "; ".join(problems))[:500])
        return "held"
    # Claim the row. The status it had when selected must still hold, or someone else moved it.
    claimed = conn.execute("UPDATE outbox SET status = 'sending', error = NULL WHERE id = ? AND status = ?",
                           (oid, item["status"])).rowcount
    conn.commit()
    if claimed != 1:
        return None
    result = send_one(service, item, client)
    if result["ok"]:
        try:
            _record_sent(conn, item, client, now)
        except Exception as exc:  # it WAS sent; leave the row 'sending' so it is never resent
            conn.rollback()
            log.error("outbox %s was sent but could not be recorded (%s: %s); left as 'sending'",
                      oid, type(exc).__name__, exc)
        return "sent"
    error = result["error"] or "unknown error"
    if error.startswith("unconfirmed:"):
        _set(conn, oid, "held", error)
        log.error("outbox %s: delivery unconfirmed, held for a human: %s", oid, error)
        return "held"
    _set(conn, oid, "send_failed", error)
    conn.execute("UPDATE jobs SET status = 'send_failed' WHERE id = ?", (item["job_id"],))
    conn.commit()
    log.warning("outbox %s send failed: %s", oid, error)
    return "failed"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Send due queued applications.")
    ap.add_argument("--client", help="client name (clients/<name>.json)")
    ap.add_argument("--db", default=str(ROOT / "data" / "jobs.db"))
    ap.add_argument("--auth", action="store_true", help="interactive Google login, then exit")
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    if args.auth:
        gmail_service(interactive=True)
        print("Gmail authorised (gmail.send only).")
        return 0
    if not args.client:
        ap.error("--client is required")
    client = ClientConfig.load(ROOT / "clients" / f"{args.client}.json")
    conn = db.connect(Path(args.db))
    try:
        db.init_schema(conn)
        stats = run(conn, client)
    finally:
        conn.close()
    print(json.dumps(stats))
    if stats["refused"] and "Google login" in stats["refused"]:
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
