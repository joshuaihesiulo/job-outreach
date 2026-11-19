"""Harvest job posts from public Telegram channels through the t.me/s web preview.

Usage:  python tools/harvest_telegram.py [--channel NAME ...] [--dry-run]

.env variables: none. This source needs no account, login, API key or token: it reads
        the same public HTML page any browser can open (https://t.me/s/<channel>).
Files: config/telegram_channels.json  [{"channel": "...", "verified_on": "YYYY-MM-DD"}]
        data/jobs.db (SQLite; not touched under --dry-run).
State: none (re-runs are safe: normalize.ingest dedupes by content hash).
Output: prints one line per channel (jobs parsed) and, unless --dry-run, the new/duplicate
        counts. Exit 0 always: a channel that fails is logged and skipped.

Company handling: a post's company is extracted from its text ("Company: X", "X is hiring",
"... at X") or left as None. It is never the channel name: downstream, an emailed company
goes on a cooldown, so a channel-named placeholder would block the whole channel.
A job with company None is stored with jobs.reachability = 'digest_only' so the dispatch
gate never emails it.
"""
import argparse
import json
import logging
import re
import sys
import time
from datetime import datetime
from pathlib import Path

import requests
from bs4 import BeautifulSoup

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:  # allow `python tools/harvest_telegram.py`
    sys.path.insert(0, str(ROOT))

from tools import db  # noqa: E402
from tools.models import JobPosting  # noqa: E402
from tools.normalize import clean_text, content_hash, ingest  # noqa: E402

log = logging.getLogger("harvest_telegram")

USER_AGENT = ("Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
              "(KHTML, like Gecko) Chrome/124.0 Safari/537.36")
TIMEOUT_SECONDS = 30
PAGES_PER_CHANNEL = 2          # newest page plus one page of older posts (?before=)
PAUSE_SECONDS = 2              # politeness gap between requests
CHANNELS_FILE = ROOT / "config" / "telegram_channels.json"
# Injectable so tests never really wait.
_sleep = time.sleep

_LABEL = re.compile(r"^\W*(?:hiring\s+)?(?:company|employer|organi[sz]ation)\s*[:\-–]\s*(.+)$", re.I)
_IS_HIRING = re.compile(r"^(?P<n>[A-Z][^\n:|]{1,59}?)\s+(?:is|are)\s+(?:currently\s+|now\s+|actively\s+)?"
                        r"(?:hiring|recruiting|looking for|seeking)\b")
_AT_COMPANY = re.compile(r"\bat\s+([A-Z][^\n|:,()]{1,50})$")
_NOT_A_NAME = {"we", "this", "our", "a", "an", "they", "it", "you", "i", "who", "which",
               "that", "company", "client", "employer", "team", "organization", "organisation"}
# Words that are a place, a work mode or a placeholder, never an employer. A name containing
# one is rejected unless a corporate suffix vouches for it ("at Home", "Company: Remote - Lagos", "Company: Confidential").
_NOT_EMPLOYERS = {
    "home", "remote", "remotely", "anywhere", "onsite", "on-site", "hybrid", "office", "worldwide",
    "global", "lagos", "abuja", "nigeria", "ikeja", "lekki", "ibadan", "kano", "enugu", "aba",
    "port", "harcourt", "island", "mainland", "africa", "location", "tbd", "tba", "n/a",
    "confidential", "undisclosed", "anonymous", "not", "specified", "unspecified", "disclosed",
    "hidden", "various", "multiple", "ng", "full-time", "part-time",
}
# Explicit corporate evidence: with one of these a deny-listed word is allowed ("Remote Staffing Ltd").
_COMPANY_EVIDENCE = {
    "ltd", "limited", "inc", "llc", "plc", "nig", "corp", "corporation", "gmbh", "enterprises",
    "ventures", "technologies", "technology", "consulting", "services", "solutions",
}
_HASHTAG = re.compile(r"(?<!\S)#\w+")
_HIRING_PREFIX = re.compile(r"^(?:we(?:'|’)re|we are)?\s*(?:now\s+)?hiring\b[\s:!\-–.]*", re.I)


def _strip_decoration(line: str) -> str:
    """Drop **bold** markers, #hashtags and leading emoji/symbols."""
    line = _HASHTAG.sub("", line.replace("**", "").replace("__", ""))
    start = next((i for i, ch in enumerate(line) if ch.isalnum() or ch == "("), len(line))
    return clean_text(line[start:])


def _title(lines: list[str]) -> str:
    """First line that still has words after removing decoration and a 'Hiring:' prefix."""
    for line in lines:
        text = _HIRING_PREFIX.sub("", _strip_decoration(line)).strip(" :-–|")
        if text:
            return text
    return ""


def _valid_name(name: str) -> str | None:
    name = _strip_decoration(name).strip(" .,:;!?-–|")
    if name.lower().startswith("the ") or name.lower() == "the":
        name = name[4:].strip()
    words = name.split()
    if not name or len(words) > 7 or words[0].lower() in _NOT_A_NAME or not name[0].isupper():
        return None
    tokens = re.findall(r"[a-z/][a-z/\-]*", name.lower())
    if not tokens:
        return None
    # Precision first: any place / work-mode / placeholder word poisons the name unless
    # a corporate suffix vouches for it ("Remote Team" rejected, "Remote Staffing Ltd" kept).
    if any(w in _NOT_EMPLOYERS for w in tokens) and not any(w in _COMPANY_EVIDENCE for w in tokens):
        return None
    return name


def extract_company(lines: list[str]) -> str | None:
    """Company named in the post text, or None. Never derived from the channel."""
    for line in lines:
        m = _LABEL.match(line)
        if m and (name := _valid_name(m.group(1))):
            return name
    for line in lines:
        m = _IS_HIRING.match(_strip_decoration(line))
        if m and (name := _valid_name(m.group("n"))):
            return name
    first = _strip_decoration(lines[0]) if lines else ""
    m = _AT_COMPANY.search(first)
    return _valid_name(m.group(1)) if m else None


def _message_id(msg) -> str:
    return msg.get("data-post", "").rsplit("/", 1)[-1]


def parse_channel_html(html: str, channel: str) -> list[JobPosting]:
    """Turn one t.me/s page into JobPostings; posts with no text are skipped."""
    jobs = []
    for msg in BeautifulSoup(html, "html.parser").select("div.tgme_widget_message"):
        text_el = msg.select_one(".tgme_widget_message_text")
        msg_id = _message_id(msg)
        if text_el is None or not msg_id.isdigit():
            continue
        for br in text_el.find_all("br"):
            br.replace_with("\n")
        lines = [ln for ln in (clean_text(x) for x in text_el.get_text().split("\n")) if ln]
        body = clean_text(" ".join(lines))
        title = _title(lines)
        if not (body and title):
            continue
        stamp = msg.select_one("time[datetime]")
        try:
            posted = datetime.fromisoformat(stamp["datetime"]) if stamp else None
        except ValueError:
            posted = None
        jobs.append(JobPosting(
            source="telegram", source_url=f"https://t.me/{channel}/{msg_id}",
            company=extract_company(lines), title=title, location=None, body=body,
            salary_text=None, posted_at=posted, employer_domain=None, external_id=msg_id))
    return jobs


def fetch_channel(session, channel: str, before: int | None = None) -> str:
    """GET the public web preview for a channel; `before` pages back to older posts."""
    resp = session.get(f"https://t.me/s/{channel}", params={"before": before} if before else None,
                       timeout=TIMEOUT_SECONDS, headers={"User-Agent": USER_AGENT})
    resp.raise_for_status()
    return resp.text


def load_channels() -> list[str]:
    data = json.loads(CHANNELS_FILE.read_text(encoding="utf-8"))
    return [entry["channel"] for entry in data]


def _harvest_channel(session, channel: str) -> list[JobPosting]:
    jobs, before = [], None
    for page in range(PAGES_PER_CHANNEL):
        if page:
            _sleep(PAUSE_SECONDS)
        html = fetch_channel(session, channel, before)
        jobs += parse_channel_html(html, channel)
        ids = [int(i) for i in (_message_id(m) for m in BeautifulSoup(html, "html.parser")
                                .select("div.tgme_widget_message[data-post]")) if i.isdigit()]
        if not ids or min(ids) <= 1:
            break
        before = min(ids)
    return jobs


def _mark_digest_only(conn, jobs: list[JobPosting]) -> None:
    """Repair pass: every Telegram row with no company is digest-only (see module docstring).

    Runs on every harvest over all such rows, not just the new ones, so a run that crashed
    between ingest and this step is healed by the next. The IS NULL guard keeps any value
    set later by the pipeline.
    """
    conn.execute("UPDATE jobs SET reachability = 'digest_only' "
                 "WHERE source = 'telegram' AND company IS NULL AND reachability IS NULL")
    conn.commit()
    for job in jobs:  # canary: a job we just parsed must now be marked
        if job.company is not None:
            continue
        row = conn.execute("SELECT reachability FROM jobs WHERE content_hash = ?",
                           (content_hash(job),)).fetchone()
        if row is None or row["reachability"] is None:
            log.warning("%s: company-less job is not marked digest_only (hash lookup missed "
                        "or row owned by another source)", job.source_url)


def harvest(conn, channels: list[str] | None = None) -> list[JobPosting]:
    """Fetch the chosen channels (default: the config list); ingest into `conn` unless None.

    A failure on one channel is logged and yields no jobs for it; the others still run.
    """
    session = requests.Session()
    jobs: list[JobPosting] = []
    for i, channel in enumerate(channels or load_channels()):
        if i:
            _sleep(PAUSE_SECONDS)
        try:
            found = _harvest_channel(session, channel)
        except (requests.RequestException, ValueError, KeyError, TypeError, AttributeError) as exc:
            log.error("%s: channel failed, skipping (%s: %s)", channel, type(exc).__name__, exc)
            continue
        print(f"{channel}: {len(found)} job(s)")
        jobs += found
    if conn is not None:
        if jobs:
            print(ingest(conn, jobs))
        _mark_digest_only(conn, jobs)
    return jobs


def main() -> int:
    ap = argparse.ArgumentParser(description="Harvest public Telegram job channels.")
    ap.add_argument("--channel", nargs="+", help="channels to harvest (default: config list)")
    ap.add_argument("--dry-run", action="store_true", help="fetch and parse only; do not write the database")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    conn = None
    if not args.dry_run:
        conn = db.connect(ROOT / "data" / "jobs.db")
        db.init_schema(conn)
    harvest(conn, args.channel)
    return 0


if __name__ == "__main__":
    sys.exit(main())
