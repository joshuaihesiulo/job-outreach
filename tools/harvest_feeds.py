"""Harvest remote-job postings from four free public feeds.

Usage:  python tools/harvest_feeds.py [--source remoteok remotive arbeitnow himalayas] [--dry-run]

.env variables: none (these feeds need no API key).
Files: data/jobs.db (SQLite; not touched under --dry-run).
State: .tmp/feeds_state.json  {source: unix time of last request}, so the per-source
        throttle (Remotive: 1 request / 30 s) holds across separate runs.
Output: prints one line per source (jobs parsed) and, unless --dry-run, the
        new/duplicate counts from normalize.ingest. Exit 0 always: a feed that is
        down is logged and skipped, never fatal to the other feeds.

Terms of use these feeds impose:
  - RemoteOK:  send a User-Agent; link back to the job URL and credit Remote OK.
               Array element 0 is a legal notice, not a job.
  - Remotive:  max 1 request per 30 s; credit Remotive and link back; never
               republish its jobs to another job site.
  - Himalayas: cursor-paginated; show a visible himalayas.app link wherever its
               jobs are displayed.
  - Arbeitnow: the feed mixes on-site roles in, so filter on its `remote` flag.

Jobs from these feeds say "Remote" but are often US/EU-only, so downstream they
are treated as digest-only (apply-links) rather than emailed.
"""
import argparse
import json
import logging
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable

import requests
from bs4 import BeautifulSoup

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:  # allow `python tools/harvest_feeds.py`
    sys.path.insert(0, str(ROOT))

from tools import db  # noqa: E402
from tools.models import JobPosting  # noqa: E402
from tools.normalize import clean_text, ingest  # noqa: E402

log = logging.getLogger("harvest_feeds")

USER_AGENT = ("Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
              "(KHTML, like Gecko) Chrome/124.0 Safari/537.36")
TIMEOUT_SECONDS = 40
HIMALAYAS_PAGE_SIZE = 20
HIMALAYAS_MAX_PAGES = 3

URLS = {
    "remoteok": "https://remoteok.com/api",
    "remotive": "https://remotive.com/api/remote-jobs",
    "arbeitnow": "https://arbeitnow.com/api/job-board-api",
    "himalayas": "https://himalayas.app/jobs/api",
}
# Minimum gap between two requests to the same source.
MIN_INTERVAL_SECONDS = {"remoteok": 5, "remotive": 30, "arbeitnow": 5, "himalayas": 5}
STATE = ROOT / ".tmp" / "feeds_state.json"
# Injectable so tests can check throttling without real waiting.
_now = time.time
_sleep = time.sleep

_PERIODS = {
    "year": "year", "annual": "year", "annually": "year", "yearly": "year", "per_year": "year",
    "month": "month", "monthly": "month", "week": "week", "weekly": "week",
    "day": "day", "daily": "day", "hour": "hour", "hourly": "hour",
}


def _body(html: str | None) -> str:
    """Strip markup from a feed description, then normalise the text."""
    if not html:
        return ""
    return clean_text(BeautifulSoup(html, "html.parser").get_text(" "))


def _utc(ts: float | None) -> datetime | None:
    return datetime.fromtimestamp(ts, tz=timezone.utc) if ts else None


def _salary(low, high, currency=None, period=None) -> str | None:
    if not low and not high:
        return None
    text = " - ".join(f"{int(v):,}" for v in (low, high) if v)
    # Canonical period word (year/month/week/day/hour); unknown values are omitted.
    canon = _PERIODS.get(str(period or "").strip().lower())
    return " ".join(p for p in (currency, text, f"per {canon}" if canon else None) if p)


def _build(source: str, *, url, company, title, description, location=None,
           salary_text=None, posted_at=None, external_id=None) -> JobPosting | None:
    """Make a JobPosting, or None if the record has no usable title, url or body."""
    body = _body(description)
    title = clean_text(title or "")
    if not (title and url and body):
        return None
    return JobPosting(
        source=source, source_url=url, company=clean_text(company or "") or None,
        title=title, location=clean_text(location or "") or None, body=body,
        salary_text=salary_text, posted_at=posted_at,
        # None of these feeds expose the employer's own website.
        employer_domain=None, external_id=external_id,
    )


def _collect(source: str, records: list, make: Callable[[dict], JobPosting | None]) -> list[JobPosting]:
    jobs = [j for j in (make(r) for r in records) if j]
    skipped = len(records) - len(jobs)
    if skipped:
        log.info("%s: skipped %d record(s) with no usable title, url or body", source, skipped)
    return jobs


def parse_remoteok(payload: list) -> list[JobPosting]:
    # payload[0] is the legal notice, not a job.
    return _collect("remoteok", payload[1:], lambda d: _build(
        "remoteok", url=d.get("url") or d.get("apply_url"), company=d.get("company"),
        title=d.get("position"), description=d.get("description"), location=d.get("location"),
        salary_text=_salary(d.get("salary_min"), d.get("salary_max"), "USD", "year"),
        posted_at=_utc(d.get("epoch")), external_id=str(d["id"]) if d.get("id") else None))


def parse_remotive(payload: dict) -> list[JobPosting]:
    def make(d):
        posted = None
        if d.get("publication_date"):  # naive timestamp; Remotive publishes UTC
            posted = datetime.fromisoformat(d["publication_date"]).replace(tzinfo=timezone.utc)
        return _build(
            "remotive", url=d.get("url"), company=d.get("company_name"),
            title=d.get("title"), description=d.get("description"),
            location=d.get("candidate_required_location"),
            salary_text=clean_text(d.get("salary") or "") or None,
            posted_at=posted, external_id=str(d["id"]) if d.get("id") else None)
    return _collect("remotive", payload.get("jobs", []), make)


def parse_arbeitnow(payload: dict) -> list[JobPosting]:
    remote = [d for d in payload.get("data", []) if d.get("remote")]
    return _collect("arbeitnow", remote, lambda d: _build(
        "arbeitnow", url=d.get("url"), company=d.get("company_name"),
        title=d.get("title"), description=d.get("description"), location=d.get("location"),
        posted_at=_utc(d.get("created_at")), external_id=d.get("slug")))


def parse_himalayas(payload: dict) -> list[JobPosting]:
    return _collect("himalayas", payload.get("jobs", []), lambda d: _build(
        "himalayas", url=d.get("guid") or d.get("applicationLink"),
        company=d.get("companyName"), title=d.get("title"), description=d.get("description"),
        location=", ".join(d.get("locationRestrictions") or []),
        salary_text=_salary(d.get("minSalary"), d.get("maxSalary"),
                            d.get("currency"), d.get("salaryPeriod")),
        posted_at=_utc(d.get("pubDate")), external_id=d.get("guid")))


PARSERS: dict[str, Callable] = {
    "remoteok": parse_remoteok,
    "remotive": parse_remotive,
    "arbeitnow": parse_arbeitnow,
    "himalayas": parse_himalayas,
}


def _load_state() -> dict:
    """Last-request times by source; anything unreadable or wrongly shaped counts as no state."""
    try:
        state = json.loads(STATE.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    if not isinstance(state, dict) or not all(
            isinstance(v, (int, float)) and not isinstance(v, bool) for v in state.values()):
        return {}
    return state


def _save_state(state: dict) -> None:
    """Best effort: losing the timestamp only means the next run throttles as a first run."""
    try:
        STATE.parent.mkdir(exist_ok=True)
        STATE.write_text(json.dumps(state), encoding="utf-8")
    except OSError as exc:
        log.warning("could not save throttle state to %s (%s)", STATE, exc)


def _get(session: requests.Session, source: str, params: dict | None = None):
    """GET one feed URL, waiting out the per-source minimum interval first."""
    state = _load_state()
    interval = MIN_INTERVAL_SECONDS[source]
    # Clamp: a future timestamp (clock change, copied file) must not hang an unattended run.
    wait = min(state.get(source, 0) + interval - _now(), interval)
    if wait > 0:
        _sleep(wait)
    state[source] = _now()
    _save_state(state)
    resp = session.get(URLS[source], params=params, timeout=TIMEOUT_SECONDS)
    resp.raise_for_status()
    return resp.json()


def _fetch_parse(session: requests.Session, source: str) -> list[JobPosting]:
    parser = PARSERS[source]
    if source == "himalayas":
        jobs, cursor = [], None
        for _ in range(HIMALAYAS_MAX_PAGES):
            params = {"limit": HIMALAYAS_PAGE_SIZE}
            if cursor:
                params["cursor"] = cursor
            page = _get(session, source, params)
            jobs += parser(page)
            cursor = page.get("nextCursor")
            if not cursor or not page.get("jobs"):
                break
        return jobs
    params = {"limit": 100} if source == "remotive" else None
    return parser(_get(session, source, params))


def harvest(conn, sources: list[str] | None = None) -> list[JobPosting]:
    """Fetch and parse the chosen feeds (default: all); ingest into `conn` unless it is None.

    A failure in one feed is logged and yields no jobs for it; the others still run.
    """
    names = sources or list(PARSERS)
    unknown = [s for s in names if s not in PARSERS]
    if unknown:
        raise ValueError(f"unknown source(s): {', '.join(unknown)}")
    session = requests.Session()
    session.headers["User-Agent"] = USER_AGENT
    jobs: list[JobPosting] = []
    for source in names:
        try:
            found = _fetch_parse(session, source)
        except (requests.RequestException, ValueError, KeyError, TypeError, AttributeError) as exc:
            log.error("%s: feed failed, skipping (%s: %s)", source, type(exc).__name__, exc)
            continue
        print(f"{source}: {len(found)} job(s)")
        jobs += found
    if conn is not None and jobs:
        print(ingest(conn, jobs))
    return jobs


def main() -> int:
    ap = argparse.ArgumentParser(description="Harvest remote-job feeds.")
    ap.add_argument("--source", nargs="+", choices=list(PARSERS), help="feeds to harvest (default: all)")
    ap.add_argument("--dry-run", action="store_true", help="fetch and parse only; do not write the database")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    conn = None
    if not args.dry_run:
        conn = db.connect(ROOT / "data" / "jobs.db")
        db.init_schema(conn)
    harvest(conn, args.source)
    return 0


if __name__ == "__main__":
    sys.exit(main())
