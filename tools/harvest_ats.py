"""Harvest open roles straight from employers' ATS boards, driven by the employer registry.

Usage:  python tools/harvest_ats.py [--employer "Moniepoint" ...] [--dry-run]

.env variables: none (all four ATS endpoints are public and need no key).
Files: config/employers.json (the registry), data/jobs.db (SQLite; not touched under --dry-run).
State: none. Requests to the ATS hosts are spaced REQUEST_GAP_SECONDS apart.
Output: prints one line per employer (jobs parsed) and, unless --dry-run, the new/duplicate
        counts from normalize.ingest. Exit 0 always: an employer whose board is down or whose
        slug no longer resolves is logged and skipped, never fatal to the others.

One employer per call:
  greenhouse  boards-api.greenhouse.io/v1/boards/{slug}/jobs?content=true
  lever       api.lever.co/v0/postings/{slug}?mode=json
  ashby       api.ashbyhq.com/posting-api/job-board/{slug}
  workable    apply.workable.com/api/v1/widget/accounts/{slug}?details=true
              (the documented `{slug}.workable.com/api/v1/jobs` form returns 404 for every
              account tried, so the public widget endpoint is used instead.)

Registry entries (config/employers.json) with ats "none" have no machine-readable board and
are skipped here. `hires_from_nigeria` there is safety-critical: a later stage emails
employers where it is true, so it is true only with recorded evidence, otherwise null.
Each job's employer_domain is the registry entry's `domain`.
"""
import argparse
import html
import json
import logging
import re
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable

import requests
from bs4 import BeautifulSoup

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:  # allow `python tools/harvest_ats.py`
    sys.path.insert(0, str(ROOT))

from tools import db  # noqa: E402
from tools.models import JobPosting  # noqa: E402
from tools.normalize import clean_text, ingest  # noqa: E402

log = logging.getLogger("harvest_ats")

USER_AGENT = ("Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
              "(KHTML, like Gecko) Chrome/124.0 Safari/537.36")
TIMEOUT_SECONDS = 40
REQUEST_GAP_SECONDS = 1
REGISTRY = ROOT / "config" / "employers.json"
URLS = {
    "greenhouse": "https://boards-api.greenhouse.io/v1/boards/{slug}/jobs?content=true",
    "lever": "https://api.lever.co/v0/postings/{slug}?mode=json",
    "ashby": "https://api.ashbyhq.com/posting-api/job-board/{slug}",
    "workable": "https://apply.workable.com/api/v1/widget/accounts/{slug}?details=true",
}
_sleep = time.sleep  # injectable so tests never really wait

# Whole-string match only (after lowercasing and hyphenating): "bi-weekly" or "semi-monthly"
# must not be read as week or month. Lever sends e.g. "per-year-salary" / "per-hour-wage".
_PERIODS = {
    "year": "year", "annual": "year", "annually": "year", "yearly": "year",
    "per-year": "year", "per-year-salary": "year",
    "month": "month", "monthly": "month", "per-month": "month", "per-month-salary": "month",
    "week": "week", "weekly": "week", "per-week": "week", "per-week-salary": "week",
    "day": "day", "daily": "day", "per-day": "day", "per-day-salary": "day",
    "hour": "hour", "hourly": "hour", "per-hour": "hour", "per-hour-wage": "hour",
}


def _plain(markup: str | None) -> str:
    """HTML (possibly entity-escaped, as Greenhouse sends it) -> normalised plain text."""
    if not markup:
        return ""
    unescaped = html.unescape(markup) if "&lt;" in markup else markup
    return clean_text(BeautifulSoup(unescaped, "html.parser").get_text(" "))


def _salary(low, high, currency=None, period=None) -> str | None:
    if not low and not high:
        return None
    text = " - ".join(f"{int(v):,}" for v in (low, high) if v)
    # Canonical period word only; an unrecognised period is omitted, not passed through.
    canon = _PERIODS.get(re.sub(r"[^a-z]+", "-", str(period or "").lower()).strip("-"))
    return " ".join(p for p in (currency, text, f"per {canon}" if canon else None) if p)


def _iso(value: str | None) -> datetime | None:
    try:
        d = datetime.fromisoformat(value) if value else None
    except ValueError:
        return None
    return d.replace(tzinfo=timezone.utc) if d and d.tzinfo is None else d


def _ms(value) -> datetime | None:
    return datetime.fromtimestamp(value / 1000, tz=timezone.utc) if isinstance(value, (int, float)) else None


def _build(source: str, employer: dict, *, url, title, body, location=None, salary_text=None,
           posted_at=None, external_id=None) -> JobPosting | None:
    """Make a JobPosting, or None if the record has no usable title, url or body."""
    title = clean_text(title or "")
    if not (title and url and body):
        return None
    return JobPosting(
        source=source, source_url=url, company=clean_text(employer.get("company") or "") or None,
        title=title, location=clean_text(location or "") or None, body=body,
        salary_text=salary_text, posted_at=posted_at,
        employer_domain=employer.get("domain") or None,
        external_id=str(external_id) if external_id else None)


def _collect(source: str, employer: dict, records: list, make: Callable[[dict], JobPosting | None]):
    jobs = [j for j in (make(r) for r in records) if j]
    if len(records) - len(jobs):
        log.info("%s/%s: skipped %d record(s) with no usable title, url or body",
                 source, employer.get("company"), len(records) - len(jobs))
    return jobs


def parse_greenhouse(payload: dict, employer: dict) -> list[JobPosting]:
    return _collect("greenhouse", employer, payload.get("jobs", []), lambda d: _build(
        "greenhouse", employer, url=d.get("absolute_url"), title=d.get("title"),
        body=_plain(d.get("content")), location=(d.get("location") or {}).get("name"),
        posted_at=_iso(d.get("first_published") or d.get("updated_at")), external_id=d.get("id")))


def parse_lever(payload: list, employer: dict) -> list[JobPosting]:
    def make(d):
        parts = [d.get("descriptionPlain")]
        parts += [f"{x.get('text', '')} {_plain(x.get('content'))}" for x in d.get("lists") or []]
        parts.append(d.get("additionalPlain"))
        sal = d.get("salaryRange") or {}
        return _build(
            "lever", employer, url=d.get("hostedUrl"), title=d.get("text"),
            body=clean_text("\n".join(p for p in parts if p)),
            location=(d.get("categories") or {}).get("location"),
            salary_text=_salary(sal.get("min"), sal.get("max"), sal.get("currency"), sal.get("interval")),
            posted_at=_ms(d.get("createdAt")), external_id=d.get("id"))
    return _collect("lever", employer, payload, make)


def parse_ashby(payload: dict, employer: dict) -> list[JobPosting]:
    return _collect("ashby", employer, payload.get("jobs", []), lambda d: _build(
        "ashby", employer, url=d.get("jobUrl"), title=d.get("title"),
        body=clean_text(d.get("descriptionPlain") or "") or _plain(d.get("descriptionHtml")),
        location=d.get("location"), posted_at=_iso(d.get("publishedAt")), external_id=d.get("id")))


def parse_workable(payload: dict, employer: dict) -> list[JobPosting]:
    def make(d):
        place = ", ".join(p for p in (d.get("city"), d.get("state"), d.get("country")) if p)
        return _build(
            "workable", employer, url=d.get("url") or d.get("shortlink"), title=d.get("title"),
            body=_plain(d.get("description")), location=place,
            posted_at=_iso(d.get("published_on")), external_id=d.get("shortcode"))
    return _collect("workable", employer, payload.get("jobs", []), make)


PARSERS: dict[str, Callable] = {
    "greenhouse": parse_greenhouse, "lever": parse_lever,
    "ashby": parse_ashby, "workable": parse_workable,
}


def _get(session: requests.Session, ats: str, slug: str):
    _sleep(REQUEST_GAP_SECONDS)
    resp = session.get(URLS[ats].format(slug=slug), timeout=TIMEOUT_SECONDS)
    resp.raise_for_status()
    return resp.json()


def load_registry(path: Path = REGISTRY) -> list[dict]:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def harvest(conn, employers: list[dict] | None = None) -> list[JobPosting]:
    """Fetch every registry employer that has an ATS board; ingest into `conn` unless None.

    A dead slug or network error is logged and yields no jobs for that employer only.
    """
    employers = load_registry() if employers is None else employers
    session = requests.Session()
    session.headers["User-Agent"] = USER_AGENT
    jobs: list[JobPosting] = []
    for emp in employers:
        ats, slug = emp.get("ats"), emp.get("slug")
        if ats not in PARSERS or not slug:
            continue
        try:
            found = PARSERS[ats](_get(session, ats, slug), emp)
        except (requests.RequestException, ValueError, KeyError, TypeError, AttributeError) as exc:
            log.error("%s: %s board %r failed, skipping (%s: %s)",
                      emp.get("company"), ats, slug, type(exc).__name__, exc)
            continue
        print(f"{emp.get('company')} ({ats}): {len(found)} job(s)")
        jobs += found
    if conn is not None and jobs:
        print(ingest(conn, jobs))
    return jobs


def main() -> int:
    ap = argparse.ArgumentParser(description="Harvest ATS boards from the employer registry.")
    ap.add_argument("--employer", nargs="+", help="only these company names (default: all)")
    ap.add_argument("--dry-run", action="store_true", help="fetch and parse only; do not write the database")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    employers = load_registry()
    if args.employer:
        wanted = {n.lower() for n in args.employer}
        employers = [e for e in employers if e["company"].lower() in wanted]
    conn = None
    if not args.dry_run:
        conn = db.connect(ROOT / "data" / "jobs.db")
        db.init_schema(conn)
    harvest(conn, employers)
    return 0


if __name__ == "__main__":
    sys.exit(main())
