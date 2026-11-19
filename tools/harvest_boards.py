"""Scrape Nigerian job boards (Jobberman, MyJobMag): the system's main emailable source.

Usage:  python tools/harvest_boards.py [--query "software developer"] [--detail-limit 15] [--dry-run]

.env variables: none (both boards are public).
Files: data/jobs.db (SQLite; not touched under --dry-run).
State: .tmp/boards_state.json  {host: unix time of last request}, so the per-host
        throttle holds across separate runs.
Output: prints one line per board (jobs parsed) and, unless --dry-run, the new/duplicate
        counts from normalize.ingest. Exit 0 always: a board that is down is logged and
        skipped, never fatal to the other.

Why detail pages: search-result cards only carry a ~200-character snippet, but Nigerian
posts usually put the application email in the full text. So after parsing the list,
harvest() fetches up to --detail-limit detail pages per board and replaces the snippet with
the full text. If a detail fetch fails, the snippet is kept.

Selector rot: if a parser finds no job cards it returns [] and logs a WARNING naming the
selector that missed, so a redesign shows up in the run output instead of passing silently.

Company comes from each board's dedicated markup; if absent (or Jobberman's "Anonymous
employer" placeholder) it is None. employer_domain is always None: neither board exposes
the employer's own website in list or detail markup.
"""
import argparse
import json
import logging
import re
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable
from urllib.parse import quote_plus, urljoin, urlparse

import requests
from bs4 import BeautifulSoup

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:  # allow `python tools/harvest_boards.py`
    sys.path.insert(0, str(ROOT))

from tools import db  # noqa: E402
from tools.models import JobPosting  # noqa: E402
from tools.normalize import clean_text, ingest  # noqa: E402

log = logging.getLogger("harvest_boards")

USER_AGENT = ("Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
              "(KHTML, like Gecko) Chrome/124.0 Safari/537.36")
TIMEOUT_SECONDS = 40
DEFAULT_DETAIL_LIMIT = 15
MIN_INTERVAL_SECONDS = 2  # per host
STATE = ROOT / ".tmp" / "boards_state.json"
# Injectable so tests can check throttling without real waiting.
_now = time.time
_sleep = time.sleep

JOBBERMAN_BASE = "https://www.jobberman.com/"
MYJOBMAG_BASE = "https://www.myjobmag.com/"
SEARCH_URLS = {
    "jobberman": JOBBERMAN_BASE + "jobs?q={q}",
    "myjobmag": MYJOBMAG_BASE + "search/jobs?q={q}",
}

JOBBERMAN_CARD = '[data-cy="listing-cards-components"]'
MYJOBMAG_CARD = "li.job-list-li"
JOBBERMAN_PLACEHOLDER_COMPANY = "anonymous employer"


def _miss(source: str, selector: str) -> list[JobPosting]:
    log.warning("%s: selector %r matched no job cards; markup may have changed", source, selector)
    return []


def _text(el) -> str:
    return clean_text(el.get_text(" ")) if el else ""


def parse_jobberman(html: str) -> list[JobPosting]:
    cards = BeautifulSoup(html, "html.parser").select(JOBBERMAN_CARD)
    if not cards:
        return _miss("jobberman", JOBBERMAN_CARD)
    jobs = []
    for card in cards:
        link = card.select_one('[data-cy="listing-title-link"]')
        title, url = _text(link), link.get("href") if link else None
        tile = card.select_one('[data-cy="description-tile"]')
        body = _text(tile)
        if not (title and url and body):
            continue
        h3 = card.find("h3")
        company_el = h3.find_next("p") if h3 else None
        company = _text(company_el)
        if company.lower() == JOBBERMAN_PLACEHOLDER_COMPANY:
            company = ""
        # The second flex row holds [location, job type, salary]; salary is "Confidential"
        # when hidden, so only text containing a digit counts.
        rows = card.select("div.flex-wrap")
        spans = [_text(s) for s in rows[1].find_all("span", recursive=False)] if len(rows) > 1 else []
        salary = next((s for s in spans[2:] if re.search(r"\d", s)), None)
        m = re.fullmatch(r"job-(\d+)-title", card.get("aria-labelledby", ""))
        jobs.append(JobPosting(
            source="jobberman", source_url=urljoin(JOBBERMAN_BASE, url), company=company or None,
            title=title, location=(spans[0] if spans else "") or None, body=body,
            salary_text=salary, posted_at=None,  # the card only says "1 month ago"
            employer_domain=None, external_id=m.group(1) if m else None))
    return jobs


def _day_month(text: str, now: datetime) -> datetime | None:
    """'17 November' (no year given) -> that date, in the past: last year if it would be future."""
    try:
        d = datetime.strptime(f"{text.strip()} {now.year}", "%d %B %Y").replace(tzinfo=timezone.utc)
    except ValueError:
        return None
    return d.replace(year=d.year - 1) if d > now else d


def parse_myjobmag(html: str) -> list[JobPosting]:
    cards = BeautifulSoup(html, "html.parser").select(MYJOBMAG_CARD)
    if not cards:
        return _miss("myjobmag", MYJOBMAG_CARD)
    now = datetime.now(timezone.utc)
    jobs = []
    for card in cards:
        link = card.select_one("li.mag-b h2 a")
        if not link:  # the board interleaves empty ad slots with the same class
            continue
        url, body = link.get("href"), _text(card.select_one("li.job-desc"))
        company = clean_text(card.select_one("li.job-logo img").get("alt", "")) \
            if card.select_one("li.job-logo img") else ""
        title = _text(link)
        if company and title.endswith(f" at {company}"):
            title = title[: -len(f" at {company}")].strip()
        if not (title and url and body):
            continue
        jobs.append(JobPosting(
            source="myjobmag", source_url=urljoin(MYJOBMAG_BASE, url), company=company or None,
            title=title, location=None, body=body, salary_text=None,
            posted_at=_day_month(_text(card.select_one("#job-date")), now),
            employer_domain=None, external_id=urlparse(url).path.rstrip("/").rsplit("/", 1)[-1]))
    return jobs


JOBBERMAN_DETAIL = "article div.container"
JOBBERMAN_DETAIL_MARKER = "Job summary"
MYJOBMAG_DETAIL = "#printable"
MYJOBMAG_KEY_INFO = "ul.job-key-info li"


def _miss_detail(source: str, selector: str) -> None:
    log.warning("%s: detail selector %r matched nothing; keeping list snippet, markup may have changed",
                source, selector)


def parse_jobberman_detail(html: str) -> dict:
    """Full text of a Jobberman listing page: {"body": str | None}."""
    box = BeautifulSoup(html, "html.parser").select_one(JOBBERMAN_DETAIL)
    if not box:
        _miss_detail("jobberman", JOBBERMAN_DETAIL)
        return {"body": None}
    text = _text(box)
    # Everything before "Job summary" is the header and share-button boilerplate.
    _, sep, rest = text.partition(JOBBERMAN_DETAIL_MARKER)
    if not sep:
        log.warning("jobberman: detail marker %r not found; body may include page boilerplate",
                    JOBBERMAN_DETAIL_MARKER)
    return {"body": (rest if sep else text) or None}


def parse_myjobmag_detail(html: str) -> dict:
    """Full text of a MyJobMag job page: {"body": str | None, "location": str | None}."""
    soup = BeautifulSoup(html, "html.parser")
    location = None
    for item in soup.select(MYJOBMAG_KEY_INFO):
        if _text(item.select_one(".jkey-title")) == "Location":
            location = _text(item.select_one(".jkey-info")) or None
    node = soup.select_one(MYJOBMAG_DETAIL)
    if not node:
        _miss_detail("myjobmag", MYJOBMAG_DETAIL)
    return {"body": _text(node) or None, "location": location}


# Anything a fetch or a parser can raise on odd input; one board must never abort the run.
_CAUGHT = (requests.RequestException, ValueError, KeyError, TypeError, AttributeError, IndexError)
PARSERS: dict[str, Callable] = {"jobberman": parse_jobberman, "myjobmag": parse_myjobmag}
DETAIL_PARSERS: dict[str, Callable] = {"jobberman": parse_jobberman_detail,
                                       "myjobmag": parse_myjobmag_detail}


def _load_state() -> dict:
    try:
        state = json.loads(STATE.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    if not isinstance(state, dict) or not all(
            isinstance(v, (int, float)) and not isinstance(v, bool) for v in state.values()):
        return {}
    return state


def _save_state(state: dict) -> None:
    try:
        STATE.parent.mkdir(exist_ok=True)
        STATE.write_text(json.dumps(state), encoding="utf-8")
    except OSError as exc:
        log.warning("could not save throttle state to %s (%s)", STATE, exc)


def _get(session: requests.Session, url: str) -> str:
    """GET one page, waiting out the per-host minimum interval first."""
    host = urlparse(url).netloc
    state = _load_state()
    # Clamp: a future timestamp (clock change, copied file) must not hang an unattended run.
    wait = min(state.get(host, 0) + MIN_INTERVAL_SECONDS - _now(), MIN_INTERVAL_SECONDS)
    if wait > 0:
        _sleep(wait)
    state[host] = _now()
    _save_state(state)
    resp = session.get(url, timeout=TIMEOUT_SECONDS)
    resp.raise_for_status()
    return resp.text


def _enrich(session, source: str, jobs: list[JobPosting], limit: int) -> None:
    """Replace list snippets with full detail-page text, for the first `limit` jobs."""
    for job in jobs[:limit]:
        try:
            detail = DETAIL_PARSERS[source](_get(session, job.source_url))
        except _CAUGHT as exc:
            log.warning("%s: detail fetch failed for %s, keeping snippet (%s: %s)",
                        source, job.source_url, type(exc).__name__, exc)
            continue
        if detail.get("body"):
            job.body = detail["body"]
        if detail.get("location") and not job.location:
            job.location = detail["location"]


def harvest(conn, query: str, detail_limit: int = DEFAULT_DETAIL_LIMIT) -> list[JobPosting]:
    """Search both boards for `query`; ingest into `conn` unless it is None.

    A failure on one board is logged and yields no jobs for it; the other still runs.
    """
    session = requests.Session()
    session.headers["User-Agent"] = USER_AGENT
    jobs: list[JobPosting] = []
    for source, parser in PARSERS.items():
        try:
            found = parser(_get(session, SEARCH_URLS[source].format(q=quote_plus(query))))
            _enrich(session, source, found, detail_limit)
        except _CAUGHT as exc:
            log.error("%s: board failed, skipping (%s: %s)", source, type(exc).__name__, exc)
            continue
        print(f"{source}: {len(found)} job(s)")
        jobs += found
    if conn is not None and jobs:
        print(ingest(conn, jobs))
    return jobs


def main() -> int:
    ap = argparse.ArgumentParser(description="Scrape Jobberman and MyJobMag.")
    ap.add_argument("--query", default="software developer", help="search keywords")
    ap.add_argument("--detail-limit", type=int, default=DEFAULT_DETAIL_LIMIT,
                    help="detail pages to fetch per board for full text (0 = list snippets only)")
    ap.add_argument("--dry-run", action="store_true", help="fetch and parse only; do not write the database")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    conn = None
    if not args.dry_run:
        conn = db.connect(ROOT / "data" / "jobs.db")
        db.init_schema(conn)
    harvest(conn, args.query, args.detail_limit)
    return 0


if __name__ == "__main__":
    sys.exit(main())
