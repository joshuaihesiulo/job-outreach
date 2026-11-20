"""Deterministic gates: decide, with no AI call, which pending jobs may enter the email path.

Usage:  python tools/gate_jobs.py [--db PATH] [--client PATH]

.env variables: USD_NGN_RATE (default 1600), used to convert dollar salaries to naira.
Files: data/jobs.db (reads jobs, contacts, company_cooldowns; writes jobs.status/reachability),
        clients/joshua.json (the client), config/employers.json (employer registry).
State: jobs with status 'pending' are gated and settled; a digest_only job capped only for lacking a
        verified address is re-gated once one arrives (so it can be promoted). The decision's reason
        is stored in jobs.gate_reason.
Output: prints {"email_eligible": n, "digest_only": n, "gated_out": n}. Exit 0 always: a job that
        raises is logged and stays pending for the next run.

Gate order (first match wins), each returning a human-readable reason:
  1. blocklist             -> gated_out   (company, employer domain or verified contact domain matches)
  2. company cooldown      -> gated_out   (this client emailed the same cooldown key < 90 days ago;
                                           other clients' rows are never read)
  3. posting age           -> gated_out   (posted_at known and older than 45 days)
  4. work authorization    -> gated_out   (body names a restriction the client cannot meet,
                                           e.g. "US work authorization")
  5. salary floor          -> gated_out   when it parses and tops out below the floor; an unstated
                                           or unparseable salary NEVER gates a job out, it only
                                           caps it at digest_only
  6. emailability          -> email_eligible only when ALL hold, otherwise digest_only:
        - a contacts row with confidence 'verified' exists (positive evidence; the reachability
          column is never trusted on its own);
        - the job is not already marked reachability='digest_only' (sticky, never promoted);
        - the salary is known and passes;
        - reachability() says email_eligible.

reachability(): starts from SOURCE_DEFAULTS (an unlisted source is digest_only). A digest_only
source is upgraded when the posting carries a WORLDWIDE_MARKERS phrase and no
CONFLICTING_RESTRICTIONS phrase. A registry employer with hires_from_nigeria == True is
email_eligible only if the job's own location and body do not conflict with the client: a
location is acceptable only when every word is placeless ("remote", "worldwide") or a
Nigerian/African place; any foreign word (Lisbon, London, "Lagos or London") and an UNSTATED
location are conflicts. For email-eligible sources (Nigerian boards) the polarity is inverted:
only a location naming a FOREIGN_MARKERS place conflicts; unlisted towns and blanks are fine.

Cooldown keys come from extract_contact.cooldown_key and are opaque strings (a registrable
domain, a free-mail address or a company name): compared as-is, never parsed.
"""
import argparse
import json
import logging
import os
import re
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:  # allow `python tools/gate_jobs.py`
    sys.path.insert(0, str(ROOT))

from tools import db, salary  # noqa: E402
from tools.extract_contact import cooldown_key  # noqa: E402
from tools.models import ClientConfig  # noqa: E402

log = logging.getLogger("gate_jobs")

REGISTRY = ROOT / "config" / "employers.json"
COOLDOWN_DAYS = 90
MAX_POSTING_AGE_DAYS = 45

EMAIL, DIGEST, OUT = "email_eligible", "digest_only", "gated_out"
NO_CONTACT_NOTE = "no verified application address"
STICKY_NOTE = "already marked digest_only upstream (kept)"

# Every real source. email_eligible = a human posts an application address; digest_only = a feed
# or ATS board that is not Nigeria-aware. An unlisted source is digest_only: defaulting an
# unknown source to email would mail unreachable jobs.
SOURCE_DEFAULTS = {
    "jobberman": EMAIL, "myjobmag": EMAIL, "telegram": EMAIL,
    "remoteok": DIGEST, "remotive": DIGEST, "arbeitnow": DIGEST, "himalayas": DIGEST,
    "greenhouse": DIGEST, "lever": DIGEST, "ashby": DIGEST, "workable": DIGEST,
}

# Plain phrases (case-insensitive) saying the employer will hire from anywhere.
WORLDWIDE_MARKERS = (
    "anywhere in the world", "from anywhere", "worldwide", "world-wide", "global remote",
    "remote - global", "open to candidates globally", "hire globally", "any country",
)

# Regex fragments for restrictions the client (Nigeria-based, no foreign work authorisation)
# cannot meet. Foreign regions only; a client authorised for one of them would need this list
# extended. Region abbreviations (US, UK, EU) are matched CASE-SENSITIVELY so the pronoun "us"
# ("Join us based in Lagos") never counts; everything else is case-insensitive via (?i:...).
# A bare "<region> only" / "<region>-based" is NOT a restriction ("We are a US-based startup
# hiring worldwide"): the phrase must say the candidate has to be there or authorised there.
_ABBR = r"(?:US|USA|U\.S\.A?|UK|U\.K\.|EU)"
_REGION = (r"(?:(?i:the\s+)?(?:" + _ABBR + r"|(?i:united\s+states|united\s+kingdom|europe|european\s+union"
           r"|canada|north\s+america|australia)))")
CONFLICTING_RESTRICTIONS = (
    _ABBR + r"(?i:\s+work\s+(?:authori[sz]ation|permit|visa))",
    r"(?i:work\s+(?:authori[sz]ation|permit|visa)\s+(?:in|for)\s+)" + _REGION,
    r"(?i:(?:authori[sz]ed|eligible|legally\s+entitled|right)\s+to\s+work\s+in\s+)" + _REGION,
    r"(?i:(?:must|need\s+to|should)\s+be\s+(?:currently\s+)?)" + _REGION + r"(?i:[-\s]based)",
    r"(?i:(?:must|should|need\s+to)\s+(?:be\s+(?:located|based|resident|physically\s+located)|reside|live)\s+in\s+)" + _REGION,
    _REGION + r"(?i:\s+(?:citizens?|residents?)\b)",
    r"(?i:(?:citizens?|residents?)\s+of\s+)" + _REGION,
    r"(?i:green\s+card)",
    r"(?i:security\s+clearance)",
)
_RESTRICTION_RE = tuple(re.compile(r"(?<!\w)(?:" + p + r")(?!\w)") for p in CONFLICTING_RESTRICTIONS)

# Words that say "remote" and nothing about a place; what is left of a location after removing
# them (and client locations) is a named foreign place.
NIGERIAN_PLACES = {"nigeria", "ng", "lagos", "abuja", "fct", "federal", "capital", "territory", "ibadan",
                   "port", "harcourt", "kano", "kaduna", "enugu", "abia", "aba", "anambra", "owerri", "imo",
                   "rivers", "delta", "ogun", "oyo", "uyo", "benin", "ilorin", "akure", "state", "city",
                   "island", "lekki", "ikeja", "africa", "emea", "mea", "west", "sub", "saharan"}
# Countries and major cities outside Africa. On a Nigerian board (email-eligible by default) a
# location conflicts only if it names one of these: an unlisted town there is overwhelmingly
# Nigerian, so the list's gaps err toward keeping the job in the email path.
FOREIGN_MARKERS = (
    "us", "usa", "united states", "america", "new york", "san francisco", "california", "texas", "seattle",
    "boston", "chicago", "austin", "los angeles", "washington", "toronto", "vancouver", "canada",
    "uk", "united kingdom", "england", "scotland", "wales", "ireland", "london", "manchester", "dublin",
    "germany", "berlin", "munich", "france", "paris", "spain", "madrid", "barcelona", "portugal",
    "lisbon", "porto", "poland", "warsaw", "krakow", "netherlands", "amsterdam", "belgium", "brussels",
    "italy", "rome", "milan", "sweden", "stockholm", "norway", "denmark", "copenhagen", "finland",
    "helsinki", "switzerland", "zurich", "austria", "vienna", "czech", "prague", "romania", "bucharest",
    "ukraine", "kyiv", "greece", "athens", "turkey", "istanbul", "europe", "european", "eu",
    "india", "bangalore", "bengaluru", "mumbai", "delhi", "hyderabad", "pakistan", "china", "shanghai",
    "beijing", "japan", "tokyo", "singapore", "malaysia", "indonesia", "philippines", "vietnam",
    "thailand", "australia", "sydney", "melbourne", "new zealand", "uae", "dubai", "abu dhabi",
    "saudi", "riyadh", "qatar", "israel", "brazil", "mexico", "argentina", "colombia", "latam",
    "apac", "north america", "south america", "asia", "hong kong",
)
_PLACELESS = {"remote", "remotely", "anywhere", "worldwide", "global", "globally", "hybrid", "onsite",
              "on", "site", "flexible", "work", "from", "home", "wfh", "the", "world", "or", "and",
              "in", "fully", "distributed", "virtual", "wide", "any", "country"}


def _get(job, key: str):
    """Field of a JobPosting or a jobs-row dict."""
    return job.get(key) if isinstance(job, dict) else getattr(job, key, None)


def _text(job) -> str:
    return re.sub(r"\s+", " ", f"{_get(job, 'title') or ''} {_get(job, 'body') or ''}")


def _dt(value) -> datetime | None:
    """datetime or ISO string -> aware UTC datetime; None when absent or unparseable."""
    if isinstance(value, str):
        try:
            value = datetime.fromisoformat(value)
        except ValueError:
            return None
    if not isinstance(value, datetime):
        return None
    return value if value.tzinfo else value.replace(tzinfo=timezone.utc)


def _restriction(text: str) -> str | None:
    """The first conflicting restriction phrase found in text, else None."""
    for rx in _RESTRICTION_RE:
        m = rx.search(text)
        if m:
            return m.group(0)
    return None


def _worldwide(text: str) -> str | None:
    low = text.lower()
    return next((m for m in WORLDWIDE_MARKERS if m in low), None)


def _words(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", text.lower())


def _names_foreign(location: str) -> list[str]:
    padded = " " + " ".join(_words(location)) + " "
    return [m for m in FOREIGN_MARKERS if f" {m} " in padded]


def _location_conflict(location: str | None, client: ClientConfig, strict: bool = True) -> str | None:
    """Why the job's own location is unusable for the client, or None when it fits.

    strict (digest-only sources: feeds and ATS boards, which also list Lisbon roles): an unstated
    location conflicts, and so does any word that is not placeless, a client location or a
    Nigerian/African place. Not strict (Nigerian boards): only a known foreign place conflicts,
    so an unlisted Nigerian town or a missing location is fine."""
    if not location or not location.strip():
        return "job location is not stated" if strict else None
    foreign = _names_foreign(location)
    if not foreign and strict:
        ok = _PLACELESS | NIGERIAN_PLACES | {w for loc in client.locations for w in _words(loc)}
        foreign = [w for w in _words(location) if w not in ok]
    if not foreign:
        return None
    return f"job location '{location.strip()}' names a place outside the client's locations ({', '.join(foreign)})"


def _reachability(job, employer: dict | None, client: ClientConfig | None = None) -> tuple[str, str]:
    source = (_get(job, "source") or "").lower()
    text = _text(job)
    base = SOURCE_DEFAULTS.get(source)
    if base == EMAIL:
        conflict = _location_conflict(_get(job, "location"), client or _DEFAULT_CLIENT, strict=False)
        if conflict:
            return DIGEST, f"source '{source}' publishes application addresses but {conflict}"
        return EMAIL, f"source '{source}' publishes application addresses"

    restriction = _restriction(text)
    if employer is not None and employer.get("hires_from_nigeria") is True:
        conflict = f"posting says '{restriction}'" if restriction else None
        if conflict is None:
            conflict = _location_conflict(_get(job, "location"), client or _DEFAULT_CLIENT)
        if conflict is None:
            return EMAIL, f"employer {employer.get('company') or 'in the registry'} is recorded as hiring from Nigeria and the job location fits"
        return DIGEST, f"employer hires from Nigeria but this role conflicts: {conflict}"

    marker = _worldwide(text)
    if marker and not restriction:
        return EMAIL, f"posting says '{marker}' and names no conflicting restriction"
    if marker and restriction:
        return DIGEST, f"posting says '{marker}' but also '{restriction}'"
    if base is None:
        return DIGEST, f"unrecognised source '{source}' defaults to digest_only"
    return DIGEST, f"source '{source}' is not Nigeria-aware and the posting does not say worldwide"


# reachability() has no client argument: judge a stated location against Nigeria, the only
# market the registry flag speaks to.
_DEFAULT_CLIENT = ClientConfig(
    name="", email="", titles=[], skills=[], salary_floor_ngn_monthly=0,
    locations=["Nigeria", "Lagos", "Abuja", "Aba", "Abia", "Remote"], work_auth=["Nigeria"],
    work_modes=[], blocklist=[], daily_cap=0, review_window_hours=0, tone="",
    requires_operator_approval=False)


def reachability(job, employer: dict | None) -> str:
    """'email_eligible' or 'digest_only' from the source prior, posting text and employer evidence."""
    return _reachability(job, employer)[0]


def _domain_hit(domain: str, entry: str) -> bool:
    """Blocklist entry names this domain: whole domain, a parent of it, or one of its labels."""
    return (domain == entry or domain.endswith("." + entry)
            or entry.replace(" ", "") in domain.split("."))


def _blocked(conn, job, client: ClientConfig) -> str | None:
    """The blocklist entry matching the company, the employer domain or a verified contact."""
    company = (_get(job, "company") or "").lower()
    domains = [(_get(job, "employer_domain") or "").lower()]
    addresses = []
    for r in conn.execute("SELECT address FROM contacts WHERE job_id = ? AND confidence = 'verified'", (job["id"],)):
        addr = r["address"].strip().lower()
        addresses.append(addr)
        domains.append(addr.rsplit("@", 1)[-1])
    for entry in client.blocklist:
        e = entry.strip().lower()
        if not e:
            continue
        if (re.search(r"(?<!\w)" + re.escape(e) + r"(?!\w)", company) or e in addresses
                or any(d and _domain_hit(d, e) for d in domains)):
            return entry
    return None


def _salary_verdict(job, rate: float, floor: int) -> tuple[str, str]:
    for text in (_get(job, "salary_text"), _get(job, "body")):
        parsed = salary.parse(text, rate)
        if parsed:
            verdict = salary.meets_floor(parsed, floor)
            return verdict, f"salary up to N{max(parsed):,}/month vs floor N{floor:,}"
    return "unknown", "salary not stated or not parseable"


def _upstream_mark(job: dict) -> bool:
    """True when reachability='digest_only' was not written by this gate (or was a kept upstream mark).

    This gate's own digest outcomes carry a gate_reason and are re-evaluable; a harvester's mark has
    none, and a mark this gate honoured is recorded with STICKY_NOTE so it stays sticky on re-gating."""
    reason = job.get("gate_reason")
    return not reason or STICKY_NOTE in reason


def gate(conn, job: dict, client: ClientConfig, employer: dict | None, now: datetime) -> tuple[str, str]:
    """(status, reason) for one jobs row. Reads the database; never writes it."""
    now = _dt(now)

    hit = _blocked(conn, job, client)
    if hit:
        return OUT, f"company, employer domain or verified contact matches blocklist entry '{hit}'"

    key = cooldown_key(conn, job["id"])
    if key:
        row = conn.execute("SELECT last_sent_at FROM company_cooldowns WHERE client = ? AND company = ?",
                           (client.name, key)).fetchone()
        last = _dt(row["last_sent_at"]) if row else None
        if last and now - last < timedelta(days=COOLDOWN_DAYS):
            return OUT, f"company cooldown: {client.name} emailed '{key}' {(now - last).days} days ago (< {COOLDOWN_DAYS})"

    posted = _dt(job.get("posted_at"))
    if posted and now - posted > timedelta(days=MAX_POSTING_AGE_DAYS):
        return OUT, f"posting is {(now - posted).days} days old (limit {MAX_POSTING_AGE_DAYS})"

    restriction = _restriction(_text(job))
    if restriction:
        return OUT, f"work authorization conflict: posting says '{restriction}'; client is authorised for {', '.join(client.work_auth)}"

    rate = float(os.environ.get("USD_NGN_RATE", 1600))
    verdict, salary_note = _salary_verdict(job, rate, client.salary_floor_ngn_monthly)
    if verdict == "fail":
        return OUT, f"salary below floor: {salary_note}"

    reach, reach_note = _reachability(job, employer, client)
    caps = []
    if not conn.execute("SELECT 1 FROM contacts WHERE job_id = ? AND confidence = 'verified' LIMIT 1",
                        (job["id"],)).fetchone():
        caps.append(NO_CONTACT_NOTE)
    if job.get("reachability") == DIGEST and _upstream_mark(job):
        caps.append(STICKY_NOTE)
    if verdict == "unknown":
        caps.append(f"{salary_note}; unknown salary caps at digest_only, never gates out")
    if reach != EMAIL:
        caps.append(reach_note)
    if caps:
        return DIGEST, "; ".join(caps)
    return EMAIL, f"{reach_note}; verified application address; {salary_note}"


def _load_registry() -> list[dict]:
    try:
        return json.loads(REGISTRY.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        log.error("employer registry unreadable (%s: %s); gating without employer evidence", type(exc).__name__, exc)
        return []


def _employer_for(job: dict, registry: list[dict]) -> dict | None:
    domain = (job.get("employer_domain") or "").lower()
    company = (job.get("company") or "").lower()
    for e in registry:
        if domain and (e.get("domain") or "").lower() == domain:
            return e
    for e in registry:
        if company and (e.get("company") or "").lower() == company:
            return e
    return None


def run(conn, client: ClientConfig, now: datetime | None = None, employers: list[dict] | None = None) -> dict:
    """Gate every pending job; set jobs.status (and jobs.reachability unless gated out)."""
    now = now or datetime.now(timezone.utc)
    registry = _load_registry() if employers is None else employers
    counts = {EMAIL: 0, DIGEST: 0, OUT: 0}
    # Pending jobs, plus digest_only jobs this gate capped for lacking a verified address that
    # have since gained one (extract_contact retries DNS timeouts): they may now be promoted.
    rows = conn.execute(
        "SELECT * FROM jobs WHERE status = 'pending' OR (status = 'digest_only' AND gate_reason LIKE ? "
        "AND id IN (SELECT job_id FROM contacts WHERE confidence = 'verified')) ORDER BY id",
        (f"%{NO_CONTACT_NOTE}%",)).fetchall()
    for row in rows:
        job = dict(row)
        try:
            status, reason = gate(conn, job, client, _employer_for(job, registry), now)
            if status == OUT:
                conn.execute("UPDATE jobs SET status = ?, gate_reason = ? WHERE id = ?", (status, reason, job["id"]))
            else:
                conn.execute("UPDATE jobs SET status = ?, reachability = ?, gate_reason = ? WHERE id = ?",
                             (status, status, reason, job["id"]))
            conn.commit()
            counts[status] += 1
            log.info("job %s -> %s: %s", job["id"], status, reason)
        except Exception as exc:  # one bad job must not stop the others
            conn.rollback()
            log.error("job %s: gating failed (%s: %s)", job["id"], type(exc).__name__, exc)
    return counts


def main() -> int:
    ap = argparse.ArgumentParser(description="Apply the deterministic gates to pending jobs.")
    ap.add_argument("--db", type=Path, default=ROOT / "data" / "jobs.db")
    ap.add_argument("--client", type=Path, default=ROOT / "clients" / "joshua.json")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    conn = db.connect(args.db)
    try:
        print(json.dumps(run(conn, ClientConfig.load(args.client))))
    finally:
        conn.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
