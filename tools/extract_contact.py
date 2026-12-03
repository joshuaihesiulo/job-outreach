"""Find and verify the application address in each job posting; derive the company from it.

Usage:  python tools/extract_contact.py [--db PATH]

.env variables: none.
Files: data/jobs.db (reads jobs; writes contacts and, for verified jobs, jobs.company /
        jobs.reachability).
State: a job with a contacts row is settled and not processed again; jobs with no address,
        and jobs whose DNS lookup got no answer (timeout), get no row and are retried next run.
Output: prints {"verified": n, "unverified": n, "none": n}. "unverified" counts every job
        whose address was found but not verified (rejected rows included). Exit 0 always: a
        DNS failure on one job is logged and leaves that job unverified.

Verified means ALL of: the address is syntactically valid, its domain has a live MX record,
and it appeared verbatim in the posting body OR its domain equals jobs.employer_domain. An
address is never synthesised from a domain: a generic mailbox (info@, hr@, careers@ ...) that is
not literally in the body is rejected even when the domain matches the employer.

Company authority: when an address is verified the company becomes company_from_domain(its
domain), overriding whatever the harvester guessed from text, and a harvest-time
reachability='digest_only' mark is cleared back to NULL (the dispatch gate decides afresh).
Free-mail domains (gmail.com ...) are still verified (a normal way for small employers to
receive CVs) but identify no employer: the company is NOT derived from them (jobs.company
keeps its harvested value, or stays NULL) and the contacts.reason says so.

Cooldown key: cooldown_key(conn, job_id) is the verified address's registrable domain (full address for
free-mail), else the lowercased company name, else None. Task 14 should key company_cooldowns on it.
"""
import argparse
import logging
import re
import sys
from pathlib import Path

import dns.exception
import dns.resolver

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:  # allow `python tools/extract_contact.py`
    sys.path.insert(0, str(ROOT))

from tools import db  # noqa: E402

log = logging.getLogger("extract_contact")

APPLY_KEYWORDS = ("send", "apply", "forward", "cv", "resume", "application")
INTENT_WINDOW = 120            # characters before an address in which a keyword counts
DNS_TIMEOUT_SECONDS = 3.0

_ADDRESS = re.compile(r"(?<![\w.+-])[A-Za-z0-9._%+-]+@(?:[A-Za-z0-9](?:[A-Za-z0-9-]*[A-Za-z0-9])?\.)+[A-Za-z]{2,}")
_VALID = re.compile(r"[a-z0-9][a-z0-9._%+-]*@(?:[a-z0-9](?:[a-z0-9-]*[a-z0-9])?\.)+[a-z]{2,}")
_KEYWORD = re.compile(r"\b(?:" + "|".join(APPLY_KEYWORDS) + r")", re.I)
# "logo@2x.png" is an asset name, not a mailbox.
_FILE_TLDS = {"png", "jpg", "jpeg", "gif", "svg", "webp", "bmp", "ico", "pdf", "css", "js"}
# Mailboxes anyone could guess for any domain: never accepted on a domain match alone.
GENERIC_LOCALS = {"info", "hr", "careers", "career", "jobs", "job", "recruitment", "recruit",
                  "recruiting", "contact", "hello", "admin", "enquiries", "enquiry", "inquiries",
                  "support", "sales", "office", "mail", "team", "apply", "applications",
                  "hiring", "humanresources", "vacancies", "vacancy"}
# Brand labels of free-mail providers. Matched on the registrable label, not the exact domain,
# so yahoo.co.in, yahoo.com.ng, hotmail.fr, outlook.co.uk, gmail.com.ng and mail.yahoo.com all count.
FREE_MAIL_BRANDS = {"gmail", "googlemail", "yahoo", "ymail", "rocketmail", "hotmail", "outlook",
                    "live", "msn", "icloud", "me", "aol", "proton", "protonmail", "mail", "gmx",
                    "zoho", "yandex"}
# A brand that is itself a suffix token (acme.us.com -> "us") is not a company name.
_SUFFIX_TOKENS = {"us", "com", "co", "net", "org", "info", "biz"}
# Second-level labels that, under a two-letter country TLD, are part of the public suffix
# (com.ng, co.uk, org.ng, ac.za ...). Small on purpose: no Public Suffix List dependency.
_SECOND_LEVEL = {"com", "co", "org", "net", "edu", "gov", "ac", "sch", "ltd", "plc", "or", "ne",
                 "go", "gob", "mil", "nic", "name", "mobi", "i", "nhs", "k12", "web", "me"}
# Commercial shared suffixes under a generic TLD (acme.us.com): the registrable domain is
# acme.us.com, so unrelated employers on us.com do not share one cooldown key.
_SHARED_SUFFIXES = {"us.com", "co.com", "com.com", "uk.com", "eu.com", "gb.com", "de.com",
                    "za.com", "br.com", "cn.com", "ru.com"}


# Local-part fragments of mailboxes that never take applications. ATS boilerplate (Greenhouse,
# Lever, Workday) prints accommodation/accessibility addresses on every posting, often next to
# the word "apply", so they used to win and receive CVs.
NON_APPLICATION_FRAGMENTS = ("accommodat", "accessib", "belonging", "security", "privacy",
                             "gdpr", "dataprotection", "legal", "abuse", "noreply", "no-reply",
                             "donotreply", "do-not-reply", "unsubscribe", "press", "media")


def is_non_application_mailbox(address: str) -> bool:
    local = address.split("@", 1)[0].lower()
    return any(f in local for f in NON_APPLICATION_FRAGMENTS)


def find_addresses(body: str) -> list[str]:
    """Application-candidate addresses in document order, lowercased, deduplicated."""
    seen: dict[str, None] = {}
    for m in _ADDRESS.finditer(body):
        addr = m.group(0).lower()
        if addr.rsplit(".", 1)[1] not in _FILE_TLDS and not is_non_application_mailbox(addr):
            seen.setdefault(addr)
    return list(seen)


def _domain(address: str) -> str:
    return address.rsplit("@", 1)[-1].lower()


def _intent_distance(body: str, start: int) -> int | None:
    """Characters between the nearest apply keyword (within the window) and `start`."""
    window = body[max(0, start - INTENT_WINDOW):start]
    last = None
    for m in _KEYWORD.finditer(window):
        last = m
    return None if last is None else len(window) - last.end()


def choose_address(body: str, employer_domain: str | None) -> str | None:
    """Best address: nearest after an apply keyword, then employer-domain match, then order."""
    employer = (employer_domain or "").lower()
    best: dict[str, tuple] = {}
    for order, addr in enumerate(find_addresses(body)):
        best[addr] = (None, order)
    for m in _ADDRESS.finditer(body):
        addr = m.group(0).lower()
        if addr not in best:
            continue
        dist = _intent_distance(body, m.start())
        if dist is not None and (best[addr][0] is None or dist < best[addr][0]):
            best[addr] = (dist, best[addr][1])

    def rank(addr):
        dist, order = best[addr]
        return (dist is None, dist or 0, _domain(addr) != employer, order)
    return min(best, key=rank) if best else None


def default_resolver(domain: str) -> bool:
    """True when `domain` has a usable MX record. Timeouts and server failures propagate."""
    try:
        answers = dns.resolver.resolve(domain, "MX", lifetime=DNS_TIMEOUT_SECONDS)
    except (dns.resolver.NXDOMAIN, dns.resolver.NoAnswer):
        return False
    # RFC 7505 "null MX" (exchange ".") means the domain accepts no mail.
    return any(getattr(a, "exchange", None) is None or str(a.exchange) != "." for a in answers)


class DnsUnavailable(Exception):
    """The resolver did not answer (timeout/server failure): not a verdict, so retry next run."""


def _assess(address: str, body: str, employer_domain: str | None, resolver) -> tuple[str, str]:
    address = address.lower()
    if not _VALID.fullmatch(address) or address.rsplit(".", 1)[1] in _FILE_TLDS:
        return "rejected", "invalid address syntax"
    if is_non_application_mailbox(address):
        return "rejected", "not an application mailbox (accommodation/privacy/etc.)"
    domain = _domain(address)
    verbatim = address in body.lower()
    domain_match = bool(employer_domain) and domain == employer_domain.lower()
    if not verbatim and address.split("@")[0] in GENERIC_LOCALS:
        return "rejected", "guessed generic mailbox: not present in the posting"
    try:
        has_mx = resolver(domain)
    except Exception as exc:  # a DNS timeout must never abort the run
        log.warning("%s: MX lookup failed (%s: %s)", domain, type(exc).__name__, exc)
        raise DnsUnavailable(f"MX lookup failed: {type(exc).__name__}") from exc
    if not has_mx:
        return "rejected", "domain has no MX record"
    if not (verbatim or domain_match):
        return "unverified", "address not in the posting and domain is not the employer's"
    why = "verbatim in posting" if verbatim else "domain matches employer"
    if is_free_mail(domain):
        why += "; company not domain-derived (free-mail domain)"
    return "verified", why


def verify(address: str, body: str, employer_domain: str | None, resolver=None) -> str:
    """'verified', 'unverified' or 'rejected' (see module docstring)."""
    try:
        return _assess(address, body, employer_domain, resolver or default_resolver)[0]
    except DnsUnavailable:
        return "unverified"


def registrable_domain(domain: str) -> str:
    """Brand label plus public suffix: mail.acme.com.ng -> acme.com.ng, shop.acme.co.uk -> acme.co.uk."""
    labels = domain.lower().strip(".").split(".")
    drop = 1
    if len(labels) >= 3 and ((len(labels[-1]) == 2 and labels[-2] in _SECOND_LEVEL)
                             or ".".join(labels[-2:]) in _SHARED_SUFFIXES):
        drop = 2
    return ".".join(labels[-(drop + 1):])


def _brand(domain: str) -> str:
    """Registrable label of a domain: the label just left of the public suffix."""
    return registrable_domain(domain).split(".")[0]


def is_free_mail(domain: str) -> bool:
    return _brand(domain) in FREE_MAIL_BRANDS


def company_from_domain(domain: str) -> str | None:
    """Company name from an email domain: drop the public suffix, title-case the brand label.

    acme.ng -> Acme; acme.com.ng / acme.co.uk -> Acme (a two-letter country TLD preceded by a
    known second-level label is one suffix); mail.acme.com.ng -> Acme (the label just left of
    the suffix wins); acme-tech.io -> Acme Tech; short vowel-less labels become acronyms
    (mtn.com.ng -> MTN). Returns None when no clean brand exists (punycode xn-- labels, no
    letters, a suffix token like "us"/"com", a free-mail brand like "yahoo"); callers then fall
    back to the harvested company.
    """
    brand = _brand(domain)
    if (not brand or brand.startswith("xn--") or not any(c.isalpha() for c in brand)
            or brand in _SUFFIX_TOKENS or brand in FREE_MAIL_BRANDS):
        return None
    words = []
    for w in re.split(r"[-_]+", brand):
        if not w:
            continue
        words.append(w.upper() if len(w) <= 5 and w.isalpha() and not set(w) & set("aeiouy")
                     else w[0].upper() + w[1:])
    return " ".join(words)


def _cached(resolver):
    """Per-run MX cache, failures included (one dead domain costs one timeout per run, not per job)."""
    cache: dict[str, bool | Exception] = {}

    def lookup(domain):
        if domain not in cache:
            try:
                cache[domain] = resolver(domain)
            except Exception as exc:
                cache[domain] = exc
        if isinstance(cache[domain], Exception):
            raise cache[domain]
        return cache[domain]
    return lookup


def _process(conn, job, resolver) -> str:
    """Handle one job; returns 'verified', 'unverified' or 'none'."""
    address = choose_address(job["body"], job["employer_domain"])
    if address is None:
        return "none"
    try:
        confidence, reason = _assess(address, job["body"], job["employer_domain"], resolver)
    except DnsUnavailable:
        return "unverified"  # no row: the job is retried next run
    conn.execute("INSERT INTO contacts (job_id, address, confidence, reason) VALUES (?, ?, ?, ?)",
                 (job["id"], address, confidence, reason))
    if confidence == "verified":
        domain = _domain(address)
        # Free-mail: keep the harvested company (or NULL); never "Gmail".
        company = (job["company"] if is_free_mail(domain)
                   else company_from_domain(domain) or job["company"])
        conn.execute("UPDATE jobs SET company = ?, "
                     "reachability = CASE WHEN reachability = 'digest_only' THEN NULL ELSE reachability END "
                     "WHERE id = ?", (company, job["id"]))
    conn.commit()
    return "verified" if confidence == "verified" else "unverified"


def cooldown_key(conn, job_id: int) -> str | None:
    """Identity for the per-client 90-day cooldown, normalised (lowercase, trimmed).

    Verified corporate address -> its registrable domain (every mailbox and subdomain at an employer shares one key);
    verified free-mail address -> the full address (the domain names no employer);
    otherwise the company name; None when there is neither.
    """
    row = conn.execute("SELECT address FROM contacts WHERE job_id = ? AND confidence = 'verified' "
                       "ORDER BY id LIMIT 1", (job_id,)).fetchone()
    if row:
        address = row["address"].strip().lower()
        domain = _domain(address)
        return address if is_free_mail(domain) else registrable_domain(domain)
    job = conn.execute("SELECT company FROM jobs WHERE id = ?", (job_id,)).fetchone()
    company = (job["company"] or "").strip().lower() if job else ""
    return company or None


def run(conn, resolver=None) -> dict:
    """Extract and verify one address per job that has none recorded yet."""
    lookup = _cached(resolver or default_resolver)
    stats = {"verified": 0, "unverified": 0, "none": 0}
    # Page by id: one query pulling every job body dies on a flaky connection (SSL EOF after minutes).
    last_id = 0
    while True:
        jobs = conn.execute(
            "SELECT id, body, employer_domain, company FROM jobs "
            "WHERE id > ? AND status NOT IN ('sent', 'send_failed', 'queued', 'drafted') "
            "AND id NOT IN (SELECT job_id FROM contacts) ORDER BY id LIMIT 100", (last_id,)).fetchall()
        if not jobs:
            break
        for job in jobs:
            last_id = job["id"]
            try:
                stats[_process(conn, job, lookup)] += 1
            except Exception as exc:  # one bad job must not stop the others
                conn.rollback()
                log.error("job %s: contact extraction failed (%s: %s)", job["id"], type(exc).__name__, exc)
    return stats


def main() -> int:
    ap = argparse.ArgumentParser(description="Extract and verify application addresses.")
    ap.add_argument("--db", type=Path, default=ROOT / "data" / "jobs.db")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    conn = db.connect(args.db)
    try:
        db.init_schema(conn)
        print(run(conn))
    finally:
        conn.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
