import pytest

from tools import db, extract_contact
from tools.extract_contact import (APPLY_KEYWORDS, choose_address, company_from_domain,
                                   find_addresses, run, verify)
from tools.models import JobPosting
from tools.normalize import content_hash


def _mx_ok(domain):
    return True


def _mx_missing(domain):
    return False


def test_extracts_address_from_apply_sentence():
    assert choose_address("Interested? Send your CV to jobs@acme.ng today.", None) == "jobs@acme.ng"


# Review Focus 2: multiple addresses in one body
def test_apply_intent_address_wins_over_other_addresses():
    body = ("About us: press@acme.ng for media. "
            "To apply, send your CV to careers@acme.ng. Office: info@acme.ng")
    assert choose_address(body, "acme.ng") == "careers@acme.ng"


def test_generic_address_is_verified_when_it_appears_verbatim():
    assert verify("careers@acme.ng", "Send CV to careers@acme.ng",
                  "acme.ng", resolver=_mx_ok) == "verified"


def test_guessed_address_never_verifies_even_with_matching_domain():
    assert verify("info@acme.ng", "No address in this posting at all.",
                  "acme.ng", resolver=_mx_ok) == "rejected"


def test_address_with_no_mx_record_is_rejected():
    assert verify("jobs@acme.ng", "Send CV to jobs@acme.ng",
                  "acme.ng", resolver=_mx_missing) == "rejected"


@pytest.mark.parametrize("address", [
    "candidate_accessibility@acme.com", "accommodations-ext@acme.com",
    "hiringaccommodation@acme.com", "reasonableaccommodations@acme.com",
    "belonging@acme.com", "security@acme.com", "privacy@acme.com", "no-reply@acme.com",
])
def test_non_application_mailbox_is_rejected_even_verbatim(address):
    body = f"Apply now. If you need an accommodation during the process, email {address}."
    assert verify(address, body, "acme.com", resolver=_mx_ok) == "rejected"


def test_choose_address_skips_non_application_mailboxes():
    body = ("To apply send your CV to careers@acme.com. "
            "For accommodations apply via accommodations-ext@acme.com.")
    assert choose_address(body, "acme.com") == "careers@acme.com"
    assert choose_address("Apply? Email accommodations-ext@acme.com", "acme.com") is None


def test_domain_match_verifies_when_not_verbatim_in_body():
    assert verify("talent@acme.ng", "Apply on our careers page.",
                  "acme.ng", resolver=_mx_ok) == "verified"


def test_no_address_found_returns_none():
    assert choose_address("Apply via our website.", None) is None


# --- extra coverage -------------------------------------------------------

def test_find_addresses_is_ordered_deduplicated_lowercased():
    body = "Mail HR@Acme.ng or jobs@acme.ng. Again: hr@acme.ng, logo@2x.png"
    assert find_addresses(body) == ["hr@acme.ng", "jobs@acme.ng"]


def test_apply_keywords_constant():
    assert APPLY_KEYWORDS == ("send", "apply", "forward", "cv", "resume", "application")


def test_tie_on_intent_broken_by_employer_domain_then_order():
    assert choose_address("Reach a@other.com or b@acme.ng or c@acme.ng", "acme.ng") == "b@acme.ng"
    # nearest keyword outranks the domain match
    assert choose_address("Send CV to a@other.com or b@acme.ng", "acme.ng") == "a@other.com"
    assert choose_address("anna@x.com and jobs@y.com", None) == "anna@x.com"


def test_keyword_beyond_120_chars_does_not_count():
    body = "send " + "x" * 200 + " late@acme.ng. Near: apply at near@other.com"
    assert choose_address(body, None) == "near@other.com"


def test_unlisted_domain_not_verbatim_is_unverified():
    assert verify("a@other.com", "body", "acme.ng", resolver=_mx_ok) == "unverified"


def test_resolver_error_is_unverified_not_crash():
    def boom(domain):
        raise TimeoutError("slow")
    assert verify("jobs@acme.ng", "jobs@acme.ng", None, resolver=boom) == "unverified"


def test_bad_syntax_rejected():
    assert verify("not-an-address", "x", None, resolver=_mx_ok) == "rejected"


@pytest.mark.parametrize("domain,name", [
    ("acme.ng", "Acme"),
    ("acme.com.ng", "Acme"),
    ("acme.co.uk", "Acme"),
    ("mail.acme.com.ng", "Acme"),
    ("acme-tech.io", "Acme Tech"),
    ("ACME.NG", "Acme"),
    ("mtn.com.ng", "MTN"),
    ("co.uk", None),
    ("acme.us.com", "Acme"),
    ("acme.com.com", "Acme"),
    ("acme.nhs.uk", "Acme"),
    ("us.com", None),
    ("com.com", None),
    ("yahoo.co.in", None),
    ("hotmail.fr", None),
    ("gmail.com.ng", None),
    ("mail.yahoo.com", None),
    ("xn--80ak6aa92e.com", None),
    ("123.ng", None),
])
def test_company_from_domain(domain, name):
    assert company_from_domain(domain) == name


# --- run(): DB behaviour ---------------------------------------------------

def _conn(tmp_path):
    conn = db.connect(tmp_path / "t.db")
    db.init_schema(conn)
    return conn


_counter = [0]


def _add(conn, body, company=None, domain=None, source="telegram", reach=None):
    _counter[0] += 1
    n = _counter[0]
    job = JobPosting(source=source, source_url=f"https://x/{n}", company=company,
                     title=f"T{n}", location=None, body=body, salary_text=None,
                     posted_at=None, employer_domain=domain, external_id=str(n))
    jid, _ = db.upsert_job(conn, job, content_hash(job))
    if reach:
        conn.execute("UPDATE jobs SET reachability=? WHERE id=?", (reach, jid))
        conn.commit()
    return jid


def test_verified_address_overrides_company_and_clears_digest_only(tmp_path):
    conn = _conn(tmp_path)
    jid = _add(conn, "Send your CV to jobs@acme.com.ng", company="Wrong Guess Ltd", reach="digest_only")
    stats = run(conn, resolver=_mx_ok)
    assert stats == {"verified": 1, "unverified": 0, "none": 0}
    job = db.get_job(conn, jid)
    assert job["company"] == "Acme"
    assert job["reachability"] is None
    row = conn.execute("SELECT * FROM contacts WHERE job_id=?", (jid,)).fetchone()
    assert (row["address"], row["confidence"]) == ("jobs@acme.com.ng", "verified")


def test_company_less_job_gets_company_from_domain(tmp_path):
    conn = _conn(tmp_path)
    jid = _add(conn, "Send CV to hr@kpmg.com", company=None, reach="digest_only")
    run(conn, resolver=_mx_ok)
    job = db.get_job(conn, jid)
    assert job["company"] == "KPMG" and job["reachability"] is None


def test_non_digest_reachability_is_left_alone(tmp_path):
    conn = _conn(tmp_path)
    jid = _add(conn, "Send CV to hr@acme.ng", reach="emailable")
    run(conn, resolver=_mx_ok)
    assert db.get_job(conn, jid)["reachability"] == "emailable"


def test_failed_verification_keeps_company_and_digest_only(tmp_path):
    conn = _conn(tmp_path)
    jid = _add(conn, "Send CV to hr@acme.ng", company="Guess", reach="digest_only")
    stats = run(conn, resolver=_mx_missing)
    assert stats == {"verified": 0, "unverified": 1, "none": 0}
    job = db.get_job(conn, jid)
    assert job["company"] == "Guess" and job["reachability"] == "digest_only"
    row = conn.execute("SELECT confidence, reason FROM contacts WHERE job_id=?", (jid,)).fetchone()
    assert row["confidence"] == "rejected" and row["reason"]


def test_no_address_writes_no_row_and_counts_none(tmp_path):
    conn = _conn(tmp_path)
    _add(conn, "Apply via our website.", reach="digest_only")
    assert run(conn, resolver=_mx_ok) == {"verified": 0, "unverified": 0, "none": 1}
    assert conn.execute("SELECT COUNT(*) FROM contacts").fetchone()[0] == 0


def test_free_mail_is_verified_but_never_names_a_company(tmp_path):
    conn = _conn(tmp_path)
    jid = _add(conn, "Send CV to recruiter@gmail.com", reach="digest_only")
    stats = run(conn, resolver=_mx_ok)
    assert stats == {"verified": 1, "unverified": 0, "none": 0}
    job = db.get_job(conn, jid)
    assert job["company"] is None and job["reachability"] is None
    row = conn.execute("SELECT confidence, reason FROM contacts WHERE job_id=?", (jid,)).fetchone()
    assert row["confidence"] == "verified" and "not domain-derived" in row["reason"]


def test_free_mail_keeps_harvested_company(tmp_path):
    conn = _conn(tmp_path)
    jid = _add(conn, "Send CV to hr.zenith@yahoo.com", company="Zenith Foods")
    run(conn, resolver=_mx_ok)
    assert db.get_job(conn, jid)["company"] == "Zenith Foods"
    assert conn.execute("SELECT confidence FROM contacts WHERE job_id=?", (jid,)).fetchone()[0] == "verified"


def test_cooldown_key_free_mail_uses_full_address(tmp_path):
    conn = _conn(tmp_path)
    j1 = _add(conn, "Send CV to one@gmail.com")
    j2 = _add(conn, "Send CV to two@gmail.com")
    run(conn, resolver=_mx_ok)
    assert extract_contact.cooldown_key(conn, j1) == "one@gmail.com"
    assert extract_contact.cooldown_key(conn, j2) == "two@gmail.com"


def test_cooldown_key_shared_by_mailboxes_at_one_employer(tmp_path):
    conn = _conn(tmp_path)
    j1 = _add(conn, "Send CV to jobs@acme.ng")
    j2 = _add(conn, "Send CV to hr@acme.ng")
    j3 = _add(conn, "Send CV to jobs@other.ng")
    run(conn, resolver=_mx_ok)
    key = extract_contact.cooldown_key
    assert key(conn, j1) == key(conn, j2) == "acme.ng"
    assert key(conn, j3) == "other.ng"


def test_cooldown_key_uses_registrable_domain_not_host(tmp_path):
    conn = _conn(tmp_path)
    a = _add(conn, "Send CV to jobs@mail.acme.com.ng")
    b = _add(conn, "Send CV to hr@acme.com.ng")
    c = _add(conn, "Send CV to x@shop.beta.co.uk")
    d = _add(conn, "Send CV to y@beta.co.uk")
    run(conn, resolver=_mx_ok)
    key = extract_contact.cooldown_key
    assert key(conn, a) == key(conn, b) == "acme.com.ng"
    assert key(conn, c) == key(conn, d) == "beta.co.uk"


@pytest.mark.parametrize("domain,expected", [
    ("acme.us.com", "acme.us.com"), ("acme.co.com", "acme.co.com"), ("acme.com.com", "acme.com.com"),
    ("acme.nhs.uk", "acme.nhs.uk"), ("mail.acme.us.com", "acme.us.com"), ("acme.com.ng", "acme.com.ng"),
])
def test_registrable_domain_handles_shared_suffixes(domain, expected):
    assert extract_contact.registrable_domain(domain) == expected


def test_unrelated_employers_on_a_shared_suffix_get_different_keys(tmp_path):
    conn = _conn(tmp_path)
    a = _add(conn, "Send CV to hr@acme.us.com")
    b = _add(conn, "Send CV to hr@beta.us.com")
    run(conn, resolver=_mx_ok)
    key = extract_contact.cooldown_key
    assert key(conn, a) == "acme.us.com" and key(conn, b) == "beta.us.com"
    assert db.get_job(conn, a)["company"] == "Acme"


def test_suffix_like_brand_falls_back_to_harvested_company(tmp_path):
    conn = _conn(tmp_path)
    jid = _add(conn, "Send CV to hr@us.com", company="Harvested Co")
    run(conn, resolver=_mx_ok)
    assert db.get_job(conn, jid)["company"] == "Harvested Co"


def test_cooldown_key_fallbacks_are_normalised(tmp_path):
    conn = _conn(tmp_path)
    named = _add(conn, "Apply via website", company="  Beta LTD ")
    nothing = _add(conn, "Apply via website too")
    unverified = _add(conn, "Send CV to x@nomx.ng", company="Gamma")
    run(conn, resolver=lambda d: d != "nomx.ng")
    assert extract_contact.cooldown_key(conn, named) == "beta ltd"
    assert extract_contact.cooldown_key(conn, nothing) is None
    assert extract_contact.cooldown_key(conn, unverified) == "gamma"


@pytest.mark.parametrize("domain", ["yahoo.co.in", "yahoo.com.ng", "hotmail.fr", "outlook.co.uk",
                                    "gmail.com.ng", "mail.yahoo.com", "gmail.com", "live.com"])
def test_free_mail_variants_never_become_the_company(tmp_path, domain):
    conn = _conn(tmp_path)
    jid = _add(conn, f"Send CV to a@{domain}", company="Real Co")
    jid2 = _add(conn, f"Apply: b@{domain}")
    run(conn, resolver=_mx_ok)
    assert db.get_job(conn, jid)["company"] == "Real Co"
    assert db.get_job(conn, jid2)["company"] is None
    assert extract_contact.cooldown_key(conn, jid) == f"a@{domain}"


def test_unusable_domain_name_falls_back_to_harvested_company(tmp_path):
    conn = _conn(tmp_path)
    jid = _add(conn, "Send CV to hr@xn--80ak6aa92e.com", company="Harvested Co")
    run(conn, resolver=_mx_ok)
    assert db.get_job(conn, jid)["company"] == "Harvested Co"


def test_dns_timeout_writes_no_row_and_is_retried_next_run(tmp_path):
    conn = _conn(tmp_path)
    jid = _add(conn, "Send CV to hr@acme.ng", reach="digest_only")

    def down(domain):
        raise TimeoutError("dns")
    assert run(conn, resolver=down) == {"verified": 0, "unverified": 1, "none": 0}
    assert conn.execute("SELECT COUNT(*) FROM contacts").fetchone()[0] == 0
    assert run(conn, resolver=_mx_ok) == {"verified": 1, "unverified": 0, "none": 0}
    assert conn.execute("SELECT confidence FROM contacts WHERE job_id=?", (jid,)).fetchone()[0] == "verified"
    assert db.get_job(conn, jid)["company"] == "Acme"


def test_dns_failure_cached_within_a_run_but_not_across_runs(tmp_path):
    conn = _conn(tmp_path)
    _add(conn, "Send CV to a@slow.ng")
    _add(conn, "Send CV to b@slow.ng")
    calls = []

    def down(domain):
        calls.append(domain)
        raise TimeoutError("dns")
    run(conn, resolver=down)
    assert calls == ["slow.ng"]
    run(conn, resolver=down)
    assert calls == ["slow.ng", "slow.ng"]


def test_mx_cached_per_domain_and_dns_failure_isolated(tmp_path):
    conn = _conn(tmp_path)
    _add(conn, "Send CV to a@acme.ng")
    _add(conn, "Apply: b@acme.ng")
    _add(conn, "Apply: c@slow.ng")
    calls = []

    def resolver(domain):
        calls.append(domain)
        if domain == "slow.ng":
            raise TimeoutError("dns")
        return True

    stats = run(conn, resolver=resolver)
    assert stats == {"verified": 2, "unverified": 1, "none": 0}
    assert sorted(calls) == ["acme.ng", "slow.ng"]


def test_rerun_does_not_duplicate_contacts(tmp_path):
    conn = _conn(tmp_path)
    _add(conn, "Send CV to a@acme.ng")
    run(conn, resolver=_mx_ok)
    run(conn, resolver=_mx_ok)
    assert conn.execute("SELECT COUNT(*) FROM contacts").fetchone()[0] == 1


def test_default_resolver_is_dns_mx_lookup(monkeypatch):
    seen = {}

    def fake_resolve(domain, rtype, lifetime):
        seen.update(domain=domain, rtype=rtype, lifetime=lifetime)
        return ["mx"]
    monkeypatch.setattr(extract_contact.dns.resolver, "resolve", fake_resolve)
    assert extract_contact.default_resolver("acme.ng") is True
    assert seen["rtype"] == "MX" and seen["lifetime"] <= 5

    def nx(domain, rtype, lifetime):
        raise extract_contact.dns.resolver.NXDOMAIN()
    monkeypatch.setattr(extract_contact.dns.resolver, "resolve", nx)
    assert extract_contact.default_resolver("nope.ng") is False
