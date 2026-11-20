from datetime import datetime, timedelta, timezone

import pytest

from tools import db, gate_jobs
from tools.extract_contact import cooldown_key
from tools.gate_jobs import (CONFLICTING_RESTRICTIONS, SOURCE_DEFAULTS, WORLDWIDE_MARKERS,
                             gate, reachability, run)
from tools.models import ClientConfig, JobPosting

NOW = datetime(2026, 11, 20, 9, 0, tzinfo=timezone.utc)
GOOD_PAY = "Pay: ₦400,000 monthly"


@pytest.fixture
def client():
    return ClientConfig(
        name="joshua", email="j@example.com", titles=["AI Engineer"], skills=["python"],
        salary_floor_ngn_monthly=200_000, locations=["Nigeria", "Remote", "Aba", "Abia", "Lagos"],
        work_auth=["Nigeria"], work_modes=["remote"], blocklist=["Badco"], daily_cap=5,
        review_window_hours=3, tone="x", requires_operator_approval=False)


@pytest.fixture
def conn(tmp_path):
    c = db.connect(tmp_path / "t.db")
    db.init_schema(c)
    return c


def _job(**kw):
    d = dict(source="jobberman", source_url="u", company="Acme", title="AI Engineer", location=None,
             body="x", salary_text=None, posted_at=None, employer_domain=None, external_id=None)
    d.update(kw)
    return JobPosting(**d)


def _row(conn, *, contact="hr@acme.ng", reachability=None, **kw):
    """Insert a job (plus a verified contact, which emailability requires) and return it as a dict."""
    d = dict(source="jobberman", company="Acme", title="AI Engineer", location=None, body="x",
             salary_text=None, posted_at=None, employer_domain=None)
    d.update(kw)
    if isinstance(d["posted_at"], datetime):
        d["posted_at"] = d["posted_at"].isoformat()
    n = conn.execute("SELECT COUNT(*) FROM jobs").fetchone()[0]
    cur = conn.execute(
        "INSERT INTO jobs (content_hash, source, source_url, company, title, location, body, salary_text,"
        " posted_at, employer_domain, reachability) VALUES (?,?,?,?,?,?,?,?,?,?,?)",
        (f"h{n}", d["source"], "u", d["company"], d["title"], d["location"], d["body"],
         d["salary_text"], d["posted_at"], d["employer_domain"], reachability))
    if contact:
        conn.execute("INSERT INTO contacts (job_id, address, confidence) VALUES (?,?,?)",
                     (cur.lastrowid, contact, "verified"))
    conn.commit()
    return db.get_job(conn, cur.lastrowid)


def _add_cooldown(conn, client_name, key, when):
    conn.execute("INSERT INTO company_cooldowns (client, company, last_sent_at) VALUES (?,?,?)",
                 (client_name, key, when.isoformat()))
    conn.commit()


def _g(conn, j, client, employer=None):
    return gate(conn, j, client, employer, NOW)


@pytest.mark.parametrize("source,expected", [
    ("jobberman", "email_eligible"), ("myjobmag", "email_eligible"),
    ("telegram", "email_eligible"), ("remoteok", "digest_only"),
    ("remotive", "digest_only"), ("arbeitnow", "digest_only"),
    ("himalayas", "digest_only"), ("greenhouse", "digest_only"),
    ("lever", "digest_only"), ("ashby", "digest_only"), ("workable", "digest_only"),
])
def test_reachability_defaults_by_source(source, expected):
    assert reachability(_job(source=source, body="Remote role."), None) == expected


def test_source_defaults_enumerate_every_source():
    assert set(SOURCE_DEFAULTS) == {"jobberman", "myjobmag", "telegram", "remoteok", "remotive",
                                    "arbeitnow", "himalayas", "greenhouse", "lever", "ashby", "workable"}


def test_unknown_source_defaults_to_digest_only():
    assert reachability(_job(source="brandnew", body="Remote role."), None) == "digest_only"


def test_feed_job_earns_email_when_posting_says_worldwide():
    j = _job(source="remoteok", body="Remote, hire from anywhere in the world.")
    assert reachability(j, None) == "email_eligible"


def test_feed_job_stays_digest_when_worldwide_is_contradicted():
    j = _job(source="remoteok", body="Remote from anywhere. Must be US-based and authorized to work in the US.")
    assert reachability(j, None) == "digest_only"


def test_registry_employer_earns_email_only_on_true_evidence_flag():
    j = _job(source="greenhouse", body="Remote.", location="Remote")
    assert reachability(j, {"hires_from_nigeria": True}) == "email_eligible"
    assert reachability(j, {"hires_from_nigeria": None}) == "digest_only"
    assert reachability(j, {"hires_from_nigeria": False}) == "digest_only"


def test_ats_job_at_nigeria_hiring_employer_but_foreign_location_is_digest_only():
    for loc in ("Lisbon, Portugal", "London, UK", "Remote - Poland", "Madrid, Spain"):
        j = _job(source="greenhouse", body="Great role.", location=loc)
        assert reachability(j, {"hires_from_nigeria": True}) == "digest_only", loc


def test_ats_job_at_nigeria_hiring_employer_with_nigerian_or_plain_remote_location_is_eligible():
    for loc in ("Lagos, Nigeria", "Remote, Nigeria", "Remote", "Remote - Worldwide"):
        j = _job(source="greenhouse", body="Great role.", location=loc)
        assert reachability(j, {"hires_from_nigeria": True}) == "email_eligible", loc


def test_ats_job_with_unknown_location_is_digest_only():
    j = _job(source="greenhouse", body="Great role.", location=None)
    assert reachability(j, {"hires_from_nigeria": True}) == "digest_only"


@pytest.mark.parametrize("loc,expected", [
    ("Remote - Africa", "email_eligible"), ("Remote - EMEA", "email_eligible"),
    ("Abuja, Nigeria", "email_eligible"), ("Lagos or London", "digest_only"),
    ("Nigeria or Poland", "digest_only"),
])
def test_ats_location_comparison_is_consistent(loc, expected):
    j = _job(source="greenhouse", body="Great role.", location=loc)
    assert reachability(j, {"hires_from_nigeria": True}) == expected


def test_ats_job_with_conflicting_body_restriction_is_digest_only():
    j = _job(source="greenhouse", body="Must be authorized to work in the US.", location="Remote")
    assert reachability(j, {"hires_from_nigeria": True}) == "digest_only"


def test_constants_are_tuples_of_strings():
    assert isinstance(WORLDWIDE_MARKERS, tuple) and isinstance(CONFLICTING_RESTRICTIONS, tuple)
    assert WORLDWIDE_MARKERS and CONFLICTING_RESTRICTIONS
    assert all(isinstance(x, str) for x in WORLDWIDE_MARKERS + CONFLICTING_RESTRICTIONS)


def test_salary_below_floor_is_gated_out(client, conn):
    j = _row(conn, body="Pay: ₦90,000 monthly", source="jobberman")
    status, reason = _g(conn, j, client)
    assert status == "gated_out" and "salary" in reason.lower()


# Review Focus 1
def test_missing_salary_is_never_gated_out(client, conn):
    j = _row(conn, body="Competitive pay.", source="jobberman")
    status, reason = _g(conn, j, client)
    assert status == "digest_only" and "salary" in reason.lower()


def test_salary_at_or_above_floor_passes(client, conn):
    j = _row(conn, body=GOOD_PAY, source="jobberman")
    assert _g(conn, j, client)[0] == "email_eligible"


def test_salary_text_column_is_used(client, conn):
    j = _row(conn, body="Great role.", salary_text="₦90,000 monthly", source="jobberman")
    assert _g(conn, j, client)[0] == "gated_out"


def test_company_on_cooldown_is_gated_out(client, conn):
    j = _row(conn, company="Acme", source="jobberman", body=GOOD_PAY)
    _add_cooldown(conn, client.name, cooldown_key(conn, j["id"]), NOW - timedelta(days=30))
    status, reason = _g(conn, j, client)
    assert status == "gated_out" and "cooldown" in reason.lower()


def test_cooldown_expires_after_90_days(client, conn):
    j = _row(conn, company="Acme", source="jobberman", body=GOOD_PAY)
    _add_cooldown(conn, client.name, cooldown_key(conn, j["id"]), NOW - timedelta(days=91))
    assert _g(conn, j, client)[0] == "email_eligible"


def test_another_clients_cooldown_does_not_block_this_client(client, conn):
    j = _row(conn, company="Acme", source="jobberman", body=GOOD_PAY)
    _add_cooldown(conn, "other_client", cooldown_key(conn, j["id"]), NOW - timedelta(days=1))
    assert _g(conn, j, client)[0] == "email_eligible"


def test_cooldown_key_is_the_opaque_domain_shared_across_mailboxes(client, conn):
    first = _row(conn, company="Acme", contact="hr@acme.ng", body=GOOD_PAY)
    _add_cooldown(conn, client.name, cooldown_key(conn, first["id"]), NOW - timedelta(days=5))
    other_role = _row(conn, company="Acme Ltd", contact="jobs@acme.ng", body=GOOD_PAY)
    assert _g(conn, other_role, client)[0] == "gated_out"


def test_cooldown_falls_back_to_company_name_key_without_contact(client, conn):
    j = _row(conn, company="Acme", contact=None, body=GOOD_PAY)
    _add_cooldown(conn, client.name, "acme", NOW - timedelta(days=5))
    assert _g(conn, j, client)[0] == "gated_out"


def test_blocklisted_company_is_gated_out(client, conn):
    j = _row(conn, company=client.blocklist[0], source="jobberman", body=GOOD_PAY)
    status, reason = _g(conn, j, client)
    assert status == "gated_out" and "blocklist" in reason.lower()


def test_blocklist_is_case_insensitive(client, conn):
    j = _row(conn, company="BADCO Ltd", source="jobberman", body=GOOD_PAY)
    assert _g(conn, j, client)[0] == "gated_out"


def test_posting_requiring_unavailable_work_authorization_is_gated_out(client, conn):
    j = _row(conn, source="jobberman", body="₦400,000 monthly. Must have US work authorization.")
    status, reason = _g(conn, j, client)
    assert status == "gated_out" and "authorization" in reason.lower()


def test_stale_posting_is_gated_out(client, conn):
    j = _row(conn, source="jobberman", body="₦400,000 monthly", posted_at=NOW - timedelta(days=60))
    status, reason = _g(conn, j, client)
    assert status == "gated_out" and "days" in reason


def test_recent_and_unknown_age_postings_are_not_stale(client, conn):
    fresh = _row(conn, body=GOOD_PAY, posted_at=NOW - timedelta(days=44))
    unknown = _row(conn, body=GOOD_PAY, posted_at=None)
    assert _g(conn, fresh, client)[0] == "email_eligible"
    assert _g(conn, unknown, client)[0] == "email_eligible"


def test_gate_order_short_circuits_blocklist_first(client, conn):
    j = _row(conn, company="Badco", body="₦90,000 monthly. US work authorization.",
             posted_at=NOW - timedelta(days=90))
    assert "blocklist" in _g(conn, j, client)[1].lower()


# --- controller rulings -------------------------------------------------

def test_verified_contact_is_required_for_email_eligibility(client, conn):
    j = _row(conn, contact=None, body=GOOD_PAY)
    status, reason = _g(conn, j, client)
    assert status == "digest_only" and "verified" in reason.lower()


def test_unverified_contact_does_not_make_job_emailable(client, conn):
    j = _row(conn, contact=None, body=GOOD_PAY)
    conn.execute("INSERT INTO contacts (job_id, address, confidence) VALUES (?,?,?)",
                 (j["id"], "hr@acme.ng", "unverified"))
    conn.commit()
    assert _g(conn, j, client)[0] == "digest_only"


def test_reachability_column_alone_does_not_grant_email(client, conn):
    j = _row(conn, contact=None, reachability="email_eligible", body=GOOD_PAY)
    assert _g(conn, j, client)[0] == "digest_only"


def test_null_company_with_verified_freemail_is_still_email_eligible(client, conn):
    j = _row(conn, company=None, contact="jobs@gmail.com", body=GOOD_PAY)
    assert _g(conn, j, client)[0] == "email_eligible"


def test_existing_digest_only_mark_is_never_promoted(client, conn):
    j = _row(conn, reachability="digest_only", body=GOOD_PAY)
    status, reason = _g(conn, j, client)
    assert status == "digest_only" and "digest_only" in reason


def test_sticky_digest_only_beats_worldwide_and_employer_upgrades(client, conn):
    j = _row(conn, source="greenhouse", reachability="digest_only", location="Remote",
             body="Remote, hire from anywhere in the world. ₦400,000 monthly")
    assert _g(conn, j, client, {"hires_from_nigeria": True})[0] == "digest_only"


def test_ats_job_with_foreign_location_is_digest_via_gate(client, conn):
    j = _row(conn, source="greenhouse", location="Lisbon, Portugal", body=GOOD_PAY)
    assert _g(conn, j, client, {"hires_from_nigeria": True})[0] == "digest_only"


def test_ats_job_with_nigerian_location_is_email_eligible_via_gate(client, conn):
    j = _row(conn, source="greenhouse", location="Lagos, Nigeria", body=GOOD_PAY)
    assert _g(conn, j, client, {"hires_from_nigeria": True})[0] == "email_eligible"


def test_every_outcome_has_a_reason(client, conn):
    jobs = [_row(conn, company="Badco"), _row(conn, body="₦90,000 monthly"), _row(conn, body=GOOD_PAY),
            _row(conn, body="nothing"), _row(conn, contact=None, body=GOOD_PAY),
            _row(conn, source="remoteok", body=GOOD_PAY)]
    for j in jobs:
        status, reason = _g(conn, j, client)
        assert status in {"email_eligible", "digest_only", "gated_out"}
        assert isinstance(reason, str) and len(reason) > 10


def test_gate_does_not_write_to_the_database(client, conn):
    j = _row(conn, body=GOOD_PAY)
    _g(conn, j, client)
    row = conn.execute("SELECT status, reachability FROM jobs WHERE id=?", (j["id"],)).fetchone()
    assert (row["status"], row["reachability"]) == ("pending", None)


# --- run ----------------------------------------------------------------

def test_run_updates_status_reachability_and_counts(client, conn):
    good = _row(conn, body=GOOD_PAY)
    low = _row(conn, body="₦90,000 monthly")
    nosal = _row(conn, body="Competitive.")
    done = _row(conn, body=GOOD_PAY)
    conn.execute("UPDATE jobs SET status='sent' WHERE id=?", (done["id"],))
    conn.commit()
    counts = run(conn, client, now=NOW, employers=[])
    assert counts == {"email_eligible": 1, "digest_only": 1, "gated_out": 1}
    assert db.get_job(conn, good["id"])["status"] == "email_eligible"
    assert db.get_job(conn, good["id"])["reachability"] == "email_eligible"
    assert db.get_job(conn, nosal["id"])["status"] == "digest_only"
    assert db.get_job(conn, nosal["id"])["reachability"] == "digest_only"
    assert db.get_job(conn, low["id"])["status"] == "gated_out"
    assert db.get_job(conn, done["id"])["status"] == "sent"


def test_run_matches_employer_from_registry_by_domain(client, conn):
    j = _row(conn, source="greenhouse", location="Lagos, Nigeria", employer_domain="moniepoint.com",
             body=GOOD_PAY)
    counts = run(conn, client, now=NOW, employers=[{"company": "Moniepoint", "domain": "moniepoint.com",
                                                    "hires_from_nigeria": True}])
    assert counts["email_eligible"] == 1
    assert db.get_job(conn, j["id"])["status"] == "email_eligible"


def test_run_does_not_reprocess_settled_jobs(client, conn):
    _row(conn, body=GOOD_PAY)
    run(conn, client, now=NOW, employers=[])
    assert run(conn, client, now=NOW, employers=[]) == {"email_eligible": 0, "digest_only": 0, "gated_out": 0}


def test_run_survives_one_bad_job(client, conn, monkeypatch, caplog):
    _row(conn, body=GOOD_PAY)
    _row(conn, body=GOOD_PAY)
    real = gate_jobs.gate
    calls = []

    def flaky(*a, **k):
        calls.append(1)
        if len(calls) == 1:
            raise RuntimeError("boom")
        return real(*a, **k)
    monkeypatch.setattr(gate_jobs, "gate", flaky)
    counts = run(conn, client, now=NOW, employers=[])
    assert counts["email_eligible"] == 1
    assert "boom" in caplog.text


def test_run_defaults_to_the_committed_registry(client, conn):
    _row(conn, body=GOOD_PAY)
    assert run(conn, client, now=NOW)["email_eligible"] == 1


# --- review fixes -------------------------------------------------------

@pytest.mark.parametrize("body", [
    "We are a US-based startup hiring worldwide. " + GOOD_PAY,
    "Join us based in Lagos. " + GOOD_PAY,
    "Apply to us only via email. " + GOOD_PAY,
])
def test_pronoun_us_and_non_restrictive_us_based_are_not_gated_out(client, conn, body):
    j = _row(conn, body=body)
    assert _g(conn, j, client)[0] == "email_eligible"


@pytest.mark.parametrize("body", [
    "Candidates must be US-based. " + GOOD_PAY,
    "Must be a US citizen. " + GOOD_PAY,
    "Applicants must reside in the UK. " + GOOD_PAY,
    "Requires UK work permit. " + GOOD_PAY,
])
def test_real_restrictions_are_still_gated_out(client, conn, body):
    assert _g(conn, _row(conn, body=body), client)[0] == "gated_out"


def test_blocklist_also_checks_the_verified_contact_domain(client, conn):
    j = _row(conn, company=None, employer_domain=None, contact="hr@badco.com", body=GOOD_PAY)
    status, reason = _g(conn, j, client)
    assert status == "gated_out" and "blocklist" in reason.lower()


def test_cooldown_boundary_is_exactly_90_days(client, conn):
    j = _row(conn, body=GOOD_PAY)
    key = cooldown_key(conn, j["id"])
    _add_cooldown(conn, client.name, key, NOW - timedelta(days=89, hours=23))
    assert _g(conn, j, client)[0] == "gated_out"
    conn.execute("UPDATE company_cooldowns SET last_sent_at = ?", ((NOW - timedelta(days=90)).isoformat(),))
    conn.commit()
    assert _g(conn, j, client)[0] == "email_eligible"


def test_rejected_contact_does_not_make_job_emailable(client, conn):
    j = _row(conn, contact=None, body=GOOD_PAY)
    conn.execute("INSERT INTO contacts (job_id, address, confidence) VALUES (?,?,?)",
                 (j["id"], "hr@acme.ng", "rejected"))
    conn.commit()
    assert _g(conn, j, client)[0] == "digest_only"


def test_run_keeps_a_premarked_digest_only_row_digest_only(client, conn):
    j = _row(conn, reachability="digest_only", body=GOOD_PAY)
    assert run(conn, client, now=NOW, employers=[]) == {"email_eligible": 0, "digest_only": 1, "gated_out": 0}
    row = db.get_job(conn, j["id"])
    assert (row["status"], row["reachability"]) == ("digest_only", "digest_only")
    # a second run must not promote it either, even though it has a verified contact
    run(conn, client, now=NOW, employers=[])
    assert db.get_job(conn, j["id"])["status"] == "digest_only"


def test_run_with_missing_contact_settles_digest_only(client, conn):
    j = _row(conn, contact=None, body=GOOD_PAY)
    assert run(conn, client, now=NOW, employers=[])["digest_only"] == 1
    assert db.get_job(conn, j["id"])["status"] == "digest_only"


def test_run_persists_the_reason(client, conn):
    ok = _row(conn, body=GOOD_PAY)
    low = _row(conn, body="Pay: ₦90,000 monthly")
    run(conn, client, now=NOW, employers=[])
    assert "verified" in db.get_job(conn, ok["id"])["gate_reason"]
    assert "salary below floor" in db.get_job(conn, low["id"])["gate_reason"]


def test_late_verified_contact_promotes_a_digest_job_on_a_later_run(client, conn):
    j = _row(conn, contact=None, body=GOOD_PAY)          # run 1: DNS timed out, nothing verified yet
    run(conn, client, now=NOW, employers=[])
    assert db.get_job(conn, j["id"])["status"] == "digest_only"
    conn.execute("INSERT INTO contacts (job_id, address, confidence) VALUES (?,?,?)",
                 (j["id"], "hr@acme.ng", "verified"))    # run 2: extract_contact finally verified it
    conn.commit()
    assert run(conn, client, now=NOW, employers=[]) == {"email_eligible": 1, "digest_only": 0, "gated_out": 0}
    row = db.get_job(conn, j["id"])
    assert (row["status"], row["reachability"]) == ("email_eligible", "email_eligible")


def test_late_contact_does_not_promote_when_another_cap_remains(client, conn):
    j = _row(conn, contact=None, body="Competitive pay.")
    run(conn, client, now=NOW, employers=[])
    conn.execute("INSERT INTO contacts (job_id, address, confidence) VALUES (?,?,?)",
                 (j["id"], "hr@acme.ng", "verified"))
    conn.commit()
    run(conn, client, now=NOW, employers=[])
    assert db.get_job(conn, j["id"])["status"] == "digest_only"


def test_init_schema_adds_gate_reason_to_an_older_database(tmp_path):
    import sqlite3
    path = tmp_path / "old.db"
    old = sqlite3.connect(path)
    old.execute("CREATE TABLE jobs (id INTEGER PRIMARY KEY, content_hash TEXT, source TEXT, source_url TEXT,"
                " title TEXT, body TEXT, status TEXT, reachability TEXT)")
    old.commit()
    old.close()
    c = db.connect(path)
    db.init_schema(c)
    assert "gate_reason" in [r[1] for r in c.execute("PRAGMA table_info(jobs)")]


@pytest.mark.parametrize("loc,expected", [
    ("Warri", "email_eligible"), ("Onitsha", "email_eligible"), ("Abeokuta", "email_eligible"),
    ("Okpuala-Ngwa", "email_eligible"), (None, "email_eligible"),
    ("London", "digest_only"), ("Lagos or London", "digest_only"), ("New York, USA", "digest_only"),
])
def test_nigerian_board_location_conflicts_only_for_known_foreign_places(loc, expected):
    assert reachability(_job(source="jobberman", body="Great role.", location=loc), None) == expected


@pytest.mark.parametrize("loc,expected", [
    ("Warri", "digest_only"), (None, "digest_only"), ("Lisbon", "digest_only"),
    ("Remote - Africa", "email_eligible"), ("Remote - EMEA", "email_eligible"),
])
def test_ats_location_stays_strict_for_digest_default_sources(loc, expected):
    j = _job(source="greenhouse", body="Great role.", location=loc)
    assert reachability(j, {"hires_from_nigeria": True}) == expected


def test_gate_demotes_a_nigerian_board_job_located_abroad(client, conn):
    j = _row(conn, location="London, UK", body=GOOD_PAY)
    status, reason = _g(conn, j, client)
    assert status == "digest_only" and "London".lower() in reason.lower()
