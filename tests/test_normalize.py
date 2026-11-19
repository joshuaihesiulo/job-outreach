from tools import db
from tools.models import JobPosting
from tools.normalize import clean_text, content_hash, ingest


def _job(**kw):
    base = dict(source="telegram", source_url="https://t.me/x/1",
                company="Acme", title="AI Engineer", location="Lagos",
                body="send CV to jobs@acme.ng", salary_text=None,
                posted_at=None, employer_domain="acme.ng", external_id=None)
    base.update(kw)
    return JobPosting(**base)


def _fresh_db(tmp_path):
    conn = db.connect(tmp_path / "t.db")
    db.init_schema(conn)
    return conn


def test_hash_ignores_case_whitespace_and_punctuation():
    a = _job(company="Acme  Ltd.", title="AI Engineer", location="Lagos")
    b = _job(company="acme ltd", title="ai  engineer", location="lagos")
    assert content_hash(a) == content_hash(b)


def test_hash_distinguishes_different_companies():
    assert content_hash(_job(company="Acme")) != content_hash(_job(company="Globex"))


def test_hash_without_company_falls_back_to_body():
    a = _job(company=None, body="Hiring a cook in Abuja")
    b = _job(company=None, body="Hiring a driver in Ibadan")
    same = _job(company=None, body="hiring  a COOK in abuja!", source_url="https://t.me/y/2")
    assert content_hash(a) != content_hash(b)
    assert content_hash(a) == content_hash(same)


def test_hash_with_blank_or_suffix_only_company_falls_back_to_body():
    for company in ("", "   ", "Ltd"):
        a = _job(company=company, body="Hiring a cook in Abuja")
        b = _job(company=company, body="Hiring a driver in Ibadan")
        assert content_hash(a) != content_hash(b), repr(company)


def test_same_job_from_two_sources_stored_once_and_recorded_as_duplicate(tmp_path):
    conn = _fresh_db(tmp_path)
    board = _job(source="jobberman", source_url="https://jobberman.com/j/1")
    tg = _job(source="telegram", source_url="https://t.me/ngjobs/55")
    stats = ingest(conn, [board, tg])
    assert stats == {"new": 1, "duplicate": 1}
    assert conn.execute("SELECT COUNT(*) FROM jobs").fetchone()[0] == 1
    assert conn.execute("SELECT source FROM jobs").fetchone()[0] == "jobberman"
    assert conn.execute("SELECT COUNT(*) FROM duplicates").fetchone()[0] == 1
    dup = conn.execute("SELECT source, source_url FROM duplicates").fetchone()
    assert (dup["source"], dup["source_url"]) == ("telegram", "https://t.me/ngjobs/55")


def test_clean_text_strips_entities_and_zero_width():
    assert clean_text("Send\u200b CV &amp;  r\u00e9sum\u00e9\n\nnow") == "Send CV & résumé now"
