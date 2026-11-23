from pathlib import Path

from tools import db
from tools.models import ClientConfig, JobPosting, MasterProfile

ROOT = Path(__file__).resolve().parent.parent


def _job(**kw):
    base = dict(source="telegram", source_url="https://t.me/x/1",
                company="Acme", title="AI Engineer", location="Lagos",
                body="send CV to jobs@acme.ng", salary_text=None,
                posted_at=None, employer_domain="acme.ng", external_id=None)
    base.update(kw)
    return JobPosting(**base)


def test_init_schema_creates_all_tables(tmp_path):
    conn = db.connect(tmp_path / "t.db"); db.init_schema(conn)
    names = {r[0] for r in conn.execute(
        "SELECT name FROM sqlite_master WHERE type='table'")}
    assert {"jobs", "job_scores", "contacts", "outbox", "company_cooldowns",
            "model_calls", "run_metrics", "duplicates"} <= names


def test_init_schema_is_idempotent(tmp_path):
    conn = db.connect(tmp_path / "t.db")
    db.init_schema(conn)
    db.init_schema(conn)


def test_upsert_job_is_idempotent_on_content_hash(tmp_path):
    conn = db.connect(tmp_path / "t.db"); db.init_schema(conn)
    job = _job()
    id1, new1 = db.upsert_job(conn, job, "HASH1")
    id2, new2 = db.upsert_job(conn, job, "HASH1")
    assert new1 is True and new2 is False and id1 == id2


def test_different_hash_inserts_new_row(tmp_path):
    conn = db.connect(tmp_path / "t.db"); db.init_schema(conn)
    id1, _ = db.upsert_job(conn, _job(), "A")
    id2, new2 = db.upsert_job(conn, _job(), "B")
    assert new2 is True and id1 != id2


def test_new_job_starts_pending(tmp_path):
    conn = db.connect(tmp_path / "t.db"); db.init_schema(conn)
    jid, _ = db.upsert_job(conn, _job(), "H")
    assert db.get_job(conn, jid)["status"] == "pending"


def test_job_with_no_company_can_be_stored_and_read_back(tmp_path):
    conn = db.connect(tmp_path / "t.db"); db.init_schema(conn)
    jid, new = db.upsert_job(conn, _job(company=None), "NOCO")
    assert new is True
    assert db.get_job(conn, jid)["company"] is None


def test_get_job_missing_returns_none(tmp_path):
    conn = db.connect(tmp_path / "t.db"); db.init_schema(conn)
    assert db.get_job(conn, 999) is None


def test_client_config_and_master_profile_load_from_repo_files():
    cfg = ClientConfig.load(ROOT / "clients" / "joshua.json")
    prof = MasterProfile.load(ROOT / "profiles" / "joshua.json")
    assert cfg.name == "joshua"
    assert cfg.daily_cap == 5
    assert cfg.salary_floor_ngn_monthly == 200_000
    assert cfg.email == prof.email
    assert prof.roles, "master profile must list at least one role"
    assert isinstance(prof.needs_confirmation, bool)
    assert isinstance(prof.links, list)


def test_load_raises_value_error_naming_missing_key(tmp_path):
    p = tmp_path / "bad.json"
    p.write_text('{"email": "a@b.c"}')
    try:
        ClientConfig.load(p)
    except ValueError as e:
        assert "titles" in str(e)
    else:
        raise AssertionError("expected ValueError")
