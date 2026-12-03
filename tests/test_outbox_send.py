from datetime import datetime, timedelta, timezone

import pytest

from tools import db, outbox_send
from tools.models import ClientConfig, MasterProfile
from tools.queue_review import enqueue

NOW = datetime(2026, 1, 10, 12, 0, tzinfo=timezone.utc)
OLD = NOW - timedelta(hours=5)  # past the 3 h review window


@pytest.fixture
def client():
    return ClientConfig(
        name="joshua", email="j@example.com", titles=["AI Engineer"], skills=["python"],
        salary_floor_ngn_monthly=1, locations=["Nigeria"], work_auth=["Nigeria"], work_modes=["remote"],
        blocklist=[], daily_cap=2, review_window_hours=3, tone="x", requires_operator_approval=False)


@pytest.fixture
def profile():
    return MasterProfile(name="J", email="j@example.com", phone="1", headline="h", summary="s", roles=[],
                         projects=[], skills=["Python"], education=[], links=[], needs_confirmation=False)


@pytest.fixture
def conn(tmp_path, monkeypatch):
    monkeypatch.setattr(outbox_send, "check", lambda *a, **k: [])
    c = db.connect(tmp_path / "t.db")
    db.init_schema(c)
    return c


@pytest.fixture
def cv(tmp_path):
    p = tmp_path / "cv.pdf"
    p.write_bytes(b"%PDF-1.4 x")
    return str(p)


def _queue(conn, client, cv, n=1, to="hr@acme.com", at=OLD):
    ids = []
    for i in range(n):
        cur = conn.execute("INSERT INTO jobs (content_hash, source, source_url, title, body, status) "
                           "VALUES (?, 'x', 'u', 'AI Engineer', 'python', 'queued')", (f"h{i}-{to}",))
        conn.commit()
        ids.append(enqueue(conn, cur.lastrowid, client, "Re: AI Engineer", "body", cv, to, now=at))
    return ids


def _status(conn, oid):
    return conn.execute("SELECT status FROM outbox WHERE id = ?", (oid,)).fetchone()[0]


def test_list_returns_due_rows_with_absolute_cv(conn, client, profile, cv):
    (oid,) = _queue(conn, client, cv)
    out = outbox_send.list_due(conn, client, NOW, profile=profile)
    assert out["refused"] is None and [r["id"] for r in out["rows"]] == [oid]
    assert out["rows"][0]["cv_file"] == cv and out["rows"][0]["to"] == "hr@acme.com"


def test_rows_inside_the_review_window_are_not_listed(conn, client, profile, cv):
    _queue(conn, client, cv, at=NOW - timedelta(hours=1))
    assert outbox_send.list_due(conn, client, NOW, profile=profile)["rows"] == []


def test_nothing_is_offered_while_the_profile_needs_confirmation(conn, client, profile, cv):
    _queue(conn, client, cv)
    profile.needs_confirmation = True
    out = outbox_send.list_due(conn, client, NOW, profile=profile)
    assert out["rows"] == [] and "needs_confirmation" in out["refused"]
    assert "needs_confirmation" in outbox_send.claim(conn, client, 1, NOW, profile=profile)["refused"]


def test_claim_is_atomic_and_at_most_once(conn, client, profile, cv):
    (oid,) = _queue(conn, client, cv)
    first = outbox_send.claim(conn, client, oid, NOW, profile=profile)
    assert first["refused"] is None and _status(conn, oid) == "sending"
    assert outbox_send.claim(conn, client, oid, NOW, profile=profile)["refused"]  # sending is never due


def test_mark_sent_records_cooldown_and_job(conn, client, profile, cv):
    (oid,) = _queue(conn, client, cv)
    conn.execute("INSERT INTO contacts (job_id, address, confidence) VALUES (1, 'hr@acme.com', 'verified')")
    conn.commit()
    outbox_send.claim(conn, client, oid, NOW, profile=profile)
    assert outbox_send.mark(conn, client, oid, "sent", now=NOW) == {"ok": True}
    assert _status(conn, oid) == "sent"
    assert conn.execute("SELECT COUNT(*) FROM company_cooldowns").fetchone()[0] == 1
    assert conn.execute("SELECT status FROM jobs").fetchone()[0] == "sent"


def test_unconfirmed_is_held_and_never_offered_again(conn, client, profile, cv):
    (oid,) = _queue(conn, client, cv)
    outbox_send.claim(conn, client, oid, NOW, profile=profile)
    outbox_send.mark(conn, client, oid, "unconfirmed", "timeout", now=NOW)
    assert _status(conn, oid) == "held"
    assert outbox_send.list_due(conn, client, NOW, profile=profile)["rows"] == []


def test_failed_is_retriable_next_listing(conn, client, profile, cv):
    (oid,) = _queue(conn, client, cv)
    outbox_send.claim(conn, client, oid, NOW, profile=profile)
    outbox_send.mark(conn, client, oid, "failed", "API 500", now=NOW)
    assert _status(conn, oid) == "send_failed"
    assert [r["id"] for r in outbox_send.list_due(conn, client, NOW, profile=profile)["rows"]] == [oid]


def test_mark_requires_a_claimed_row(conn, client, profile, cv):
    (oid,) = _queue(conn, client, cv)
    assert outbox_send.mark(conn, client, oid, "sent", now=NOW)["ok"] is False
    assert _status(conn, oid) == "queued"


def test_daily_cap_counts_rows_sent_today(conn, client, profile, cv):
    ids = _queue(conn, client, cv, n=3)
    for oid in ids[:2]:
        outbox_send.claim(conn, client, oid, NOW, profile=profile)
        outbox_send.mark(conn, client, oid, "sent", now=NOW)
    out = outbox_send.list_due(conn, client, NOW, profile=profile)
    assert out["rows"] == [] and "daily cap" in out["refused"]
    assert "daily cap" in outbox_send.claim(conn, client, ids[2], NOW, profile=profile)["refused"]
    tomorrow = NOW + timedelta(days=1)
    assert [r["id"] for r in outbox_send.list_due(conn, client, tomorrow, profile=profile)["rows"]] == [ids[2]]


def test_failed_recheck_holds_the_row(conn, client, profile, cv, monkeypatch):
    (oid,) = _queue(conn, client, cv)
    monkeypatch.setattr(outbox_send, "check", lambda *a, **k: ["placeholder in body"])
    assert outbox_send.list_due(conn, client, NOW, profile=profile)["rows"] == []
    assert "held" in outbox_send.claim(conn, client, oid, NOW, profile=profile)["refused"]
    assert _status(conn, oid) == "held"


def test_missing_cv_blocks_listing_and_holds_on_claim(conn, client, profile, tmp_path):
    (oid,) = _queue(conn, client, str(tmp_path / "gone.pdf"))
    assert outbox_send.list_due(conn, client, NOW, profile=profile)["rows"] == []
    assert "missing" in outbox_send.claim(conn, client, oid, NOW, profile=profile)["refused"]


def test_other_clients_rows_are_never_touched(conn, client, profile, cv):
    (oid,) = _queue(conn, client, cv)
    other = ClientConfig(**{**client.__dict__, "name": "someone"})
    assert outbox_send.list_due(conn, other, NOW, profile=profile)["rows"] == []
    assert outbox_send.claim(conn, other, oid, NOW, profile=profile)["refused"]
    assert outbox_send.mark(conn, other, oid, "sent", now=NOW)["ok"] is False
