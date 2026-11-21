from datetime import datetime, timedelta, timezone

import pytest

from tools import db, review
from tools.models import ClientConfig
from tools.queue_review import due_for_send, enqueue

NOW = datetime(2026, 1, 5, 9, 0, tzinfo=timezone.utc)


def _client(**kw):
    d = dict(name="ada", email="ada@example.com", titles=[], skills=[], salary_floor_ngn_monthly=0,
             locations=[], work_auth=[], work_modes=[], blocklist=[], daily_cap=5,
             review_window_hours=3, tone="Concise.", requires_operator_approval=False)
    d.update(kw)
    return ClientConfig(**d)


@pytest.fixture
def client():
    return _client()


@pytest.fixture
def conn(tmp_path):
    c = db.connect(tmp_path / "t.db")
    db.init_schema(c)
    for i in (1, 2):
        c.execute("INSERT INTO jobs (content_hash, source, source_url, company, title, body) "
                  "VALUES (?, 's', 'https://x.example/p', 'Acme', 'AI Engineer', 'body')", (f"h{i}",))
    c.commit()
    return c


def _enqueue(conn, client, job_id=1, **kw):
    return enqueue(conn, job_id, client, "s", "b", "cv.pdf", "a@b.ng", now=NOW, **kw)


def _set_status(conn, oid, status):
    conn.execute("UPDATE outbox SET status = ? WHERE id = ?", (status, oid))
    conn.commit()


def test_item_inside_review_window_is_not_due(conn, client):
    _enqueue(conn, client)
    assert due_for_send(conn, client, NOW + timedelta(hours=1)) == []


def test_item_past_review_window_is_due(conn, client):
    _enqueue(conn, client)
    assert len(due_for_send(conn, client, NOW + timedelta(hours=4))) == 1


def test_rejected_item_is_never_due(conn, client):
    oid = _enqueue(conn, client)
    _set_status(conn, oid, "rejected")
    assert due_for_send(conn, client, NOW + timedelta(days=5)) == []


def test_approved_item_is_due_immediately(conn, client):
    oid = _enqueue(conn, client)
    _set_status(conn, oid, "approved")
    assert len(due_for_send(conn, client, NOW + timedelta(minutes=1))) == 1


def test_operator_approval_flag_holds_items_until_approved(conn):
    c = _client(requires_operator_approval=True)
    oid = _enqueue(conn, c)
    assert due_for_send(conn, c, NOW + timedelta(days=2)) == []
    _set_status(conn, oid, "approved")
    assert len(due_for_send(conn, c, NOW + timedelta(days=2))) == 1


@pytest.mark.parametrize("status", ["sent", "sending", "held", "rejected"])
def test_finished_or_in_flight_statuses_are_never_due(conn, client, status):
    _set_status(conn, _enqueue(conn, client), status)
    assert due_for_send(conn, client, NOW + timedelta(days=30)) == []


def test_other_clients_items_are_not_due(conn, client):
    _enqueue(conn, client)
    assert due_for_send(conn, _client(name="bob"), NOW + timedelta(days=1)) == []


def test_due_items_come_oldest_first(conn, client):
    second = enqueue(conn, 2, client, "s", "b", "cv.pdf", "c@d.ng", now=NOW)
    first = enqueue(conn, 1, client, "s", "b", "cv.pdf", "a@b.ng", now=NOW - timedelta(hours=1))
    assert [r["id"] for r in due_for_send(conn, client, NOW + timedelta(days=1))] == [first, second]


def test_enqueue_marks_the_job_queued_and_never_queues_a_job_twice(conn, client):
    first = _enqueue(conn, client)
    assert _enqueue(conn, client) == first
    assert conn.execute("SELECT COUNT(*) FROM outbox").fetchone()[0] == 1
    assert conn.execute("SELECT status FROM jobs WHERE id = 1").fetchone()[0] == "queued"


def test_a_rejected_job_can_be_queued_again(conn, client):
    _set_status(conn, _enqueue(conn, client), "rejected")
    assert _enqueue(conn, client) is not None
    assert conn.execute("SELECT COUNT(*) FROM outbox").fetchone()[0] == 2


def test_review_cli_approve_reject_show_and_list(tmp_path, capsys):
    path = tmp_path / "cli.db"
    c = db.connect(path)
    db.init_schema(c)
    c.execute("INSERT INTO jobs (content_hash, source, source_url, company, title, body) "
              "VALUES ('h', 's', 'u', 'Acme', 'AI Engineer', 'b')")
    c.commit()
    oid = enqueue(c, 1, _client(), "Subj line", "Body text", "cv.pdf", "a@b.ng", now=NOW)
    assert review.main(["--db", str(path)]) == 0
    assert "Subj line" in capsys.readouterr().out
    assert review.main(["--db", str(path), "--show", str(oid)]) == 0
    assert "Body text" in capsys.readouterr().out
    assert review.main(["--db", str(path), "--approve", str(oid)]) == 0
    assert c.execute("SELECT status FROM outbox").fetchone()[0] == "approved"
    assert review.main(["--db", str(path), "--reject", str(oid)]) == 0
    assert c.execute("SELECT status FROM outbox").fetchone()[0] == "rejected"
    assert review.main(["--db", str(path), "--approve", str(oid)]) == 1  # rejected cannot be approved
    assert review.main(["--db", str(path), "--approve", "999"]) == 1


def test_review_cli_cannot_touch_a_sent_item(tmp_path):
    path = tmp_path / "cli.db"
    c = db.connect(path)
    db.init_schema(c)
    c.execute("INSERT INTO jobs (content_hash, source, source_url, company, title, body) "
              "VALUES ('h', 's', 'u', 'Acme', 'AI Engineer', 'b')")
    oid = enqueue(c, 1, _client(), "s", "b", "cv.pdf", "a@b.ng", now=NOW)
    _set_status(c, oid, "sent")
    assert review.main(["--db", str(path), "--reject", str(oid)]) == 1
    assert review.main(["--db", str(path), "--approve", str(oid)]) == 1
    assert c.execute("SELECT status FROM outbox").fetchone()[0] == "sent"
