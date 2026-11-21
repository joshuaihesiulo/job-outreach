import base64
import email
import socket
from datetime import datetime, timedelta, timezone
from email import policy

import httplib2
import pytest
from googleapiclient.errors import HttpError

from tools import db, send_queued
from tools.draft_email import check
from tools.extract_contact import cooldown_key
from tools.models import ClientConfig, MasterProfile
from tools.queue_review import enqueue
from tools.send_queued import run

NOW = datetime(2026, 1, 5, 9, 0, tzinfo=timezone.utc)
LATER = NOW + timedelta(hours=4)
LATER2 = NOW + timedelta(hours=8)


def _body(company="Acme", extra=""):
    return (f"Hello,\n\nI am writing to apply for the AI Engineer role at {company}. I build retrieval "
            "pipelines in Python, own the evaluation of model answers, and ship small services that "
            "other people depend on every day. I enjoy turning a vague operational problem into a "
            "measured, reliable system, and I would like to bring that habit to your team and learn "
            f"from the people already there. My CV is attached for your review.{extra}\n\n"
            "Best regards,\nAda Test")


@pytest.fixture
def client():
    return ClientConfig(name="ada", email="ada@example.com", titles=[], skills=[],
                        salary_floor_ngn_monthly=0, locations=[], work_auth=[], work_modes=[],
                        blocklist=[], daily_cap=5, review_window_hours=3, tone="Concise.",
                        requires_operator_approval=False)


@pytest.fixture
def profile():
    return MasterProfile(name="Ada Test", email="ada@example.com", phone="+234 800 000 0000",
                         headline="AI engineer", summary="Builds pipelines.",
                         roles=[], projects=[], skills=["Python"], education=[],
                         links=["https://github.com/ada"], needs_confirmation=False)


@pytest.fixture
def conn(tmp_path):
    c = db.connect(tmp_path / "t.db")
    db.init_schema(c)
    return c


@pytest.fixture
def cv(tmp_path):
    p = tmp_path / "cv.pdf"
    p.write_bytes(b"%PDF-1.4\n% fake cv for tests\n")
    return p


class FakeGmail:
    """Stands in for the Gmail API client; records what would have been sent."""

    def __init__(self, fail_on=(), exc=None, conn=None):
        self.fail_on, self.exc, self.conn = set(fail_on), exc, conn
        self.calls = 0
        self.sent = []
        self.scopes_seen = []
        self.status_during_send = []
        self._raw = None

    def users(self):
        return self

    def messages(self):
        return self

    def send(self, userId, body):
        assert userId == "me"
        self._raw = body["raw"]
        return self

    def execute(self):
        index = self.calls
        self.calls += 1
        if self.conn is not None:
            self.status_during_send.append(
                [r[0] for r in self.conn.execute("SELECT status FROM outbox ORDER BY id")])
        if index in self.fail_on:
            raise self.exc or HttpError(httplib2.Response({"status": 500}), b"boom")
        msg = email.message_from_bytes(base64.urlsafe_b64decode(self._raw), policy=policy.default)
        self.sent.append({"to": msg["To"], "from": msg["From"], "subject": msg["Subject"],
                          "body": msg.get_body(("plain",)).get_content(),
                          "attachments": [p.get_filename() for p in msg.iter_attachments()],
                          "types": [p.get_content_type() for p in msg.iter_attachments()]})
        return {"id": f"m{index}"}


def _enqueue_due(conn, client, n, company=None, cv_path=None, body=None, address=None, start=1):
    """n queued outbox rows, each for its own job, old enough to be due at LATER."""
    ids = []
    for i in range(start, start + n):
        name = company or f"Company{i}"
        conn.execute("INSERT INTO jobs (content_hash, source, source_url, company, title, body) "
                     "VALUES (?, 's', 'https://x.example/p', ?, 'AI Engineer', 'posting')", (f"h{i}", name))
        job_id = conn.execute("SELECT id FROM jobs WHERE content_hash = ?", (f"h{i}",)).fetchone()[0]
        conn.commit()
        ids.append(enqueue(conn, job_id, client, "Application: AI Engineer",
                           body or _body(name), cv_path, address or f"hr{i}@company{i}.ng", now=NOW))
    return ids


def _statuses(conn):
    return [r[0] for r in conn.execute("SELECT status FROM outbox ORDER BY id")]


# --- the brief's cases -----------------------------------------------------------------------

def test_sends_at_most_the_daily_cap(conn, client, profile, cv):
    _enqueue_due(conn, client, 9, cv_path=str(cv))
    svc = FakeGmail()
    assert run(conn, client, now=LATER, service=svc, profile=profile)["sent"] == 5
    assert len(svc.sent) == 5
    assert _statuses(conn).count("queued") == 4


def test_sends_only_what_qualifies_when_fewer_than_cap(conn, client, profile, cv):
    _enqueue_due(conn, client, 2, cv_path=str(cv))
    svc = FakeGmail()
    assert run(conn, client, now=LATER, service=svc, profile=profile)["sent"] == 2
    assert len(svc.sent) == 2


def test_successful_send_writes_a_company_cooldown_keyed_by_cooldown_key(conn, client, profile, cv):
    (oid,) = _enqueue_due(conn, client, 1, company="Acme", cv_path=str(cv))
    job_id = conn.execute("SELECT job_id FROM outbox WHERE id = ?", (oid,)).fetchone()[0]
    conn.execute("INSERT INTO contacts (job_id, address, confidence) VALUES (?, 'hr@careers.acme.ng', "
                 "'verified')", (job_id,))
    conn.commit()
    key = cooldown_key(conn, job_id)
    assert key == "acme.ng"  # opaque key: a registrable domain here, not the company name "Acme"
    run(conn, client, now=LATER, service=FakeGmail(), profile=profile)
    row = conn.execute("SELECT client, company, last_sent_at FROM company_cooldowns").fetchone()
    assert row["client"] == client.name and row["company"] == key
    assert datetime.fromisoformat(row["last_sent_at"]) == LATER


def test_cooldown_falls_back_to_the_company_name_key(conn, client, profile, cv):
    _enqueue_due(conn, client, 1, company="Acme", cv_path=str(cv))
    run(conn, client, now=LATER, service=FakeGmail(), profile=profile)
    assert conn.execute("SELECT company FROM company_cooldowns").fetchone()[0] == "acme"


def test_failed_send_is_marked_and_does_not_consume_the_cap(conn, client, profile, cv):
    _enqueue_due(conn, client, 7, cv_path=str(cv))
    stats = run(conn, client, now=LATER, service=FakeGmail(fail_on={2}), profile=profile)
    assert stats["sent"] == 5 and stats["failed"] == 1
    row = conn.execute("SELECT status, error FROM outbox WHERE status = 'send_failed'").fetchone()
    assert row["error"]
    assert conn.execute("SELECT status FROM jobs WHERE id = 3").fetchone()[0] == "send_failed"


def test_failed_send_is_retried_on_the_next_run(conn, client, profile, cv):
    _enqueue_due(conn, client, 1, cv_path=str(cv))
    run(conn, client, now=LATER, service=FakeGmail(fail_on={0}), profile=profile)
    assert _statuses(conn) == ["send_failed"]
    assert run(conn, client, now=LATER2, service=FakeGmail(), profile=profile)["sent"] == 1
    assert _statuses(conn) == ["sent"]
    assert conn.execute("SELECT error FROM outbox").fetchone()[0] is None


def test_a_sent_item_is_never_sent_twice(conn, client, profile, cv):
    _enqueue_due(conn, client, 1, cv_path=str(cv))
    first = FakeGmail()
    run(conn, client, now=LATER, service=first, profile=profile)
    second = FakeGmail()
    assert run(conn, client, now=LATER2, service=second, profile=profile)["sent"] == 0
    assert first.calls == 1 and second.calls == 0


def test_message_attaches_the_cv_pdf(conn, client, profile, cv):
    _enqueue_due(conn, client, 1, cv_path=str(cv), address="jobs@acme.ng")
    svc = FakeGmail()
    run(conn, client, now=LATER, service=svc, profile=profile)
    msg = svc.sent[0]
    assert msg["attachments"] == ["cv.pdf"] and msg["types"] == ["application/pdf"]
    assert msg["to"] == "jobs@acme.ng" and msg["from"] == client.email
    assert msg["subject"] == "Application: AI Engineer"
    assert "I am writing to apply" in msg["body"]


def test_only_the_gmail_send_scope_is_requested():
    assert send_queued.SCOPES == ["https://www.googleapis.com/auth/gmail.send"]


# --- controller rulings ----------------------------------------------------------------------

def test_nothing_sends_while_the_profile_needs_confirmation(conn, client, profile, cv, monkeypatch):
    _enqueue_due(conn, client, 3, cv_path=str(cv))
    profile.needs_confirmation = True
    svc = FakeGmail()
    stats = run(conn, client, now=LATER, service=svc, profile=profile)
    assert stats["sent"] == 0 and svc.calls == 0
    assert "needs_confirmation" in stats["refused"]
    assert _statuses(conn) == ["queued"] * 3
    assert conn.execute("SELECT COUNT(*) FROM company_cooldowns").fetchone()[0] == 0

    # the refusal comes before any Gmail login, even when no service was injected
    def no_login():
        raise AssertionError("must not authorise Gmail while refusing")
    monkeypatch.setattr(send_queued, "gmail_service", no_login)
    assert run(conn, client, now=LATER, profile=profile)["sent"] == 0

    profile.needs_confirmation = False
    assert run(conn, client, now=LATER, service=svc, profile=profile)["sent"] == 3
    assert stats["refused"] and run(conn, client, now=LATER2, service=svc, profile=profile)["refused"] is None


def test_unreadable_profile_refuses_to_send(conn, client, cv, tmp_path, monkeypatch):
    _enqueue_due(conn, client, 1, cv_path=str(cv))
    monkeypatch.setattr(send_queued, "ROOT", tmp_path)  # no profiles/ada.json there
    svc = FakeGmail()
    stats = run(conn, client, now=LATER, service=svc)
    assert stats["sent"] == 0 and svc.calls == 0 and stats["refused"]


def test_default_profile_is_loaded_from_profiles_dir(conn, client, cv, tmp_path, monkeypatch):
    (tmp_path / "profiles").mkdir()
    (tmp_path / "profiles" / "ada.json").write_text(
        '{"name": "Ada Test", "email": "a@b.c", "phone": "1", "headline": "h", "summary": "s", '
        '"roles": [], "projects": [], "skills": [], "education": [], "links": [], '
        '"needs_confirmation": true}', encoding="utf-8")
    _enqueue_due(conn, client, 1, cv_path=str(cv))
    monkeypatch.setattr(send_queued, "ROOT", tmp_path)
    assert run(conn, client, now=LATER, service=FakeGmail())["refused"]


def test_the_cap_counts_only_successful_sends_across_failures(conn, client, profile, cv):
    _enqueue_due(conn, client, 8, cv_path=str(cv))
    svc = FakeGmail(fail_on={0, 1, 2})
    stats = run(conn, client, now=LATER, service=svc, profile=profile)
    assert stats["sent"] == 5 and stats["failed"] == 3 and svc.calls == 8
    assert _statuses(conn).count("sent") == 5 and _statuses(conn).count("send_failed") == 3


def test_a_draft_that_fails_the_recheck_is_held_not_sent(conn, client, profile, cv):
    _enqueue_due(conn, client, 1, company="Acme", cv_path=str(cv), body=_body(extra=" See [LINK] for more."))
    _enqueue_due(conn, client, 1, cv_path=str(cv), start=2)
    svc = FakeGmail()
    stats = run(conn, client, now=LATER, service=svc, profile=profile)
    assert stats["sent"] == 1 and stats["held"] == 1
    row = conn.execute("SELECT status, error FROM outbox WHERE id = 1").fetchone()
    assert row["status"] == "held" and "placeholder" in row["error"]
    assert svc.sent[0]["to"] == "hr2@company2.ng"
    # a held item is never picked up again
    assert run(conn, client, now=LATER2, service=FakeGmail(), profile=profile)["sent"] == 0


def test_recheck_uses_the_profile_so_the_clients_own_link_is_allowed(conn, client, profile, cv):
    _enqueue_due(conn, client, 1, company="Acme", cv_path=str(cv),
                 body=_body(extra=" My work: https://github.com/ada"))
    assert run(conn, client, now=LATER, service=FakeGmail(), profile=profile)["sent"] == 1
    other = _body(extra=" See https://evil.example/x")
    assert check({"subject": "Application: AI Engineer", "body": other},
                 {"title": "AI Engineer", "company": "Acme", "source_url": "https://x.example/p"},
                 client, profile=profile)


def test_an_approved_item_for_an_operator_approval_client_is_sent(conn, client, profile, cv):
    client.requires_operator_approval = True
    a, b = _enqueue_due(conn, client, 2, cv_path=str(cv))
    conn.execute("UPDATE outbox SET status = 'approved' WHERE id = ?", (b,))
    conn.commit()
    svc = FakeGmail()
    assert run(conn, client, now=LATER, service=svc, profile=profile)["sent"] == 1
    assert _statuses(conn) == ["queued", "sent"]


def test_row_is_claimed_as_sending_before_gmail_is_called(conn, client, profile, cv):
    _enqueue_due(conn, client, 1, cv_path=str(cv))
    svc = FakeGmail(conn=conn)
    run(conn, client, now=LATER, service=svc, profile=profile)
    assert svc.status_during_send == [["sending"]]


def test_an_item_whose_status_changed_since_selection_is_not_sent(conn, client, profile, cv, monkeypatch):
    (oid,) = _enqueue_due(conn, client, 1, cv_path=str(cv))
    real = send_queued.due_for_send

    def stale(c, cl, n):
        rows = real(c, cl, n)
        c.execute("UPDATE outbox SET status = 'rejected' WHERE id = ?", (oid,))  # reviewer rejects meanwhile
        c.commit()
        return rows
    monkeypatch.setattr(send_queued, "due_for_send", stale)
    svc = FakeGmail()
    assert run(conn, client, now=LATER, service=svc, profile=profile)["sent"] == 0
    assert svc.calls == 0 and _statuses(conn) == ["rejected"]


def test_unconfirmed_failure_is_held_never_retried(conn, client, profile, cv):
    _enqueue_due(conn, client, 1, cv_path=str(cv))
    svc = FakeGmail(fail_on={0}, exc=socket.timeout("read timed out"))
    stats = run(conn, client, now=LATER, service=svc, profile=profile)
    assert stats["sent"] == 0 and stats["held"] == 1 and _statuses(conn) == ["held"]
    assert "unconfirmed" in conn.execute("SELECT error FROM outbox").fetchone()[0]
    retry = FakeGmail()
    assert run(conn, client, now=LATER2, service=retry, profile=profile)["sent"] == 0
    assert retry.calls == 0


def test_a_missing_cv_is_a_failure_not_a_send(conn, client, profile, tmp_path):
    _enqueue_due(conn, client, 1, cv_path=str(tmp_path / "gone.pdf"))
    svc = FakeGmail()
    stats = run(conn, client, now=LATER, service=svc, profile=profile)
    assert stats["sent"] == 0 and stats["failed"] == 1 and svc.calls == 0
    assert _statuses(conn) == ["send_failed"]


def test_an_empty_cv_is_a_failure_not_a_send(conn, client, profile, tmp_path):
    empty = tmp_path / "empty.pdf"
    empty.write_bytes(b"")
    _enqueue_due(conn, client, 1, cv_path=str(empty))
    svc = FakeGmail()
    stats = run(conn, client, now=LATER, service=svc, profile=profile)
    assert stats["sent"] == 0 and stats["failed"] == 1 and svc.calls == 0
    assert _statuses(conn) == ["send_failed"]


def test_a_malformed_address_is_held(conn, client, profile, cv):
    _enqueue_due(conn, client, 1, cv_path=str(cv), address="a@b.ng, boss@evil.example")
    svc = FakeGmail()
    stats = run(conn, client, now=LATER, service=svc, profile=profile)
    assert stats["held"] == 1 and svc.calls == 0 and _statuses(conn) == ["held"]


def test_success_marks_row_and_job_sent(conn, client, profile, cv):
    _enqueue_due(conn, client, 1, cv_path=str(cv))
    run(conn, client, now=LATER, service=FakeGmail(), profile=profile)
    row = conn.execute("SELECT status, sent_at FROM outbox").fetchone()
    assert row["status"] == "sent" and datetime.fromisoformat(row["sent_at"]) == LATER
    assert conn.execute("SELECT status FROM jobs").fetchone()[0] == "sent"


def test_another_clients_queue_is_untouched(conn, client, profile, cv):
    _enqueue_due(conn, client, 1, cv_path=str(cv))
    other = ClientConfig(**{**client.__dict__, "name": "bob"})
    svc = FakeGmail()
    assert run(conn, other, now=LATER, service=svc, profile=profile)["sent"] == 0
    assert svc.calls == 0


def test_zero_cap_sends_nothing(conn, client, profile, cv):
    client.daily_cap = 0
    _enqueue_due(conn, client, 2, cv_path=str(cv))
    svc = FakeGmail()
    assert run(conn, client, now=LATER, service=svc, profile=profile)["sent"] == 0 and svc.calls == 0


def test_a_database_error_after_a_send_still_never_resends(conn, client, profile, cv, monkeypatch):
    _enqueue_due(conn, client, 1, cv_path=str(cv))

    def boom(*a, **k):
        raise RuntimeError("db write failed")
    monkeypatch.setattr(send_queued, "_record_sent", boom)
    svc = FakeGmail()
    stats = run(conn, client, now=LATER, service=svc, profile=profile)
    assert stats["sent"] == 1 and svc.calls == 1
    assert _statuses(conn) == ["sending"]  # unresolved, but excluded from every future run
    monkeypatch.undo()
    assert run(conn, client, now=LATER2, service=FakeGmail(), profile=profile)["sent"] == 0


def test_gmail_service_without_a_token_asks_for_auth_and_never_opens_a_browser(tmp_path, monkeypatch):
    monkeypatch.setattr(send_queued, "TOKEN", tmp_path / "token.json")
    with pytest.raises(send_queued.NeedsAuth):
        send_queued.gmail_service()


def test_run_reports_missing_gmail_auth_without_raising(conn, client, profile, cv, monkeypatch):
    _enqueue_due(conn, client, 1, cv_path=str(cv))

    def needs():
        raise send_queued.NeedsAuth("login needed")
    monkeypatch.setattr(send_queued, "gmail_service", needs)
    stats = run(conn, client, now=LATER, profile=profile)
    assert stats["sent"] == 0 and "login needed" in stats["refused"] and _statuses(conn) == ["queued"]
