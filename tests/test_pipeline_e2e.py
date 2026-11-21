"""End to end: one fake job travels harvest -> contacts -> gate -> score -> prepare -> send.

Everything outside the machine is faked (job source, DNS, both model providers, Gmail); every stage
in between is the real code, so this proves the stages agree on the database contract."""
import base64
import copy
import email
import json
from dataclasses import asdict
from datetime import datetime, timedelta, timezone
from email import policy

import pytest

from tools import db, llm, normalize, run_pipeline
from tools.models import ClientConfig, JobPosting, MasterProfile

NOW = datetime(2026, 3, 2, 9, 0, tzinfo=timezone.utc)
LATER = NOW + timedelta(hours=4)  # past the 3 hour review window


@pytest.fixture(autouse=True)
def _offline(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "test-key-not-real")
    monkeypatch.setenv("GROQ_API_KEY", "test-key-not-real")
    monkeypatch.setattr(llm, "_sleep", lambda s: None)


@pytest.fixture
def client():
    return ClientConfig(
        name="ada", email="ada@example.com", titles=["AI Engineer"], skills=["python"],
        salary_floor_ngn_monthly=200_000, locations=["Nigeria", "Remote"], work_auth=["Nigeria"],
        work_modes=["remote"], blocklist=[], daily_cap=5, review_window_hours=3,
        tone="Concise, warm and professional.", requires_operator_approval=False)


@pytest.fixture
def profile():
    return MasterProfile(
        name="Ada Test", email="ada@example.com", phone="+234 800 000 0000",
        headline="AI engineer", summary="Builds LLM pipelines.",
        roles=[{"employer": "Acme Labs", "title": "ML Engineer", "start": "2021-03", "end": "2023-06",
                "bullets": ["Built a RAG search tool", "Wrote Python data pipelines"]}],
        projects=[{"name": "CV Bot", "description": "Tailors CVs", "stack": ["Python"]}],
        skills=["Python", "SQL", "LLM"],
        education=[{"degree": "BSc Computer Science", "school": "University of Aba", "year": "2018"}],
        links=["https://github.com/ada"], needs_confirmation=False)


@pytest.fixture
def conn(tmp_path):
    c = db.connect(tmp_path / "t.db")
    db.init_schema(c)
    return c


POSTING = JobPosting(
    source="jobberman", source_url="https://www.jobberman.com/listings/ai-engineer-1",
    company="Zenith Analytics", title="AI Engineer", location="Lagos",
    body=("Zenith Analytics is hiring an AI Engineer to build retrieval pipelines in Python. "
          "Apply by sending your CV to careers@zenithanalytics.ng"),
    salary_text="N600,000 - N900,000 per month", posted_at=NOW - timedelta(days=2),
    employer_domain=None, external_id="1")

# The contact stage renames the company from the verified address domain (zenithanalytics.ng), and
# the draft check demands the email use that name, so the fake model does too.
EMAIL_BODY = (
    "Hello,\n\nI am writing to apply for the AI Engineer role at Zenithanalytics. I build retrieval "
    "pipelines in Python and I built a RAG search tool at Acme Labs, so your work on retrieval "
    "pipelines in Python is very close to what I do well. I like turning a vague operational "
    "problem into a measured, reliable system, and I would bring that habit to your team. "
    "My CV is attached for your review.\n\nBest regards,\nAda Test")


def harvester(conn):
    normalize.ingest(conn, [POSTING])
    return [POSTING]


def make_transport(profile, calls):
    def transport(url, headers, payload, timeout):
        calls.append(url)
        if "groq" in url:
            prompt = payload["messages"][0]["content"]
            line = prompt.split("JOBS_JSON:\n", 1)[1].split("\n", 1)[0]
            ids = [j["job_id"] for j in json.loads(line)]
            content = json.dumps({"scores": [{"job_id": i, "score": 85, "rationale": "Strong fit."}
                                             for i in ids]})
            return 200, {"choices": [{"message": {"content": content}}], "usage": {}}, {}
        prompt = payload["contents"][0]["parts"][0]["text"]
        if "Write a short application email" in prompt:
            text = json.dumps({"subject": "Application: AI Engineer", "body": EMAIL_BODY})
        else:
            cv = copy.deepcopy(asdict(profile))
            cv["skills"].reverse()
            text = json.dumps(cv)
        return 200, {"candidates": [{"content": {"parts": [{"text": text}]}}]}, {}
    return transport


class FakeGmail:
    def __init__(self):
        self.sent, self._raw = [], None

    def users(self):
        return self

    def messages(self):
        return self

    def send(self, userId, body):
        self._raw = body["raw"]
        return self

    def execute(self):
        msg = email.message_from_bytes(base64.urlsafe_b64decode(self._raw), policy=policy.default)
        self.sent.append({"to": msg["To"], "from": msg["From"], "subject": msg["Subject"],
                          "attachments": [p.get_filename() for p in msg.iter_attachments()]})
        return {"id": "m1"}


def go(conn, client, profile, tmp_path, calls, gmail, now, **kw):
    return run_pipeline.run(conn, client, profile, harvesters=[("fake", harvester)],
                            resolver=lambda domain: True, transport=make_transport(profile, calls),
                            service=gmail, now=now, out_dir=tmp_path / "cvs", **kw)


def test_one_job_goes_from_harvest_to_a_sent_email(conn, client, profile, tmp_path):
    calls, gmail = [], FakeGmail()

    first = go(conn, client, profile, tmp_path, calls, gmail, NOW)
    assert first["harvest"] == {"fake": 1}
    assert first["contacts"]["verified"] == 1
    assert first["gate"]["email_eligible"] == 1
    assert first["score"]["scored"] == 1
    assert first["prepare"]["queued"] == 1
    assert first["send"]["sent"] == 0  # still inside the review window
    assert gmail.sent == []
    row = conn.execute("SELECT * FROM outbox").fetchone()
    assert row["status"] == "queued" and row["to_email"] == "careers@zenithanalytics.ng"
    assert (tmp_path / "cvs" / "ada_1.pdf").read_bytes().startswith(b"%PDF")

    second = go(conn, client, profile, tmp_path, calls, gmail, LATER, harvest=False)
    assert second["send"]["sent"] == 1 and second["send"]["refused"] is None
    assert gmail.sent == [{"to": "careers@zenithanalytics.ng", "from": "ada@example.com",
                           "subject": "Application: AI Engineer", "attachments": ["ada_1.pdf"]}]
    assert conn.execute("SELECT status FROM outbox").fetchone()[0] == "sent"
    assert conn.execute("SELECT status FROM jobs").fetchone()[0] == "sent"
    assert conn.execute("SELECT COUNT(*) FROM company_cooldowns").fetchone()[0] == 1
    assert run_pipeline._exit_code(second) == 0


def test_rerunning_never_sends_or_queues_the_same_job_twice(conn, client, profile, tmp_path):
    calls, gmail = [], FakeGmail()
    go(conn, client, profile, tmp_path, calls, gmail, NOW)
    go(conn, client, profile, tmp_path, calls, gmail, LATER)
    again = go(conn, client, profile, tmp_path, calls, gmail, LATER + timedelta(days=1))
    assert len(gmail.sent) == 1
    assert again["send"]["sent"] == 0 and again["prepare"]["queued"] == 0
    assert conn.execute("SELECT COUNT(*) FROM outbox").fetchone()[0] == 1
    assert conn.execute("SELECT COUNT(*) FROM jobs").fetchone()[0] == 1


def test_an_unconfirmed_profile_spends_no_model_request_and_sends_nothing(conn, client, profile, tmp_path):
    profile.needs_confirmation = True
    calls, gmail = [], FakeGmail()
    res = go(conn, client, profile, tmp_path, calls, gmail, LATER)
    assert res["prepare"]["refused"] and res["send"]["refused"]
    assert gmail.sent == [] and conn.execute("SELECT COUNT(*) FROM outbox").fetchone()[0] == 0
    assert not any("generativelanguage" in u for u in calls)  # tailor/draft never called


def test_no_send_stops_after_queueing(conn, client, profile, tmp_path):
    calls, gmail = [], FakeGmail()
    res = go(conn, client, profile, tmp_path, calls, gmail, LATER, send=False)
    assert "send" not in res and res["prepare"]["queued"] == 1 and gmail.sent == []


def test_a_dead_source_does_not_stop_the_others_or_the_stages(conn, client, profile, tmp_path):
    def broken(conn):
        raise RuntimeError("site down")
    calls, gmail = [], FakeGmail()
    res = run_pipeline.run(conn, client, profile, harvesters=[("dead", broken), ("fake", harvester)],
                           resolver=lambda d: True, transport=make_transport(profile, calls),
                           service=gmail, now=NOW, out_dir=tmp_path / "cvs")
    assert res["harvest"] == {"dead": 0, "fake": 1} and res["prepare"]["queued"] == 1


def test_a_failing_stage_is_reported_and_later_stages_still_run(conn, client, profile, tmp_path, monkeypatch):
    monkeypatch.setattr(run_pipeline.gate_jobs, "run", lambda *a, **k: 1 / 0)
    res = go(conn, client, profile, tmp_path, [], FakeGmail(), NOW)
    assert "ZeroDivisionError" in res["gate"]["error"] and "scored" in res["score"]
    assert run_pipeline._exit_code(res) == 1


def test_needing_gmail_auth_gives_exit_code_2():
    assert run_pipeline._exit_code({"send": {"refused": "Google login expired or missing (x)"}}) == 2


def test_stage_numbers_are_recorded_as_run_metrics(conn, client, profile, tmp_path):
    go(conn, client, profile, tmp_path, [], FakeGmail(), NOW)
    metrics = {(r["stage"], r["metric"]): r["value"] for r in conn.execute("SELECT * FROM run_metrics")}
    assert metrics[("prepare", "queued")] == 1 and metrics[("contacts", "verified")] == 1
