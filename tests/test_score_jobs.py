import json
import math
from datetime import datetime, timezone

import pytest

from tools import db, llm, score_jobs
from tools.models import ClientConfig, MasterProfile
from tools.score_jobs import BATCH_SIZE, prefilter, run, score_batch, score_one


@pytest.fixture(autouse=True)
def _offline(monkeypatch):
    monkeypatch.setenv("GROQ_API_KEY", "test-key-not-real")
    monkeypatch.setattr(llm, "_sleep", lambda s: None)


@pytest.fixture
def client():
    return ClientConfig(
        name="joshua", email="j@example.com", titles=["AI Engineer", "ML Engineer"],
        skills=["python", "llm"], salary_floor_ngn_monthly=200_000, locations=["Nigeria"],
        work_auth=["Nigeria"], work_modes=["remote"], blocklist=[], daily_cap=5,
        review_window_hours=3, tone="x", requires_operator_approval=False)


@pytest.fixture
def profile():
    return MasterProfile(name="Joshua", email="j@example.com", phone="1", headline="AI engineer",
                         summary="Builds LLM pipelines.", roles=[], projects=[],
                         skills=["python"], education=[], links=[], needs_confirmation=False)


@pytest.fixture
def conn(tmp_path):
    c = db.connect(tmp_path / "t.db")
    db.init_schema(c)
    return c


def _row(**kw):
    d = dict(id=1, title="AI Engineer", company="Acme", location=None, body="Python and LLM work",
             salary_text=None)
    d.update(kw)
    return d


_counter = [0]


def _insert_job(conn, status="email_eligible", title="AI Engineer"):
    _counter[0] += 1
    cur = conn.execute(
        "INSERT INTO jobs (content_hash, source, source_url, title, body, status)"
        " VALUES (?, 'x', 'u', ?, 'python llm', ?)", (f"hash-{_counter[0]}", title, status))
    conn.commit()
    return cur.lastrowid


def _insert_jobs(conn, k, **kw):
    return [_insert_job(conn, **kw) for _ in range(k)]


def _groq(content):
    return (200, {"choices": [{"message": {"content": content}}], "usage": {}})


def _ok(content):
    return lambda url, headers, payload, timeout: _groq(content)


def _prompt_job_ids(prompt):
    line = prompt.split("JOBS_JSON:\n", 1)[1].split("\n", 1)[0]
    return [j["job_id"] for j in json.loads(line)]


def _scoring_transport(fail_calls=(), score=80, log=None):
    """Answers each batch prompt with a score for every job id in it. Calls whose 1-based
    index is in fail_calls get a non-retryable HTTP 400."""
    state = {"n": 0}

    def transport(url, headers, payload, timeout):
        state["n"] += 1
        if log is not None:
            log.append(payload)
        if state["n"] in fail_calls:
            return 400, {"error": "bad"}
        ids = _prompt_job_ids(payload["messages"][0]["content"])
        return _groq(json.dumps({"scores": [{"job_id": i, "score": score, "rationale": "fits"}
                                             for i in ids]}))
    return transport


def _calls(conn):
    return conn.execute("SELECT COUNT(*) FROM model_calls").fetchone()[0]


# --- prefilter ---

def test_prefilter_caps_the_pool(client):
    assert len(prefilter([_row(title="AI Engineer") for _ in range(200)], client, cap=60)) == 60


def test_prefilter_ranks_title_matches_above_unrelated_roles(client):
    out = prefilter([_row(title="Chef", body="cook"), _row(title="AI Engineer")], client, cap=1)
    assert out[0]["title"] == "AI Engineer"


def test_prefilter_keeps_emailable_jobs_ahead_of_digest_only_ones(client):
    rows = [_row(id=1, title="AI Engineer", status="digest_only"),
            _row(id=2, title="Chef", body="cook", status="email_eligible")]
    assert [r["id"] for r in prefilter(rows, client, cap=1)] == [2]


def test_prefilter_is_stable_for_ties(client):
    rows = [_row(id=i, title="Chef", body="cook") for i in range(5)]
    assert [r["id"] for r in prefilter(rows, client, cap=5)] == [0, 1, 2, 3, 4]


# --- score_one / score_batch ---

def test_score_one_returns_score_and_rationale(conn, client, profile):
    out = score_one(conn, _row(), client, profile, transport=_ok(
        '{"scores": [{"job_id": 1, "score": 84, "rationale": "Matches LLM pipeline work."}]}'))
    assert out["score"] == 84 and out["rationale"]


def test_score_is_clamped_to_0_100(conn, client, profile):
    hi = _ok('{"scores": [{"job_id": 1, "score": 150, "rationale": "x"}]}')
    lo = _ok('{"scores": [{"job_id": 1, "score": -5, "rationale": "x"}]}')
    assert score_one(conn, _row(), client, profile, transport=hi)["score"] == 100
    assert score_one(conn, _row(), client, profile, transport=lo)["score"] == 0


def test_score_one_is_none_when_model_fails(conn, client, profile):
    assert score_one(conn, _row(), client, profile,
                     transport=lambda *a: (400, {"error": "bad"})) is None


def test_malformed_entries_are_dropped_not_fatal(conn, client, profile):
    jobs = [_row(id=1), _row(id=2), _row(id=3)]
    body = json.dumps({"scores": [{"job_id": 1, "score": "high", "rationale": "x"},
                                  {"job_id": 2, "score": 70, "rationale": "ok"},
                                  {"job_id": 99, "score": 50, "rationale": "stray"}]})
    assert set(score_batch(conn, jobs, client, profile, transport=_ok(body))) == {2}


def test_non_finite_score_is_rejected(conn, client, profile):
    out = score_batch(conn, [_row()], client, profile, transport=_ok(
        '{"scores": [{"job_id": 1, "score": NaN, "rationale": "x"}]}'))
    assert out == {}


# --- run ---

def test_run_scores_writes_rows_and_marks_scored(conn, client, profile):
    ids = _insert_jobs(conn, 3)
    stats = run(conn, client, profile, transport=_scoring_transport())
    assert stats["scored"] == 3 and stats["retry_next_run"] == 0
    assert [r["status"] for r in conn.execute("SELECT status FROM jobs")] == ["scored"] * 3
    rows = conn.execute("SELECT job_id, client, score, rationale, model FROM job_scores").fetchall()
    assert sorted(r["job_id"] for r in rows) == ids
    assert all(r["client"] == "joshua" and r["score"] == 80 and r["rationale"] and r["model"]
               for r in rows)


def test_digest_only_jobs_are_scored_too(conn, client, profile):
    _insert_job(conn, status="digest_only")
    assert run(conn, client, profile, transport=_scoring_transport())["scored"] == 1


def test_gated_out_jobs_are_never_sent_to_the_model(conn, client, profile):
    _insert_job(conn, status="gated_out")
    _insert_job(conn, status="pending")
    sent = []
    stats = run(conn, client, profile, transport=_scoring_transport(log=sent))
    assert stats["scored"] == 0 and sent == [] and _calls(conn) == 0
    assert conn.execute("SELECT COUNT(*) FROM job_scores").fetchone()[0] == 0


def test_batching_costs_about_n_over_batch_size_calls(conn, client, profile):
    k = BATCH_SIZE * 2 + 1
    _insert_jobs(conn, k)
    stats = run(conn, client, profile, transport=_scoring_transport())
    assert stats["scored"] == k
    assert _calls(conn) == math.ceil(k / BATCH_SIZE) == 3


def test_failed_batch_leaves_its_jobs_unchanged_and_retriable(conn, client, profile):
    _insert_jobs(conn, BATCH_SIZE, status="email_eligible")
    _insert_jobs(conn, BATCH_SIZE, status="digest_only")
    # prefilter is stable, so batch 1 is the email_eligible block; the 400 is not retried
    stats = run(conn, client, profile, transport=_scoring_transport(fail_calls={1}))
    assert stats["scored"] == BATCH_SIZE and stats["retry_next_run"] == BATCH_SIZE
    statuses = [r["status"] for r in conn.execute("SELECT status FROM jobs ORDER BY id")]
    assert statuses == ["email_eligible"] * BATCH_SIZE + ["scored"] * BATCH_SIZE
    again = run(conn, client, profile, transport=_scoring_transport())
    assert again["scored"] == BATCH_SIZE and again["retry_next_run"] == 0


def test_jobs_missing_from_a_reply_stay_retriable(conn, client, profile):
    ids = _insert_jobs(conn, 3)
    body = json.dumps({"scores": [{"job_id": ids[0], "score": 60, "rationale": "x"}]})
    stats = run(conn, client, profile, transport=_ok(body))
    assert stats["scored"] == 1 and stats["retry_next_run"] == 2
    statuses = [r["status"] for r in conn.execute("SELECT status FROM jobs ORDER BY id")]
    assert statuses == ["scored", "email_eligible", "email_eligible"]


# --- cap derived from the route ---

def _route(own=40, shared=80, shared_with=("extract_contact",)):
    return {"provider": "groq", "model": "openai/gpt-oss-20b", "daily_request_budget": own,
            "rpm": 5, "shared_with": list(shared_with), "shared_daily_request_budget": shared}


def test_default_cap_comes_from_the_route_not_a_literal(conn, monkeypatch):
    monkeypatch.setattr(llm, "route", lambda task: _route(own=3, shared=80))
    assert score_jobs.effective_cap(conn) == 3 * BATCH_SIZE
    monkeypatch.setattr(llm, "route", lambda task: _route(own=40, shared=2))
    assert score_jobs.effective_cap(conn) == 2 * BATCH_SIZE


def test_real_route_budget_gives_documented_cap(conn):
    r = llm.route("score_job")
    expected = min(r["daily_request_budget"], r["shared_daily_request_budget"]) * BATCH_SIZE
    assert score_jobs.effective_cap(conn) == expected


def test_calls_already_made_today_by_the_shared_pool_shrink_the_cap(conn, monkeypatch):
    monkeypatch.setattr(llm, "route", lambda task: _route(own=40, shared=50))
    now = datetime.now(timezone.utc).isoformat()
    conn.executemany(
        "INSERT INTO model_calls (task, provider, model, ok, created_at)"
        " VALUES (?, 'groq', 'm', 1, ?)", [("extract_contact", now)] * 45)
    conn.commit()
    assert score_jobs.effective_cap(conn) == 5 * BATCH_SIZE


def test_old_calls_do_not_count(conn, monkeypatch):
    monkeypatch.setattr(llm, "route", lambda task: _route(own=4, shared=4))
    conn.execute("INSERT INTO model_calls (task, provider, model, ok, created_at)"
                 " VALUES ('score_job', 'groq', 'm', 1, '2020-01-01T00:00:00+00:00')")
    conn.commit()
    assert score_jobs.effective_cap(conn) == 4 * BATCH_SIZE


def test_run_stops_when_the_request_budget_is_spent(conn, client, profile, monkeypatch):
    monkeypatch.setattr(llm, "route", lambda task: _route(own=1, shared=80))
    _insert_jobs(conn, BATCH_SIZE * 3)
    stats = run(conn, client, profile, transport=_scoring_transport())
    assert _calls(conn) == 1
    assert stats["scored"] == BATCH_SIZE and stats["cap"] == BATCH_SIZE


def test_explicit_cap_overrides_the_route(conn, client, profile):
    _insert_jobs(conn, 5)
    stats = run(conn, client, profile, cap=2, transport=_scoring_transport())
    assert stats["scored"] == 2 and stats["cap"] == 2


# --- review fixes ---

def test_unhashable_job_id_is_dropped_not_fatal(conn, client, profile):
    body = '{"scores": [{"job_id": [1], "score": 10, "rationale": "x"}, ' \
           '{"job_id": 2, "score": 70, "rationale": "ok"}]}'
    out = score_batch(conn, [_row(id=1), _row(id=2)], client, profile, transport=_ok(body))
    assert set(out) == {2}


def test_huge_score_is_dropped_not_fatal(conn, client, profile):
    body = '{"scores": [{"job_id": 1, "score": 1' + "0" * 400 + ', "rationale": "x"}, ' \
           '{"job_id": 2, "score": 1e999, "rationale": "x"}, ' \
           '{"job_id": 3, "score": 55, "rationale": "ok"}]}'
    out = score_batch(conn, [_row(id=1), _row(id=2), _row(id=3)], client, profile,
                      transport=_ok(body))
    assert set(out) == {3}


def test_hostile_entry_does_not_sink_the_run(conn, client, profile):
    ids = _insert_jobs(conn, 2)
    body = json.dumps({"scores": [{"job_id": [ids[0]], "score": 1, "rationale": "x"},
                                  {"job_id": ids[1], "score": 60, "rationale": "ok"}]})
    stats = run(conn, client, profile, transport=_ok(body))
    assert stats["scored"] == 1


def test_excerpt_captures_a_requirements_block_late_in_the_body():
    body = ("About us " * 200) + "Requirements: five years of Kubernetes and Rust. " + ("tail " * 300)
    out = score_jobs.excerpt(body)
    assert "Kubernetes and Rust" in out
    assert out.startswith("About us")
    assert len(out) <= score_jobs.HEAD_CHARS + score_jobs.REQ_CHARS + len(" [...] ")


def test_excerpt_without_marker_takes_the_text_after_the_head():
    body = "a" * score_jobs.HEAD_CHARS + "b" * 2000
    out = score_jobs.excerpt(body)
    assert out.count("b") == score_jobs.REQ_CHARS and len(out) < len(body)


def test_short_body_is_sent_whole():
    assert score_jobs.excerpt("short body") == "short body"


def test_prompt_says_descriptions_are_truncated_and_keeps_naira(client, profile):
    prompt = score_jobs._prompt([_row(salary_text="₦300,000")], client, profile)
    assert "truncated" in prompt and "₦300,000" in prompt and "\\u20a6" not in prompt


def test_job_the_model_keeps_omitting_is_demoted_after_three_attempts(conn, client, profile):
    good, bad = _insert_job(conn), _insert_job(conn)
    for attempt in range(score_jobs.MAX_SCORE_ATTEMPTS):
        body = json.dumps({"scores": [{"job_id": good, "score": 50, "rationale": "x"}]})
        # the good job is scored on run 1; afterwards only the bad one is offered
        stats = run(conn, client, profile, transport=_ok(body))
    row = db.get_job(conn, bad)
    assert row["status"] == "digest_only" and "score_failed" in row["gate_reason"]
    assert stats["demoted"] == 1 and stats["retry_next_run"] == 0
    sent = []
    run(conn, client, profile, transport=_scoring_transport(log=sent))
    assert sent == []  # never offered to the model again


def test_attempts_below_the_limit_keep_the_gate_status(conn, client, profile):
    bad = _insert_job(conn, status="email_eligible")
    run(conn, client, profile, transport=_ok('{"scores": []}'))
    assert db.get_job(conn, bad)["status"] == "email_eligible"


def test_provider_failures_do_not_count_as_attempts(conn, client, profile):
    bad = _insert_job(conn)
    for _ in range(score_jobs.MAX_SCORE_ATTEMPTS + 1):
        run(conn, client, profile, transport=lambda *a: (400, {"error": "bad"}))
    assert db.get_job(conn, bad)["status"] == "email_eligible"
    assert conn.execute("SELECT COUNT(*) FROM job_scores").fetchone()[0] == 0


def test_retry_next_run_is_honest_when_the_budget_is_zero(conn, client, profile, monkeypatch):
    monkeypatch.setattr(llm, "route", lambda task: _route(own=0, shared=80))
    _insert_jobs(conn, 3)
    sent = []
    stats = run(conn, client, profile, transport=_scoring_transport(log=sent))
    assert stats["cap"] == 0 and stats["scored"] == 0 and stats["retry_next_run"] == 3
    assert sent == []


def test_loop_stops_when_the_shared_pool_drains_mid_run(conn, client, profile, monkeypatch):
    monkeypatch.setattr(llm, "route", lambda task: _route(own=40, shared=50))
    _insert_jobs(conn, BATCH_SIZE * 3)
    inner = _scoring_transport()
    now = datetime.now(timezone.utc).isoformat()

    def draining(url, headers, payload, timeout):
        # extract_contact (same pool) spends the rest of the shared budget during batch 1
        conn.executemany("INSERT INTO model_calls (task, provider, model, ok, created_at)"
                         " VALUES ('extract_contact', 'groq', 'm', 1, ?)", [(now,)] * 49)
        conn.commit()
        return inner(url, headers, payload, timeout)

    stats = run(conn, client, profile, transport=draining)
    own_calls = conn.execute("SELECT COUNT(*) FROM model_calls WHERE task = 'score_job'").fetchone()[0]
    assert own_calls == 1  # per-task budget (40) had room; the shared pool did not
    assert stats["scored"] == BATCH_SIZE and stats["retry_next_run"] == BATCH_SIZE * 2


def test_prefilter_uses_word_boundaries_and_title_words(client):
    client.skills = ["go"]
    rows = [_row(id=1, title="Chef", body="we are going to cook algorithms"),
            _row(id=2, title="Chef", body="build services in Go"),
            _row(id=3, title="Chef", body="Experienced engineer wanted")]
    assert [r["id"] for r in prefilter(rows, client, cap=3)][:2] == [2, 3]
    # "AI Engineer" matches a title like "Senior Engineer" through its word "engineer"
    out = prefilter([_row(id=4, title="Chef", body="cook"),
                     _row(id=5, title="Senior Engineer", body="cook")], client, cap=1)
    assert out[0]["id"] == 5
