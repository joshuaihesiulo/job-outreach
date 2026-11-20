import json

import pytest
import requests

from tools import db, llm
from tools.llm import complete, route

TASKS = ("extract_contact", "score_job", "tailor_cv", "draft_email")
SECRET = "sk-super-secret-value-123"


@pytest.fixture(autouse=True)
def _env(monkeypatch):
    """Fake keys for every provider, and no real waiting between retries."""
    for name in ("GEMINI_API_KEY", "GROQ_API_KEY", "OPENROUTER_API_KEY", "ANTHROPIC_API_KEY"):
        monkeypatch.setenv(name, SECRET)
    monkeypatch.setattr(llm, "_sleep", lambda s: None)

    def no_live_calls(*args, **kwargs):
        raise RuntimeError("test tried to make a live provider call; inject a transport")
    monkeypatch.setattr(llm, "_default_transport", no_live_calls)


def _fresh_db(tmp_path):
    conn = db.connect(tmp_path / "t.db")
    db.init_schema(conn)
    return conn


class Recorder:
    """A fake transport: replays `steps` (a response tuple or an exception) in order,
    repeating the last one."""

    def __init__(self, *steps):
        self.steps = list(steps)
        self.calls = []

    def __call__(self, url, headers, payload, timeout):
        self.calls.append({"url": url, "headers": headers, "payload": payload})
        step = self.steps.pop(0) if len(self.steps) > 1 else self.steps[0]
        if isinstance(step, Exception):
            raise step
        return step


def _gemini_body(text, usage=True):
    body = {"candidates": [{"content": {"parts": [{"text": text}]}}]}
    if usage:
        body["usageMetadata"] = {"promptTokenCount": 11, "candidatesTokenCount": 5}
    return body


def _ok(text):
    return Recorder((200, _gemini_body(text)))


def _http_error(status, body=None):
    return Recorder((status, body or {"error": {"message": "nope"}}))


def _timeout():
    return Recorder(requests.Timeout("timed out"))


def _route_to(monkeypatch, provider, model):
    monkeypatch.setattr(llm, "route", lambda task: {"provider": provider, "model": model})


def test_every_task_has_a_route():
    for task in TASKS:
        r = route(task)
        assert r["provider"] and r["model"]


def test_unknown_task_raises():
    with pytest.raises(KeyError):
        route("summarise_the_news")


def test_no_task_routes_to_a_paid_model_by_default():
    for task in TASKS:
        r = route(task)
        assert llm.is_free(r["provider"], r["model"]), f"{task} -> {r}"


def test_is_free_rejects_paid_provider_and_non_free_openrouter_model():
    assert not llm.is_free("anthropic", "claude-whatever")
    assert not llm.is_free("openrouter", "openai/gpt-4o")
    assert llm.is_free("openrouter", "meta-llama/llama-3.3-70b-instruct:free")


def test_successful_call_is_logged_with_task_and_provider(tmp_path):
    conn = _fresh_db(tmp_path)
    out = complete(conn, "tailor_cv", "hi", transport=_ok('{"score": 7}'))
    assert out["ok"] and out["data"] == {"score": 7}
    row = conn.execute("SELECT task, provider, ok FROM model_calls").fetchone()
    assert row["task"] == "tailor_cv" and row["ok"] == 1


def test_without_json_schema_plain_text_is_ok_with_no_data(tmp_path):
    conn = _fresh_db(tmp_path)
    out = complete(conn, "draft_email", "hi", transport=_ok("Dear hiring manager"))
    assert out["ok"] and out["data"] is None and out["text"] == "Dear hiring manager"


def test_json_schema_parses_text_into_data(tmp_path):
    conn = _fresh_db(tmp_path)
    out = complete(conn, "tailor_cv", "hi", json_schema={"type": "object"},
                   transport=_ok('{"score": 7}'))
    assert out["ok"] and out["data"] == {"score": 7} and out["text"] == '{"score": 7}'


def test_free_call_logs_zero_cost_and_reported_tokens(tmp_path):
    conn = _fresh_db(tmp_path)
    complete(conn, "tailor_cv", "hi", transport=_ok("hello"))
    row = conn.execute("SELECT * FROM model_calls").fetchone()
    assert row["est_cost_usd"] == 0.0
    assert (row["prompt_tokens"], row["completion_tokens"]) == (11, 5)
    assert row["model"] == route("tailor_cv")["model"] and row["created_at"]


def test_missing_usage_stores_null_tokens_but_still_zero_cost(tmp_path):
    conn = _fresh_db(tmp_path)
    t = Recorder((200, _gemini_body("hello", usage=False)))
    out = complete(conn, "tailor_cv", "hi", transport=t)
    assert out["ok"] and out["text"] == "hello"
    row = conn.execute("SELECT * FROM model_calls").fetchone()
    assert row["prompt_tokens"] is None and row["completion_tokens"] is None
    assert row["est_cost_usd"] == 0.0


@pytest.mark.parametrize("transport,retryable", [
    (_http_error(429), True), (_http_error(500), True), (_http_error(503), True),
    (_timeout(), True), (Recorder(requests.ConnectionError("down")), True),
    (_http_error(401), False), (_http_error(400), False), (_http_error(404), False),
])
def test_provider_failures_return_not_ok_instead_of_raising(tmp_path, transport, retryable):
    conn = _fresh_db(tmp_path)
    out = complete(conn, "tailor_cv", "hi", transport=transport)
    assert out["ok"] is False and out["retryable"] is retryable and out["error"]


def test_unparseable_json_is_a_non_fatal_failure(tmp_path):
    conn = _fresh_db(tmp_path)
    out = complete(conn, "tailor_cv", "hi", json_schema={"type": "object"},
                   transport=_ok("not json at all"))
    assert out["ok"] is False and out["retryable"] is True


def test_json_in_a_code_fence_is_accepted(tmp_path):
    conn = _fresh_db(tmp_path)
    out = complete(conn, "tailor_cv", "hi", json_schema={"type": "object"},
                   transport=_ok('```json\n{"score": 3}\n```'))
    assert out["ok"] and out["data"] == {"score": 3}


def test_failed_call_is_also_logged(tmp_path):
    conn = _fresh_db(tmp_path)
    complete(conn, "tailor_cv", "hi", transport=_http_error(401))
    rows = conn.execute("SELECT ok, error, est_cost_usd FROM model_calls").fetchall()
    assert len(rows) == 1 and rows[0]["ok"] == 0 and "401" in rows[0]["error"]
    assert rows[0]["est_cost_usd"] == 0.0


def test_retryable_error_is_retried_twice_with_backoff_then_gives_up(tmp_path, monkeypatch):
    conn = _fresh_db(tmp_path)
    sleeps = []
    monkeypatch.setattr(llm, "_sleep", sleeps.append)
    t = _http_error(429)
    out = complete(conn, "tailor_cv", "hi", transport=t)
    assert out["ok"] is False and out["retryable"] is True
    assert len(t.calls) == 3  # first try + at most 2 retries
    assert len(sleeps) == 2 and sleeps[0] < sleeps[1]
    # every attempt is logged
    assert conn.execute("SELECT COUNT(*) FROM model_calls WHERE ok=0").fetchone()[0] == 3


def test_retry_that_succeeds_logs_both_attempts_and_returns_ok(tmp_path):
    conn = _fresh_db(tmp_path)
    t = Recorder((500, {}), (200, _gemini_body("fine")))
    out = complete(conn, "tailor_cv", "hi", transport=t)
    assert out["ok"] and out["text"] == "fine"
    oks = [r["ok"] for r in conn.execute("SELECT ok FROM model_calls ORDER BY id")]
    assert oks == [0, 1]


def test_non_retryable_error_is_not_retried(tmp_path):
    conn = _fresh_db(tmp_path)
    t = _http_error(400)
    complete(conn, "tailor_cv", "hi", transport=t)
    assert len(t.calls) == 1


def test_bad_json_is_retried_and_can_recover(tmp_path):
    conn = _fresh_db(tmp_path)
    t = Recorder((200, _gemini_body("oops")), (200, _gemini_body('{"x": 1}')))
    out = complete(conn, "tailor_cv", "hi", json_schema={"type": "object"}, transport=t)
    assert out["ok"] and out["data"] == {"x": 1} and len(t.calls) == 2
    # the failed parse is logged as a failed attempt, not as a success
    oks = [r["ok"] for r in conn.execute("SELECT ok FROM model_calls ORDER BY id")]
    assert oks == [0, 1]


def test_missing_api_key_is_a_non_retryable_failure_and_is_logged(tmp_path, monkeypatch):
    monkeypatch.delenv("GEMINI_API_KEY")
    conn = _fresh_db(tmp_path)
    t = _ok("never used")
    out = complete(conn, "tailor_cv", "hi", transport=t)
    assert out["ok"] is False and out["retryable"] is False
    assert "GEMINI_API_KEY" in out["error"]
    assert t.calls == []  # no request made without a key
    row = conn.execute("SELECT ok, error, est_cost_usd FROM model_calls").fetchone()
    assert row["ok"] == 0 and "GEMINI_API_KEY" in row["error"] and row["est_cost_usd"] == 0.0


def test_blank_api_key_counts_as_missing(tmp_path, monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "  ")
    out = complete(_fresh_db(tmp_path), "tailor_cv", "hi", transport=_ok("x"))
    assert out["ok"] is False and out["retryable"] is False


def test_key_is_never_stored_or_returned_in_errors(tmp_path):
    conn = _fresh_db(tmp_path)
    leak = {"error": {"message": f"bad key {SECRET}; Authorization: Bearer {SECRET}"}}
    out = complete(conn, "tailor_cv", "hi", transport=_http_error(401, leak))
    stored = conn.execute("SELECT error FROM model_calls").fetchone()["error"]
    assert SECRET not in stored and SECRET not in out["error"]


def test_key_in_exception_text_is_scrubbed(tmp_path):
    conn = _fresh_db(tmp_path)
    t = Recorder(requests.ConnectionError(f"failed for https://x/?key={SECRET}"))
    out = complete(conn, "tailor_cv", "hi", transport=t)
    stored = conn.execute("SELECT error FROM model_calls").fetchone()["error"]
    assert SECRET not in stored and SECRET not in out["error"]


def test_bearer_token_that_is_not_a_known_key_is_scrubbed():
    text = llm._scrub("Authorization: Bearer abcDEF123.456-xyz rejected, key=AIzaSyFoo123")
    assert "abcDEF123" not in text and "AIzaSyFoo123" not in text


@pytest.mark.parametrize("provider,model,body,expected", [
    ("groq", "m", {"choices": [{"message": {"content": "hey"}}],
                   "usage": {"prompt_tokens": 3, "completion_tokens": 4}}, (3, 4)),
    ("openrouter", "x/y:free", {"choices": [{"message": {"content": "hey"}}]}, (None, None)),
    ("anthropic", "claude-x", {"content": [{"type": "text", "text": "hey"}],
                               "usage": {"input_tokens": 6, "output_tokens": 7}}, (6, 7)),
])
def test_each_provider_shape_is_parsed(tmp_path, monkeypatch, provider, model, body, expected):
    _route_to(monkeypatch, provider, model)
    conn = _fresh_db(tmp_path)
    out = complete(conn, "tailor_cv", "hi", transport=Recorder((200, body)))
    assert out["ok"] and out["text"] == "hey"
    row = conn.execute("SELECT prompt_tokens, completion_tokens FROM model_calls").fetchone()
    assert (row[0], row[1]) == expected


def test_paid_provider_logs_unknown_cost_not_zero(tmp_path, monkeypatch):
    _route_to(monkeypatch, "anthropic", "claude-x")
    conn = _fresh_db(tmp_path)
    body = {"content": [{"type": "text", "text": "hey"}]}
    complete(conn, "tailor_cv", "hi", transport=Recorder((200, body)))
    assert conn.execute("SELECT est_cost_usd FROM model_calls").fetchone()[0] is None


def test_api_key_goes_in_a_header_never_the_url(tmp_path):
    conn = _fresh_db(tmp_path)
    t = _ok("hi")
    complete(conn, "tailor_cv", "hi", transport=t)
    assert SECRET not in t.calls[0]["url"]
    assert SECRET in json.dumps(t.calls[0]["headers"])


def test_unknown_task_in_complete_raises_keyerror(tmp_path):
    with pytest.raises(KeyError):
        complete(_fresh_db(tmp_path), "nope", "hi", transport=_ok("x"))


def test_unexpected_response_shape_is_non_retryable_failure(tmp_path):
    conn = _fresh_db(tmp_path)
    out = complete(conn, "tailor_cv", "hi", transport=Recorder((200, {"candidates": []})))
    assert out["ok"] is False and out["retryable"] is False


def test_route_exposes_advisory_budget_and_rpm():
    for task in TASKS:
        r = route(task)
        assert isinstance(r["daily_request_budget"], int) and r["daily_request_budget"] > 0
        assert isinstance(r["rpm"], int) and r["rpm"] > 0


def test_comment_key_is_not_a_task():
    with pytest.raises(KeyError):
        route("_comment")


def test_high_volume_tasks_are_on_groq_and_gemini_budgets_are_small():
    assert route("extract_contact")["provider"] == "groq"
    assert route("score_job")["provider"] == "groq"
    for task in ("tailor_cv", "draft_email"):
        assert route(task)["provider"] == "gemini" and route(task)["daily_request_budget"] <= 20


class _smart(Recorder):
    """Answers each provider in its own response shape, with usage 11 in / 5 out."""

    def __init__(self):
        super().__init__(None)

    def __call__(self, url, headers, payload, timeout):
        self.calls.append({"url": url})
        if "generativelanguage" in url:
            return 200, _gemini_body('{"status": "ok"}')
        return 200, {"choices": [{"message": {"content": '{"status": "ok"}'}}],
                     "usage": {"prompt_tokens": 11, "completion_tokens": 5}}


def test_verify_routing_reports_each_route():
    t = _smart()
    results = llm.verify_routing(transport=t)
    assert [r["task"] for r in results] == list(TASKS)
    assert all(r["ok"] for r in results) and len(t.calls) == 4


def test_verify_routing_records_failure_status_and_scrubs_key():
    leak = {"error": {"message": f"model not found {SECRET}"}}
    results = llm.verify_routing(["score_job"], transport=_http_error(404, leak))
    assert results[0]["ok"] is False
    assert "404" in results[0]["detail"] and SECRET not in results[0]["detail"]


def test_verify_cli_prints_table_and_exits_0_when_all_pass(capsys):
    assert llm.main(["--verify"], transport=_smart()) == 0
    out = capsys.readouterr().out
    assert out.count("PASS") == 4 and "FAIL" not in out and "4/4 routes passed" in out
    assert "11/5" in out  # usage shown when reported


def test_verify_cli_exits_nonzero_and_shows_fail_row(capsys):
    assert llm.main(["--verify", "score_job"], transport=_http_error(404)) == 1
    out = capsys.readouterr().out
    assert "FAIL" in out and "HTTP 404" in out and "0/1 routes passed" in out


def test_verify_cli_without_key_fails_cleanly(capsys, monkeypatch):
    monkeypatch.delenv("GROQ_API_KEY")
    assert llm.main(["--verify", "extract_contact"], transport=_smart()) == 1
    assert "GROQ_API_KEY" in capsys.readouterr().out


def test_cli_rejects_unknown_task():
    with pytest.raises(SystemExit):
        llm.main(["--verify", "bogus"], transport=_smart())


def test_cli_without_verify_makes_no_call(capsys):
    t = _smart()
    assert llm.main([], transport=t) == 0 and t.calls == []
    assert "groq/openai/gpt-oss-20b (free)" in capsys.readouterr().out


# --- review fixes -------------------------------------------------------------------------

def test_default_transport_is_blocked_in_tests():
    with pytest.raises(RuntimeError, match="live provider call"):
        complete(None, "tailor_cv", "hi")  # no transport injected


def _groq_body(content, usage=None):
    body = {"choices": [{"message": {"content": content}}]}
    if usage:
        body["usage"] = usage
    return body


@pytest.mark.parametrize("content", [None, "", "   "])
def test_null_or_empty_content_is_non_retryable_failure_not_a_raise(tmp_path, monkeypatch, content):
    _route_to(monkeypatch, "groq", "openai/gpt-oss-20b")
    conn = _fresh_db(tmp_path)
    t = Recorder((200, _groq_body(content, {"prompt_tokens": 9, "completion_tokens": 0})))
    for kwargs in ({}, {"json_schema": {"type": "object"}}):
        out = complete(conn, "score_job", "hi", transport=t, **kwargs)
        assert out["ok"] is False and out["retryable"] is False and "no text" in out["error"]
    assert len(t.calls) == 2  # one attempt per call, never retried
    row = conn.execute("SELECT ok, prompt_tokens FROM model_calls").fetchone()
    assert row["ok"] == 0 and row["prompt_tokens"] == 9  # usage still recorded


@pytest.mark.parametrize("content", [None, ""])
def test_verify_fails_on_null_or_empty_reply(monkeypatch, content):
    _route_to(monkeypatch, "groq", "openai/gpt-oss-20b")
    results = llm.verify_routing(["score_job"], transport=Recorder((200, _groq_body(content))))
    assert results[0]["ok"] is False and "no text" in results[0]["detail"]


def test_verify_fails_when_reply_is_not_json(monkeypatch):
    _route_to(monkeypatch, "groq", "openai/gpt-oss-20b")
    results = llm.verify_routing(["score_job"], transport=Recorder((200, _groq_body("sure!"))))
    assert results[0]["ok"] is False and "not a JSON object" in results[0]["detail"]


def test_verify_uses_json_mode_like_production_so_a_rejecting_model_fails(monkeypatch):
    _route_to(monkeypatch, "groq", "openai/gpt-oss-20b")
    t = Recorder((400, {"error": {"message": "response_format not supported by this model"}}))
    results = llm.verify_routing(["score_job"], transport=t)
    assert t.calls[0]["payload"]["response_format"] == {"type": "json_object"}
    assert results[0]["ok"] is False and "HTTP 400" in results[0]["detail"]


def test_route_reports_shared_quota():
    r = route("score_job")
    assert r["shared_with"] == ["extract_contact"]
    assert r["shared_daily_request_budget"] == 80
    g = route("tailor_cv")
    assert g["shared_with"] == ["draft_email"] and g["shared_daily_request_budget"] == 10


def test_gemini_budgets_leave_headroom_under_the_reported_floor():
    assert route("tailor_cv")["shared_daily_request_budget"] <= 10  # reported cap ~20/day
    assert route("tailor_cv")["rpm"] + route("draft_email")["rpm"] <= 4  # reported ~5 RPM


@pytest.mark.parametrize("echo", [
    "Incorrect API key provided: sk-proj-abcd1234efgh.",
    "Incorrect API key provided: sk-...abcd",
    "API key AIzaSyA-masked_1234 not valid",
    "Invalid key gsk_abcdEFGH1234",
])
def test_masked_key_echoes_are_scrubbed(echo):
    out = llm._scrub(echo)
    assert "sk-" not in out and "AIza" not in out and "gsk_" not in out and "[redacted]" in out


def test_scrub_leaves_ordinary_words_alone():
    assert llm._scrub("task-based risk-free") == "task-based risk-free"


def test_retry_after_header_is_honoured_and_capped(tmp_path, monkeypatch):
    sleeps = []
    monkeypatch.setattr(llm, "_sleep", sleeps.append)
    t = Recorder((429, {}, {"Retry-After": "7"}), (429, {}, {"retry-after": "9999"}),
                 (200, _gemini_body("fine")))
    out = complete(_fresh_db(tmp_path), "tailor_cv", "hi", transport=t)
    assert out["ok"] and sleeps == [7.0, llm.MAX_RETRY_AFTER_SECONDS]


def test_unusable_retry_after_falls_back_to_backoff(tmp_path, monkeypatch):
    sleeps = []
    monkeypatch.setattr(llm, "_sleep", sleeps.append)
    t = Recorder((503, {}, {"Retry-After": "Wed, 21 Oct 2026 07:28:00 GMT"}), (200, _gemini_body("x")))
    complete(_fresh_db(tmp_path), "tailor_cv", "hi", transport=t)
    assert sleeps == [llm.BACKOFF_SECONDS[0]]


@pytest.mark.parametrize("exc", [requests.exceptions.ChunkedEncodingError("cut off"),
                                 requests.exceptions.ContentDecodingError("bad gzip")])
def test_transient_request_exceptions_are_retryable(tmp_path, exc):
    out = complete(_fresh_db(tmp_path), "tailor_cv", "hi", transport=Recorder(exc))
    assert out["ok"] is False and out["retryable"] is True


def test_other_request_exceptions_are_not_retryable(tmp_path):
    t = Recorder(requests.exceptions.InvalidURL("bad"))
    out = complete(_fresh_db(tmp_path), "tailor_cv", "hi", transport=t)
    assert out["ok"] is False and out["retryable"] is False


@pytest.mark.parametrize("value", ["nan", "NaN", "inf", "-inf", "Infinity"])
def test_non_finite_retry_after_is_ignored_and_never_raises(tmp_path, monkeypatch, value):
    sleeps = []
    monkeypatch.setattr(llm, "_sleep", sleeps.append)
    t = Recorder((429, {}, {"Retry-After": value}), (200, _gemini_body("fine")))
    out = complete(_fresh_db(tmp_path), "tailor_cv", "hi", transport=t)
    assert out["ok"] and sleeps == [llm.BACKOFF_SECONDS[0]]


def test_verify_scrubs_a_key_before_shortening_the_reply(monkeypatch):
    _route_to(monkeypatch, "groq", "openai/gpt-oss-20b")
    # the key straddles the display cut-off; it must not survive as a partial prefix
    reply = "x" * (llm.VERIFY_DETAIL_CHARS - 5) + " " + SECRET
    results = llm.verify_routing(["score_job"], transport=Recorder((200, _groq_body(reply))))
    assert results[0]["ok"] is False  # not JSON
    assert SECRET[:4] not in results[0]["detail"][llm.VERIFY_DETAIL_CHARS - 5:]
    assert "sk-" not in results[0]["detail"]
