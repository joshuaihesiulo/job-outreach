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
    out = complete(conn, "score_job", "hi", transport=_ok('{"score": 7}'))
    assert out["ok"] and out["data"] == {"score": 7}
    row = conn.execute("SELECT task, provider, ok FROM model_calls").fetchone()
    assert row["task"] == "score_job" and row["ok"] == 1


def test_without_json_schema_plain_text_is_ok_with_no_data(tmp_path):
    conn = _fresh_db(tmp_path)
    out = complete(conn, "draft_email", "hi", transport=_ok("Dear hiring manager"))
    assert out["ok"] and out["data"] is None and out["text"] == "Dear hiring manager"


def test_json_schema_parses_text_into_data(tmp_path):
    conn = _fresh_db(tmp_path)
    out = complete(conn, "score_job", "hi", json_schema={"type": "object"},
                   transport=_ok('{"score": 7}'))
    assert out["ok"] and out["data"] == {"score": 7} and out["text"] == '{"score": 7}'


def test_free_call_logs_zero_cost_and_reported_tokens(tmp_path):
    conn = _fresh_db(tmp_path)
    complete(conn, "score_job", "hi", transport=_ok("hello"))
    row = conn.execute("SELECT * FROM model_calls").fetchone()
    assert row["est_cost_usd"] == 0.0
    assert (row["prompt_tokens"], row["completion_tokens"]) == (11, 5)
    assert row["model"] == route("score_job")["model"] and row["created_at"]


def test_missing_usage_stores_null_tokens_but_still_zero_cost(tmp_path):
    conn = _fresh_db(tmp_path)
    t = Recorder((200, _gemini_body("hello", usage=False)))
    out = complete(conn, "score_job", "hi", transport=t)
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
    out = complete(conn, "score_job", "hi", transport=transport)
    assert out["ok"] is False and out["retryable"] is retryable and out["error"]


def test_unparseable_json_is_a_non_fatal_failure(tmp_path):
    conn = _fresh_db(tmp_path)
    out = complete(conn, "score_job", "hi", json_schema={"type": "object"},
                   transport=_ok("not json at all"))
    assert out["ok"] is False and out["retryable"] is True


def test_json_in_a_code_fence_is_accepted(tmp_path):
    conn = _fresh_db(tmp_path)
    out = complete(conn, "score_job", "hi", json_schema={"type": "object"},
                   transport=_ok('```json\n{"score": 3}\n```'))
    assert out["ok"] and out["data"] == {"score": 3}


def test_failed_call_is_also_logged(tmp_path):
    conn = _fresh_db(tmp_path)
    complete(conn, "score_job", "hi", transport=_http_error(401))
    rows = conn.execute("SELECT ok, error, est_cost_usd FROM model_calls").fetchall()
    assert len(rows) == 1 and rows[0]["ok"] == 0 and "401" in rows[0]["error"]
    assert rows[0]["est_cost_usd"] == 0.0


def test_retryable_error_is_retried_twice_with_backoff_then_gives_up(tmp_path, monkeypatch):
    conn = _fresh_db(tmp_path)
    sleeps = []
    monkeypatch.setattr(llm, "_sleep", sleeps.append)
    t = _http_error(429)
    out = complete(conn, "score_job", "hi", transport=t)
    assert out["ok"] is False and out["retryable"] is True
    assert len(t.calls) == 3  # first try + at most 2 retries
    assert len(sleeps) == 2 and sleeps[0] < sleeps[1]
    # every attempt is logged
    assert conn.execute("SELECT COUNT(*) FROM model_calls WHERE ok=0").fetchone()[0] == 3


def test_retry_that_succeeds_logs_both_attempts_and_returns_ok(tmp_path):
    conn = _fresh_db(tmp_path)
    t = Recorder((500, {}), (200, _gemini_body("fine")))
    out = complete(conn, "score_job", "hi", transport=t)
    assert out["ok"] and out["text"] == "fine"
    oks = [r["ok"] for r in conn.execute("SELECT ok FROM model_calls ORDER BY id")]
    assert oks == [0, 1]


def test_non_retryable_error_is_not_retried(tmp_path):
    conn = _fresh_db(tmp_path)
    t = _http_error(400)
    complete(conn, "score_job", "hi", transport=t)
    assert len(t.calls) == 1


def test_bad_json_is_retried_and_can_recover(tmp_path):
    conn = _fresh_db(tmp_path)
    t = Recorder((200, _gemini_body("oops")), (200, _gemini_body('{"x": 1}')))
    out = complete(conn, "score_job", "hi", json_schema={"type": "object"}, transport=t)
    assert out["ok"] and out["data"] == {"x": 1} and len(t.calls) == 2
    # the failed parse is logged as a failed attempt, not as a success
    oks = [r["ok"] for r in conn.execute("SELECT ok FROM model_calls ORDER BY id")]
    assert oks == [0, 1]


def test_missing_api_key_is_a_non_retryable_failure_and_is_logged(tmp_path, monkeypatch):
    monkeypatch.delenv("GEMINI_API_KEY")
    conn = _fresh_db(tmp_path)
    t = _ok("never used")
    out = complete(conn, "score_job", "hi", transport=t)
    assert out["ok"] is False and out["retryable"] is False
    assert "GEMINI_API_KEY" in out["error"]
    assert t.calls == []  # no request made without a key
    row = conn.execute("SELECT ok, error, est_cost_usd FROM model_calls").fetchone()
    assert row["ok"] == 0 and "GEMINI_API_KEY" in row["error"] and row["est_cost_usd"] == 0.0


def test_blank_api_key_counts_as_missing(tmp_path, monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "  ")
    out = complete(_fresh_db(tmp_path), "score_job", "hi", transport=_ok("x"))
    assert out["ok"] is False and out["retryable"] is False


def test_key_is_never_stored_or_returned_in_errors(tmp_path):
    conn = _fresh_db(tmp_path)
    leak = {"error": {"message": f"bad key {SECRET}; Authorization: Bearer {SECRET}"}}
    out = complete(conn, "score_job", "hi", transport=_http_error(401, leak))
    stored = conn.execute("SELECT error FROM model_calls").fetchone()["error"]
    assert SECRET not in stored and SECRET not in out["error"]


def test_key_in_exception_text_is_scrubbed(tmp_path):
    conn = _fresh_db(tmp_path)
    t = Recorder(requests.ConnectionError(f"failed for https://x/?key={SECRET}"))
    out = complete(conn, "score_job", "hi", transport=t)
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
    out = complete(conn, "score_job", "hi", transport=Recorder((200, body)))
    assert out["ok"] and out["text"] == "hey"
    row = conn.execute("SELECT prompt_tokens, completion_tokens FROM model_calls").fetchone()
    assert (row[0], row[1]) == expected


def test_paid_provider_logs_unknown_cost_not_zero(tmp_path, monkeypatch):
    _route_to(monkeypatch, "anthropic", "claude-x")
    conn = _fresh_db(tmp_path)
    body = {"content": [{"type": "text", "text": "hey"}]}
    complete(conn, "score_job", "hi", transport=Recorder((200, body)))
    assert conn.execute("SELECT est_cost_usd FROM model_calls").fetchone()[0] is None


def test_api_key_goes_in_a_header_never_the_url(tmp_path):
    conn = _fresh_db(tmp_path)
    t = _ok("hi")
    complete(conn, "score_job", "hi", transport=t)
    assert SECRET not in t.calls[0]["url"]
    assert SECRET in json.dumps(t.calls[0]["headers"])


def test_unknown_task_in_complete_raises_keyerror(tmp_path):
    with pytest.raises(KeyError):
        complete(_fresh_db(tmp_path), "nope", "hi", transport=_ok("x"))


def test_unexpected_response_shape_is_non_retryable_failure(tmp_path):
    conn = _fresh_db(tmp_path)
    out = complete(conn, "score_job", "hi", transport=Recorder((200, {"candidates": []})))
    assert out["ok"] is False and out["retryable"] is False
