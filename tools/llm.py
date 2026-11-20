"""Provider-agnostic model router: the single choke point for every AI call.

Usage:  from tools import llm
        llm.route("score_job")                       -> {"provider": ..., "model": ...}
        llm.complete(conn, "score_job", prompt, json_schema={"type": "object"})
          -> {"ok": True, "text": str, "data": dict | None}
          or {"ok": False, "error": str, "retryable": bool}     (never raises on a provider failure)
        python tools/llm.py [task ...]               prints the routing table (no network call)
        python tools/llm.py --verify [task ...]      LIVE check: one trivial prompt per route with
          the real .env key, PASS/FAIL table, exit 1 if any route fails. Run it after editing a
          model id in config/model_routing.json. Tests only use it with an injected transport.

.env variables: GEMINI_API_KEY, GROQ_API_KEY, OPENROUTER_API_KEY (ANTHROPIC_API_KEY only if a
        task is ever routed to the paid "anthropic" provider). A missing or blank key for the
        routed provider is a non-retryable failure, not a crash.
Files: config/model_routing.json  {task: {"provider", "model"}}  -- swap a provider by editing
        this file, no code change. Plain HTTP via `requests`; no provider SDK.
State: the model_calls table in data/jobs.db. EVERY attempt (success or failure, retries
        included) is one row: task, provider, model, prompt/completion tokens (NULL when the
        provider did not report usage), est_cost_usd, ok, error, created_at. est_cost_usd is
        0.0 for a free-tier call and NULL (unknown) for a paid one, so "free" and "unknown"
        stay distinguishable when deciding whether a paid model is justified.
Output: the result dict above. Retries: at most 2 (3 attempts), backoff 2 s then 6 s, only
        for retryable errors (429, 5xx, timeouts, connection errors, unparseable JSON).
        Other 4xx, a missing key and an unexpected response shape are not retried.
        API keys are scrubbed from every error string before it is stored or returned.

Free tiers (as configured): Gemini (Google AI Studio free tier), Groq free plan, OpenRouter
models whose id ends in ":free". No task may route to a paid model out of the box; the
test-suite enforces it via is_free().
"""
import json
import logging
import math
import os
import re
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable

import requests
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:  # allow `python tools/llm.py`
    sys.path.insert(0, str(ROOT))

load_dotenv(ROOT / ".env")  # real environment variables win over .env

log = logging.getLogger("llm")

ROUTING = ROOT / "config" / "model_routing.json"
TIMEOUT_SECONDS = 90
MAX_RETRIES = 2
BACKOFF_SECONDS = (2, 6)  # wait before retry 1 and retry 2
ERROR_MAX_CHARS = 300
MAX_OUTPUT_TOKENS = 4096
MAX_RETRY_AFTER_SECONDS = 30  # never let a Retry-After header stall an unattended run longer
VERIFY_DETAIL_CHARS = 80
VERIFY_PROMPT = 'Reply with only this JSON object: {"status": "ok"}'
# Injectable so tests need not really wait.
_sleep = time.sleep

KEY_ENV = {
    "gemini": "GEMINI_API_KEY",
    "groq": "GROQ_API_KEY",
    "openrouter": "OPENROUTER_API_KEY",
    "anthropic": "ANTHROPIC_API_KEY",
}
# Providers with a free tier. OpenRouter is free only for ":free" models (see is_free).
FREE_PROVIDERS = {"gemini", "groq", "openrouter"}

# A transport takes (url, headers, payload, timeout) and returns (http_status, parsed_json_body)
# or (http_status, parsed_json_body, response_headers); headers enable Retry-After handling.
# It may raise requests.Timeout / requests.ConnectionError.
Transport = Callable[[str, dict, dict, float], tuple]
# Network failures worth retrying; any other RequestException (bad URL etc.) is not.
_TRANSIENT = (requests.Timeout, requests.ConnectionError, requests.exceptions.ChunkedEncodingError,
              requests.exceptions.ContentDecodingError, TimeoutError)


def route(task: str) -> dict:
    """The route for `task`: provider, model, and the ADVISORY daily_request_budget and rpm
    (None if unset; third-party figures, not provider docs). KeyError if the task is unknown."""
    table = json.loads(ROUTING.read_text(encoding="utf-8"))
    if task.startswith("_"):  # "_comment" and similar keys are not tasks
        raise KeyError(task)
    entry = table[task]
    sharing = [t for t, e in table.items() if not t.startswith("_")
               and (e["provider"], e["model"]) == (entry["provider"], entry["model"])]
    budgets = [table[t].get("daily_request_budget") for t in sharing]
    return {"provider": entry["provider"], "model": entry["model"],
            "daily_request_budget": entry.get("daily_request_budget"), "rpm": entry.get("rpm"),
            # Tasks on the same provider+model draw on ONE quota: who else is on it, and the
            # combined budget they are allowed to spend (None if any task has no budget set).
            "shared_with": [t for t in sharing if t != task],
            "shared_daily_request_budget": None if None in budgets else sum(budgets)}


def is_free(provider: str, model: str) -> bool:
    """True if the provider/model is expected to be free tier. This is provider-level, not a
    model-id allowlist (which would rot): it cannot see that a Google project with billing
    enabled would bill calls that are logged here as 0.0. The real guards are `--verify`
    and reviewing the model_calls log."""
    if provider == "openrouter":
        return model.endswith(":free")
    return provider in FREE_PROVIDERS


def _scrub(text: str) -> str:
    """Remove API keys and credentials from text bound for the database or the caller."""
    for env in KEY_ENV.values():
        secret = (os.environ.get(env) or "").strip()
        if len(secret) >= 4:
            text = text.replace(secret, "[redacted]")
    text = re.sub(r"(?i)(bearer\s+)[^\s\"',;]+", r"\1[redacted]", text)
    text = re.sub(r"(?i)((?:api[-_]?)?key=)[^\s&\"',;]+", r"\1[redacted]", text)
    # Masked or partial echoes of a key ("Incorrect API key provided: sk-...abcd") are not exact
    # matches of the env value, so redact the known token shapes too.
    text = re.sub(r"\b(?:sk-|AIza|gsk_)[^\s\"',;]*", "[redacted]", text)
    return text[:ERROR_MAX_CHARS]


def _default_transport(url: str, headers: dict, payload: dict, timeout: float) -> tuple:
    resp = requests.post(url, headers=headers, json=payload, timeout=timeout)
    try:
        body = resp.json()
    except ValueError:
        body = {"error": resp.text[:200]}
    body = body if isinstance(body, dict) else {"error": str(body)[:200]}
    return resp.status_code, body, dict(resp.headers)


def _build_request(provider: str, model: str, prompt: str, key: str, as_json: bool) -> tuple[str, dict, dict]:
    """(url, headers, payload). The key always travels in a header, never in the URL."""
    if provider == "gemini":
        payload = {"contents": [{"parts": [{"text": prompt}]}]}
        if as_json:
            payload["generationConfig"] = {"responseMimeType": "application/json"}
        return (f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent",
                {"x-goog-api-key": key, "Content-Type": "application/json"}, payload)
    if provider in ("groq", "openrouter"):
        payload = {"model": model, "messages": [{"role": "user", "content": prompt}]}
        if as_json and provider == "groq":
            payload["response_format"] = {"type": "json_object"}
        url = ("https://api.groq.com/openai/v1/chat/completions" if provider == "groq"
               else "https://openrouter.ai/api/v1/chat/completions")
        return url, {"Authorization": f"Bearer {key}", "Content-Type": "application/json"}, payload
    if provider == "anthropic":
        payload = {"model": model, "max_tokens": MAX_OUTPUT_TOKENS,
                   "messages": [{"role": "user", "content": prompt}]}
        return ("https://api.anthropic.com/v1/messages",
                {"x-api-key": key, "anthropic-version": "2023-06-01",
                 "Content-Type": "application/json"}, payload)
    raise ValueError(f"unknown provider {provider!r}")


def _parse_response(provider: str, body: dict) -> tuple[str, int | None, int | None]:
    """(text, prompt_tokens, completion_tokens); tokens are None when not reported.
    Raises KeyError/IndexError/TypeError/ValueError on an unexpected shape."""
    if provider == "gemini":
        parts = body["candidates"][0]["content"]["parts"]
        text = "".join(p.get("text", "") for p in parts)
        u = body.get("usageMetadata") or {}
        return text, u.get("promptTokenCount"), u.get("candidatesTokenCount")
    if provider in ("groq", "openrouter"):
        text = body["choices"][0]["message"]["content"]
        u = body.get("usage") or {}
        return text, u.get("prompt_tokens"), u.get("completion_tokens")
    text = "".join(b.get("text", "") for b in body["content"] if b.get("type") == "text")
    u = body.get("usage") or {}
    return text, u.get("input_tokens"), u.get("output_tokens")


def _parse_json(text: str) -> dict | None:
    """The JSON object in `text` (tolerating a ```json fence), or None."""
    cleaned = re.sub(r"^\s*```(?:json)?\s*|\s*```\s*$", "", text.strip(), flags=re.IGNORECASE)
    try:
        data = json.loads(cleaned)
    except ValueError:
        return None
    return data if isinstance(data, dict) else None


def _log_call(conn, task, provider, model, prompt_tokens, completion_tokens, ok, error) -> None:
    cost = 0.0 if is_free(provider, model) else None  # paid-model pricing is not tracked yet
    conn.execute(
        "INSERT INTO model_calls (task, provider, model, prompt_tokens, completion_tokens,"
        " est_cost_usd, ok, error, created_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
        (task, provider, model, prompt_tokens, completion_tokens, cost, 1 if ok else 0,
         error, datetime.now(timezone.utc).isoformat()))
    conn.commit()


def _attempt(provider: str, model: str, prompt: str, as_json: bool, transport: Transport):
    """One call. Returns (result, prompt_tokens, completion_tokens, error); error is a
    (message, retryable) pair on failure and None on success."""
    key = (os.environ.get(KEY_ENV.get(provider, ""), "") or "").strip()
    if not key:
        return None, None, None, (f"{KEY_ENV.get(provider, provider)} is not set in .env; "
                                  f"cannot call {provider}", False, None)
    try:
        url, headers, payload = _build_request(provider, model, prompt, key, as_json)
        status, body, *extra = transport(url, headers, payload, TIMEOUT_SECONDS)
    except _TRANSIENT as exc:
        return None, None, None, (f"{type(exc).__name__}: {exc}", True, None)
    except (requests.RequestException, ValueError) as exc:
        return None, None, None, (f"{type(exc).__name__}: {exc}", False, None)
    if status != 200:
        retryable = status == 429 or status >= 500
        retry_after = _retry_after(extra[0]) if retryable and extra else None
        return None, None, None, (f"HTTP {status}: {json.dumps(body, default=str)}", retryable,
                                  retry_after)
    try:
        text, p_tok, c_tok = _parse_response(provider, body)
    except (KeyError, IndexError, TypeError, ValueError, AttributeError):
        return None, None, None, ("unexpected response shape from provider (no text returned)",
                                  False, None)
    if not isinstance(text, str) or not text.strip():
        # e.g. a reasoning model answering with content: null. Not a success, and retrying the
        # same prompt will not help.
        return None, p_tok, c_tok, ("provider returned no text (null or empty content)", False, None)
    return text, p_tok, c_tok, None


def _retry_after(headers) -> float | None:
    """Seconds from a Retry-After header (numeric form only), capped; None if absent/unusable."""
    try:
        value = next((v for k, v in dict(headers).items() if str(k).lower() == "retry-after"), None)
        seconds = float(value)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(seconds):  # 'nan' would crash _sleep; 'inf' is not a usable wait
        return None
    return min(max(seconds, 0.0), MAX_RETRY_AFTER_SECONDS)


def complete(conn, task: str, prompt: str, *, json_schema: dict | None = None,
             transport: Transport | None = None) -> dict:
    """Run `prompt` on the model routed for `task`. Raises KeyError only for an unknown task.

    json_schema given: the text must parse as a JSON object (put in `data`), else the attempt
    fails as retryable. Not given: `data` is the parsed object if the text happens to be one.
    """
    r = route(task)
    provider, model = r["provider"], r["model"]
    transport = transport or _default_transport
    if json_schema is not None:
        prompt = (f"{prompt}\n\nRespond with only a JSON object matching this JSON schema:\n"
                  f"{json.dumps(json_schema)}")
    result: dict = {"ok": False, "error": "no attempt made", "retryable": False}
    for attempt in range(MAX_RETRIES + 1):
        text, p_tok, c_tok, err = _attempt(provider, model, prompt, json_schema is not None, transport)
        data = None
        if err is None:
            data = _parse_json(text)
            if json_schema is not None and data is None:
                err = ("response was not a valid JSON object", True, None)
        if err is None:
            _log_call(conn, task, provider, model, p_tok, c_tok, True, None)
            return {"ok": True, "text": text, "data": data}
        message = _scrub(err[0])
        _log_call(conn, task, provider, model, p_tok, c_tok, False, message)
        result = {"ok": False, "error": message, "retryable": err[1]}
        if not err[1] or attempt == MAX_RETRIES:
            break
        log.warning("%s via %s failed (%s); retry %d of %d", task, provider, message,
                    attempt + 1, MAX_RETRIES)
        _sleep(err[2] if err[2] is not None else BACKOFF_SECONDS[attempt])
    return result


def _task_names() -> list[str]:
    return [t for t in json.loads(ROUTING.read_text(encoding="utf-8")) if not t.startswith("_")]


def verify_routing(tasks: list[str] | None = None, transport: Transport | None = None) -> list[dict]:
    """Send one trivial prompt down each route (no retries, nothing written to the database).

    The call uses JSON mode, as production calls do (so a model that rejects response_format
    fails here), and a route passes only if the reply is non-empty and parses as a JSON object.
    Returns one dict per task: task, provider, model, ok, detail (the error incl. HTTP status,
    or the reply), prompt_tokens, completion_tokens. Makes live calls unless `transport` is given.
    """
    results = []
    for task in tasks or _task_names():
        r = route(task)
        text, p_tok, c_tok, err = _attempt(r["provider"], r["model"], VERIFY_PROMPT, True,
                                           transport or _default_transport)
        if err is None and _parse_json(text) is None:
            err = ("reply was not a JSON object: " + " ".join(text.split()), False, None)
        detail = err[0] if err else " ".join(text.split())
        results.append({"task": task, "provider": r["provider"], "model": r["model"],
                        "ok": err is None, "detail": _scrub(detail)[:VERIFY_DETAIL_CHARS],  # scrub first, then shorten
                        "prompt_tokens": p_tok, "completion_tokens": c_tok})
    return results


def format_verify(results: list[dict]) -> str:
    def tok(v):
        return "-" if v is None else str(v)
    lines = [f"{'TASK':<16}{'PROVIDER':<12}{'MODEL':<26}{'RESULT':<8}{'TOKENS(in/out)':<16}DETAIL"]
    for r in results:
        tokens = f"{tok(r['prompt_tokens'])}/{tok(r['completion_tokens'])}"
        lines.append(f"{r['task']:<16}{r['provider']:<12}{r['model']:<26}"
                     f"{'PASS' if r['ok'] else 'FAIL':<8}{tokens:<16}{r['detail']}")
    passed = sum(r["ok"] for r in results)
    lines.append(f"{passed}/{len(results)} routes passed")
    return "\n".join(lines)


def main(argv: list[str] | None = None, transport: Transport | None = None) -> int:
    import argparse
    ap = argparse.ArgumentParser(description="Show the model routing table, or --verify it live.")
    ap.add_argument("task", nargs="*", help="tasks to show/verify (default: all)")
    ap.add_argument("--verify", action="store_true",
                    help="LIVE: call each route once with the .env key; exit 1 if any fails")
    args = ap.parse_args(argv)
    tasks = args.task or _task_names()
    unknown = [t for t in tasks if t not in _task_names()]
    if unknown:
        ap.error(f"unknown task(s): {', '.join(unknown)}")
    if args.verify:
        results = verify_routing(tasks, transport)
        print(format_verify(results))
        return 0 if all(r["ok"] for r in results) else 1
    for task in tasks:
        r = route(task)
        print(f"{task}: {r['provider']}/{r['model']} "
              f"({'free' if is_free(r['provider'], r['model']) else 'PAID'}), "
              f"budget {r['daily_request_budget']}/day, {r['rpm']} rpm")
    return 0


if __name__ == "__main__":
    sys.exit(main())
