"""Provider-agnostic model router: the single choke point for every AI call.

Usage:  from tools import llm
        llm.route("score_job")                       -> {"provider": ..., "model": ...}
        llm.complete(conn, "score_job", prompt, json_schema={"type": "object"})
          -> {"ok": True, "text": str, "data": dict | None}
          or {"ok": False, "error": str, "retryable": bool}     (never raises on a provider failure)
        python tools/llm.py [task ...]               prints the routing table (no network call)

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

# A transport takes (url, headers, payload, timeout) and returns (http_status, parsed_json_body).
# It may raise requests.Timeout / requests.ConnectionError.
Transport = Callable[[str, dict, dict, float], tuple[int, dict]]


def route(task: str) -> dict:
    """The {"provider", "model"} configured for `task`; KeyError if the task is unknown."""
    table = json.loads(ROUTING.read_text(encoding="utf-8"))
    entry = table[task]
    return {"provider": entry["provider"], "model": entry["model"]}


def is_free(provider: str, model: str) -> bool:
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
    return text[:ERROR_MAX_CHARS]


def _default_transport(url: str, headers: dict, payload: dict, timeout: float) -> tuple[int, dict]:
    resp = requests.post(url, headers=headers, json=payload, timeout=timeout)
    try:
        body = resp.json()
    except ValueError:
        body = {"error": resp.text[:200]}
    return resp.status_code, body if isinstance(body, dict) else {"error": str(body)[:200]}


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
                                  f"cannot call {provider}", False)
    try:
        url, headers, payload = _build_request(provider, model, prompt, key, as_json)
        status, body = transport(url, headers, payload, TIMEOUT_SECONDS)
    except (requests.Timeout, requests.ConnectionError, TimeoutError) as exc:
        return None, None, None, (f"{type(exc).__name__}: {exc}", True)
    except (requests.RequestException, ValueError) as exc:
        return None, None, None, (f"{type(exc).__name__}: {exc}", False)
    if status != 200:
        retryable = status == 429 or status >= 500
        return None, None, None, (f"HTTP {status}: {json.dumps(body, default=str)}", retryable)
    try:
        text, p_tok, c_tok = _parse_response(provider, body)
    except (KeyError, IndexError, TypeError, ValueError, AttributeError):
        return None, None, None, ("unexpected response shape from provider (no text returned)", False)
    return text, p_tok, c_tok, None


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
                err = ("response was not a valid JSON object", True)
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
        _sleep(BACKOFF_SECONDS[attempt])
    return result


def main() -> int:
    import argparse
    ap = argparse.ArgumentParser(description="Show the model routing table (makes no network call).")
    ap.add_argument("task", nargs="*", help="tasks to show (default: all)")
    args = ap.parse_args()
    table = json.loads(ROUTING.read_text(encoding="utf-8"))
    for task in args.task or table:
        r = route(task)
        print(f"{task}: {r['provider']}/{r['model']} "
              f"({'free' if is_free(r['provider'], r['model']) else 'PAID'})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
