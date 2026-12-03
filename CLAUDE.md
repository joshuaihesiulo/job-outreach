# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## What this is

A per-client job-outreach pipeline (client: `joshua`). It harvests jobs, finds an application email, scores fit with LLMs,
tailors a CV (PDF) and drafts an email per job, queues them for human review, then sends from the client's own Gmail.
Operating guide: `workflows/job_outreach.md` (read it before changing run behaviour). Each `tools/*.py` docstring documents
its own contract, so read that first.

## Commands

```
pip install -r requirements.txt
python -m pytest -q                                  # full suite (~630 tests, ~6 min here: run it in the background)
python -m pytest tests/test_score_jobs.py -q         # one file
python -m pytest tests/test_score_jobs.py::test_name # one test
python tools/llm.py --verify                         # check every routed model answers (uses real quota)
python tools/run_pipeline.py --client joshua --no-send      # everything except sending: SAFE dry run
python tools/run_pipeline.py --client joshua --no-harvest   # reprocess stored jobs only
python tools/review.py --client joshua [--approve ID | --reject ID]
python tools/outbox_send.py list --client joshua           # due rows for the Claude/Composio send step
python tools/migrate_to_supabase.py [--check]              # one-off SQLite -> Supabase copy
```
Each stage is also runnable alone (`tools/score_jobs.py --client joshua [--cap N]`, etc.).
Do not `source .env` in a shell: values have a space after `=`. Load it with python-dotenv (`load_dotenv(".env")`).
Never print or echo `.env` values; keys were already leaked into a transcript once (see tasks below).

## Architecture

- Pipeline order in `tools/run_pipeline.py`: harvest -> contacts -> gate -> score -> prepare -> send. All state lives in
  the database (`tools/db.py`: SQLite `data/jobs.db`, or Supabase, see below), so every stage is idempotent and a re-run resumes. A stage that raises is
  recorded and later stages still run on whatever is in the DB.
- Job status flow: `pending` -> gate -> `email_eligible` (has a verified address; the only ones that can be emailed) /
  `digest_only` / `gated_out`. Only gate survivors get scored. Outbox rows then go queued -> sending -> sent/held.
- `tools/analyze_jd.py` is a deterministic (no-LLM, no-quota) requirements/skills match used by score_jobs, tailor_cv
  and draft_email; its `matched` skills come only from the client config/profile, so they are safe to feed to prompts.
- prepare (`tools/prepare_outbox.py`) takes `scored` + `email_eligible` jobs with a verified contact and latest score
  >= `MIN_SCORE` (60), tailors the CV to `out/cvs/<client>_<job>.pdf`, drafts the email and queues an outbox row.
- `tools/llm.py` is the only LLM entry point. `config/model_routing.json` maps task name -> provider/model/budgets
  (tasks: extract_contact, score_job, tailor_cv, draft_email). Providers: gemini, groq, openrouter (free tiers).
  `complete()` never raises; it returns `{ok, error, retryable}`. Every call is logged to `model_calls`.
- Daily request budgets are enforced by counting rows in `model_calls` since UTC midnight, **including failed calls**
  (see `score_jobs._requests_remaining`). Network failures therefore burn budget; tasks sharing a model share its quota.
- Safety invariants (do not weaken; tests cover them): CV/email model output is checked for invented claims
  (`draft_email.check`); nothing sends while `profiles/<client>.json` has `needs_confirmation: true`; queued mail waits
  `review_window_hours` (3); sending is at-most-once (row claimed as `sending` before Gmail is called; ambiguous failures
  become `held`, never retried); `daily_cap` limits sends per day.
- Inputs per client: `clients/<name>.json` (titles, skills, floors, cap, tone) and `profiles/<name>.json` (confirmed CV facts only).
## Sending (option A: Claude session via Composio, built)

The Python pipeline cannot reach Composio (no Composio API key in `.env`; the user chose not to add one). Gmail is connected
in Composio (account alias `joshua-outreach`). Run the pipeline with `--no-send`; a Claude session then follows the procedure
in the `tools/outbox_send.py` docstring: `list` -> `claim --id N` -> Composio `GMAIL_SEND_EMAIL` with the CV -> `mark --result
sent|failed|unconfirmed`. Never send a row `claim` did not return. `tools/send_queued.py` (direct Google OAuth,
`credentials.json`/`token.json`, which do not exist here) is the unused alternative and shares the invariants.

## Supabase (connected and live since 2026-12-01)

Project ref `keuxzcblejwvdsrdlbhy`; the Supabase MCP server is in `.mcp.json` (for Claude to inspect/admin the
database; the Python tools cannot use it and need `SUPABASE_DB_URL`). Use the migration script, not MCP queries, to copy data.
**Supabase is now the source of truth.** `data/jobs.db` is a stale pre-migration copy (older outbox/model_calls/run_metrics;
do not run tools against it, do not delete it until the user says). `migrate_to_supabase.py --check` therefore shows
expected differences (outbox, model_calls, run_metrics, contacts); only jobs/job_scores/duplicates should match.
Every tool that opens the default DB must call `load_dotenv(ROOT / ".env")` first, otherwise it silently falls back to
SQLite. `review.py` and `outbox_send.py` did not until 2026-12-01 (fixed); keep it that way for any new CLI.
Contacts at non-application mailboxes (accommodations@, accessibility@, security@, privacy@ ...) are filtered by
`extract_contact.is_non_application_mailbox`; 815 stored ones were deleted from Supabase on 2026-12-01. Do not copy them back from SQLite.

`tools/db.py` routes the DEFAULT database (`data/jobs.db`) to Supabase Postgres when `SUPABASE_DB_URL` is set;
callers keep SQLite-style SQL and the `PgConnection` wrapper translates it. Any other path (tests, `--db`) stays
SQLite; `tests/conftest.py` removes `SUPABASE_DB_URL` so no test can reach the cloud. One-off copy:
`tools/migrate_to_supabase.py`. On 2026-11-26 `.env` had a Supabase *publishable key* pasted into `DB_PATH`;
the pipeline then ran against an empty SQLite file named after the key at the repo root (delete it). `db.connect`
now refuses non-.db paths. The user must restore `DB_PATH=data/jobs.db` and add the Session pooler URI.

## Tasks still to complete (as of 2026-11-24; updated 2026-12-01)

1. **Dry run:** prepare ran 2026-12-01 and queued 2 Figma drafts, both addressed to `accommodations-ext@figma.com`
   (a non-hiring mailbox). The user rejected them (option 1) and the CVs were approved as good, but nothing was sent.
   The CV tailoring only reorders/rewords profile facts, so CVs for different roles are ~95% identical.
   Rerun `run_pipeline.py --client joshua --no-harvest --no-send` for fresh candidates once the Gemini budget allows.
2. ~~Connect Supabase~~ done 2026-12-01 (see Supabase section). Composio send step: done 2026-11-26.
3. **Do not email anything until the user has reviewed the first queued drafts.** Show them the drafts first.
   **Product direction (user, 2026-12-01):** the end users are non-technical clients and the current multi-command
   review/send flow is "too messy". Proposed, not yet agreed: one default database with a plain-language "Using Supabase"
   message, and a single "review today's drafts" step replacing review.py + outbox_send.py + Composio by hand.
4. **Decide whether to commit** the uncommitted work (routing changes, analyze_jd, outbox_send, Supabase backend) once the user agrees.
5. **User action:** rotate the Gemini and Groq keys; both were printed into a Claude transcript on 2026-11-24.
6. Optional: make failed calls that never reached a provider (DNS / connection errors) not count against daily budgets.
7. Optional: telegram harvest returned 0 and Nigerian board harvests returned 0 on the last run (public scrapers; likely
   site changes or blocked). `contacts.verified` was 0 that run. Investigate if emailable volume stays low.

## Environment findings (2026-11-24)

- The user's network is flaky: intermittent SSL EOF, connection resets and DNS failures to Groq/Gemini. Retry before
  assuming a code bug.
- `gemini-3.8-flash` returns 503 (overloaded); `gemini-3.7-flash`, `gemini-flash-latest` also 503; `gemini-2.5-flash` is 404.
  `gemini-3.5-flash` works and is now set for tailor_cv and draft_email (uncommitted edit to `config/model_routing.json`).
  Re-run `tools/llm.py --verify` after changing ids.
- Groq budgets were raised from 40 to 150 requests/day for extract_contact and score_job (uncommitted). Groq free tier also
  has an 8000 tokens/min limit that triggers 429 retries; they recover on their own.
- Free-tier Gemini is about 5 requests/day, so roughly 2 applications/day unless the budget or provider changes.
- Profile: Rad5 program finished, employer shown as "Independent". Do NOT re-add the EMR, Jumia or small-apps entries.
