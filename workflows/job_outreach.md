# Job outreach: run and operate

**Objective:** find jobs that fit the client, send a tailored application from the client's own Gmail, and
never send anything the client has not had the chance to stop.

## One-time setup (the pipeline sends nothing until all of this is done)
1. `pip install -r requirements.txt`
2. Copy `.env.example` to `.env`; set `GEMINI_API_KEY` and `GROQ_API_KEY` (and optionally `OPENROUTER_API_KEY`).
   Check the model ids work: `python tools/llm.py --verify`
3. Fill in `profiles/<client>.json` with **confirmed** facts only (no invented employers, dates or metrics),
   then set `needs_confirmation` to `false`. Fill in `skills` in `clients/<client>.json`.
4. Gmail (chosen route: Composio, "option A"): the pipeline never talks to Gmail. Gmail is connected in Composio
   (alias `joshua-outreach`); a Claude session sends due rows with the procedure in "Sending" below.
   `tools/send_queued.py` (direct Google OAuth, `credentials.json`/`token.json`) remains as an alternative
   but is not used.
5. Cloud database (Supabase, optional but chosen): keeps all pipeline state off this machine.
   In Supabase: New project -> Connect -> "Session pooler" URI (IPv4-safe). Put it in `.env` as
   `SUPABASE_DB_URL=postgresql://postgres.<ref>:<db-password>@<host>:5432/postgres` (the database
   password, NOT the publishable/anon key). Keep `DB_PATH=data/jobs.db`.
   Copy existing data once: `python tools/migrate_to_supabase.py` (all-or-nothing; prints row counts on
   both sides; `--check` only compares). After that every tool's default database is Supabase; the local
   `data/jobs.db` is untouched and can be deleted once the counts match. Free tier: 500 MB (data is ~50 MB).
   Generated CV PDFs (`out/cvs/`) stay local; they are small and can be deleted after sending.
6. `config/telegram_channels.json` and `config/employers.json` list the sources; edit to taste.

## Each run
```
python tools/run_pipeline.py --client joshua              # whole pipeline
python tools/run_pipeline.py --client joshua --no-send    # stop after queueing; nothing can be emailed
python tools/run_pipeline.py --client joshua --no-harvest # re-process what is already stored
```
Stages (each is also runnable alone, see its docstring): harvest -> contacts -> gate -> score -> prepare -> send.
Re-running is safe: every stage records its progress in `data/jobs.db`.

## Review (your safety net)
Queued emails wait `review_window_hours` (3) before they can go. Inside that window:
`python tools/review.py --client joshua` lists them; `--approve ID` releases one now, `--reject ID` means it is never sent.

## Sending (Claude session via Composio)
Run the pipeline with `--no-send`, review the drafts, then ask a Claude session to send. It must use
`tools/outbox_send.py` (invariants: needs_confirmation, review window, daily cap per UTC day, re-check, at-most-once):
1. `python tools/outbox_send.py list --client joshua` -> due rows. Empty or `refused`: stop.
2. Per row, in order: `claim --client joshua --id N`. Only a row `claim` returned may be sent.
3. Send with Composio `GMAIL_SEND_EMAIL` (account `joshua-outreach`), CV attached. The tool takes the
   attachment as an uploaded file (`name`, `mimetype`, `s3key`), not a local path, so the CV PDF must be
   uploaded to Composio first. Verify this once with a message to the client's own address before the first
   real send.
4. `mark --client joshua --id N --result sent` on success; `--result failed --error ...` when the tool reported
   a definite error; `--result unconfirmed --error ...` when the outcome is unknown (never retried).
A row left `sending` means the session died between claim and mark: check Gmail Sent, never resend blindly.
Nothing is sent to employers until the user has reviewed the first queued drafts.

## Exit codes
0 fine, 1 a stage errored (see log), 2 Gmail needs `python tools/send_queued.py --auth`.

## When something fails (self-heal loop)
Read the log line, fix the tool, add a test that reproduces it, re-run, then record the lesson here.
- A job marked `failed` with a `gate_reason` of "tailored CV rejected" or "email draft failed checks" was
  stopped on purpose: the model invented a claim or wrote an unsendable email. It is not retried.
- A row stuck in outbox `sending` means the process died mid-send: check the Gmail Sent folder, then decide
  by hand. It is never resent automatically.
- A row `held` was refused by the sender (bad address, failed re-check, or delivery unconfirmed).

## Known limits
- Free-tier model quotas are small: `tailor_cv` and `draft_email` share about 5 requests/day, i.e. about 2
  applications a day. Raise the budgets in `config/model_routing.json` only if your plan allows it.
- The company name in an email comes from the verified address's domain (zenithanalytics.ng ->
  "Zenithanalytics"), so it can read oddly.
- Telegram, boards and feeds are public scrapers; a site redesign shows up as a logged WARNING and zero jobs.
