# Job outreach: run and operate

**Objective:** find jobs that fit the client, send a tailored application from the client's own Gmail, and
never send anything the client has not had the chance to stop.

## One-time setup (the pipeline sends nothing until all of this is done)
1. `pip install -r requirements.txt`
2. Copy `.env.example` to `.env`; set `GEMINI_API_KEY` and `GROQ_API_KEY` (and optionally `OPENROUTER_API_KEY`).
   Check the model ids work: `python tools/llm.py --verify`
3. Fill in `profiles/<client>.json` with **confirmed** facts only (no invented employers, dates or metrics),
   then set `needs_confirmation` to `false`. Fill in `skills` in `clients/<client>.json`.
4. Gmail: in Google Cloud create an OAuth *Desktop* client, save it as `credentials.json` in the project root,
   then run `python tools/send_queued.py --auth` once. Only the `gmail.send` scope is requested.
5. `config/telegram_channels.json` and `config/employers.json` list the sources; edit to taste.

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
