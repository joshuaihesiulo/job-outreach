"""One command for the whole job-outreach pipeline: harvest -> contacts -> gate -> score -> prepare -> send.

Usage:  python tools/run_pipeline.py --client NAME [--no-harvest] [--no-send] [--db PATH]
        from tools.run_pipeline import run

.env variables: CLIENT (default client name), DB_PATH, USD_NGN_RATE, plus the model keys the stages
        use (GEMINI_API_KEY, GROQ_API_KEY). Gmail uses credentials.json / token.json (see send_queued).
Files:  data/jobs.db and everything the stages read and write; see each tool's docstring.
State:  every stage keeps its own state in the database, so a re-run is safe and picks up where the last
        one stopped. Stages run in this order because each reads the previous one's output:
          1 harvest   feeds, ATS boards, Nigerian job boards, Telegram -> jobs (deduplicated)
          2 contacts  find and verify each posting's application address
          3 gate      deterministic rules (blocklist, cooldown, age, work auth, salary, reachability)
          4 score     LLM job-fit score for the survivors
          5 prepare   tailor CV + draft email for the best fits; queue them for review
          6 send      send queued items whose review window has passed (or that were approved)
A stage that raises is logged and recorded as an error; the later stages still run, because each works on
whatever the database already holds. --no-send stops after queueing, so nothing can leave the machine.
Output: run() returns {stage: its result dict, or {"error": text}}; the CLI prints it as JSON, and exits
        0 normally, 2 when Gmail needs `python tools/send_queued.py --auth`, 1 when any stage errored.
Review: items wait client.review_window_hours in the queue; list and approve or reject them with
        python tools/review.py. Nothing is sent while profiles/<name>.json has needs_confirmation set.
"""
import argparse
import json
import logging
import os
import sys
import uuid
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:  # allow `python tools/run_pipeline.py`
    sys.path.insert(0, str(ROOT))

from dotenv import load_dotenv  # noqa: E402

load_dotenv(ROOT / ".env")  # real environment variables win over .env

from tools import (db, extract_contact, gate_jobs, harvest_ats, harvest_boards, harvest_feeds,  # noqa: E402
                   harvest_telegram, prepare_outbox, score_jobs, send_queued)
from tools.models import ClientConfig, MasterProfile  # noqa: E402

log = logging.getLogger("run_pipeline")

BOARD_QUERIES = 2  # job-board searches per run: the client's first titles


def default_harvesters(client: ClientConfig) -> list:
    """(name, callable(conn)) pairs. Each ingests into the database itself."""
    hs = [("feeds", harvest_feeds.harvest), ("ats", harvest_ats.harvest),
          ("telegram", harvest_telegram.harvest)]
    for title in client.titles[:BOARD_QUERIES]:
        hs.append((f"boards:{title}", lambda conn, t=title: harvest_boards.harvest(conn, t)))
    return hs


def _record(conn, run_id: str, stage: str, result) -> None:
    if not isinstance(result, dict):
        return
    for key, value in result.items():
        if isinstance(value, bool) or not isinstance(value, int):
            continue
        conn.execute("INSERT INTO run_metrics (run_id, stage, metric, value) VALUES (?, ?, ?, ?)",
                     (run_id, stage, key, value))
    conn.commit()


def _stage(conn, run_id: str, results: dict, name: str, fn) -> None:
    try:
        results[name] = fn()
    except Exception as exc:  # the next stage still has work in the database to do
        conn.rollback()
        log.error("stage %s failed: %s: %s", name, type(exc).__name__, exc)
        results[name] = {"error": f"{type(exc).__name__}: {exc}"[:300]}
    _record(conn, run_id, name, results[name])


def run(conn, client: ClientConfig, profile: MasterProfile | None = None, *, harvest: bool = True,
        send: bool = True, harvesters: list | None = None, resolver=None, transport=None, service=None,
        now: datetime | None = None, out_dir: Path | None = None) -> dict:
    """Run every stage once. See the module docstring."""
    now = now or datetime.now(timezone.utc)
    run_id = uuid.uuid4().hex[:12]
    results: dict = {}
    if profile is None:
        try:
            profile = MasterProfile.load(ROOT / "profiles" / f"{client.name}.json")
        except Exception as exc:
            profile = None
            results["profile"] = {"error": f"profile for {client.name} could not be read "
                                           f"({type(exc).__name__})"}

    if harvest:
        found = {}
        for name, fn in (harvesters if harvesters is not None else default_harvesters(client)):
            try:
                found[name] = len(fn(conn) or [])
            except Exception as exc:  # one dead source must not stop the others
                log.error("harvest %s failed: %s: %s", name, type(exc).__name__, exc)
                found[name] = 0
        results["harvest"] = found
        _record(conn, run_id, "harvest", found)

    _stage(conn, run_id, results, "contacts", lambda: extract_contact.run(conn, resolver=resolver))
    _stage(conn, run_id, results, "gate", lambda: gate_jobs.run(conn, client, now=now))
    if profile is None:
        results["score"] = results["prepare"] = {"error": results["profile"]["error"]}
    else:
        _stage(conn, run_id, results, "score",
               lambda: score_jobs.run(conn, client, profile, transport=transport))
        _stage(conn, run_id, results, "prepare",
               lambda: prepare_outbox.run(conn, client, profile, out_dir=out_dir, now=now,
                                          transport=transport))
    if send:
        _stage(conn, run_id, results, "send",
               lambda: send_queued.run(conn, client, now=now, service=service, profile=profile))
    return results


def _exit_code(results: dict) -> int:
    refused = (results.get("send") or {}).get("refused") or ""
    if "Google login" in refused:
        return 2
    return 1 if any(isinstance(v, dict) and "error" in v for v in results.values()) else 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Run the whole job-outreach pipeline once.")
    ap.add_argument("--client", default=os.environ.get("CLIENT"), help="client name (default: $CLIENT)")
    ap.add_argument("--db", default=str(ROOT / os.environ.get("DB_PATH", "data/jobs.db")))
    ap.add_argument("--no-harvest", action="store_true", help="skip stage 1 (work on what is already stored)")
    ap.add_argument("--no-send", action="store_true", help="stop after queueing; nothing is emailed")
    args = ap.parse_args(argv)
    if not args.client:
        ap.error("--client is required (or set CLIENT in .env)")
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    client = ClientConfig.load(ROOT / "clients" / f"{args.client}.json")
    Path(args.db).parent.mkdir(parents=True, exist_ok=True)
    conn = db.connect(Path(args.db))
    try:
        db.init_schema(conn)
        results = run(conn, client, harvest=not args.no_harvest, send=not args.no_send)
    finally:
        conn.close()
    print(json.dumps(results, indent=2))
    return _exit_code(results)


if __name__ == "__main__":
    sys.exit(main())
