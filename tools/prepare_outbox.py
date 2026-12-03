"""Turn scored, reachable jobs into queued applications: tailor the CV, render it, draft the email, queue it.

Usage:  python tools/prepare_outbox.py --client NAME [--min-score N] [--limit N] [--db PATH]
        from tools.prepare_outbox import run

.env variables: the keys of the providers config/model_routing.json routes "tailor_cv" and
        "draft_email" to (GEMINI_API_KEY as shipped). Each prepared job costs two model requests.
Files:  data/jobs.db (reads jobs, job_scores, contacts; writes outbox via queue_review.enqueue and
        jobs.status), profiles/<name>.json, clients/<name>.json, writes out/cvs/<name>_<job_id>.pdf.
State:  a candidate is a job with status 'scored', reachability 'email_eligible', a VERIFIED contact
        address, and a latest real score >= min_score. Outcomes per candidate:
          queued    enqueued; the review window starts now
          retry     the model call failed or was unusable: status untouched, tried again next run
          failed    the model invented a CV claim, the CV could not be rendered, or the drafted email
                    failed check(): jobs.status = 'failed' with the reasons in gate_reason, never retried
Output: run() returns {"candidates", "queued", "retry", "failed", "refused"}; refused is None or the
        reason nothing was attempted. The CLI prints it as JSON; exit 0 always.

Nothing is attempted (and no model request is spent) while profiles/<name>.json has needs_confirmation
set: an unconfirmed profile must never reach an employer, and the sender would refuse it anyway.
"""
import argparse
import json
import logging
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:  # allow `python tools/prepare_outbox.py`
    sys.path.insert(0, str(ROOT))

from tools import db  # noqa: E402
from tools.draft_email import check, draft  # noqa: E402
from tools.models import ClientConfig, MasterProfile  # noqa: E402
from tools.queue_review import enqueue  # noqa: E402
from tools.render_cv import RenderError, render  # noqa: E402
from tools.tailor_cv import ClaimValidationError, TailorError, tailor  # noqa: E402

log = logging.getLogger("prepare_outbox")

MIN_SCORE = 60  # job_scores.score runs 0-100; below this the job is not worth an employer's inbox
OUT_DIR = ROOT / "out" / "cvs"


def candidates(conn, client: ClientConfig, min_score: int) -> list[dict]:
    """Jobs ready to prepare, best score first. Each dict is the job row plus score, rationale, address."""
    # Postgres cannot filter on a SELECT alias, so `address` is filtered in an outer query.
    rows = conn.execute(
        "SELECT * FROM ("
        " SELECT j.*, s.score AS score, s.rationale AS rationale, "
        "  (SELECT c.address FROM contacts c WHERE c.job_id = j.id AND c.confidence = 'verified' "
        "   ORDER BY c.id DESC LIMIT 1) AS address "
        " FROM jobs j JOIN job_scores s ON s.id = ("
        "  SELECT MAX(id) FROM job_scores WHERE job_id = j.id AND client = ? AND score IS NOT NULL) "
        " WHERE j.status = 'scored' AND j.reachability = 'email_eligible' AND s.score >= ? "
        "  AND NOT EXISTS (SELECT 1 FROM outbox o WHERE o.job_id = j.id AND o.client = ? "
        "                  AND o.status != 'rejected')"
        ") q WHERE address IS NOT NULL "
        "ORDER BY score DESC, id", (client.name, min_score, client.name)).fetchall()
    return [dict(r) for r in rows]


def _fail(conn, job_id: int, why: str) -> None:
    conn.execute("UPDATE jobs SET status = 'failed', gate_reason = ? WHERE id = ?", (why[:500], job_id))
    conn.commit()


def run(conn, client: ClientConfig, profile: MasterProfile | None = None, *, min_score: int = MIN_SCORE,
        limit: int | None = None, out_dir: Path | None = None, now: datetime | None = None,
        transport=None) -> dict:
    """Prepare up to `limit` (default: client.daily_cap) candidates. See the module docstring."""
    stats = {"candidates": 0, "queued": 0, "retry": 0, "failed": 0, "refused": None}
    if profile is None:
        try:
            profile = MasterProfile.load(ROOT / "profiles" / f"{client.name}.json")
        except Exception as exc:
            stats["refused"] = f"profile for {client.name} could not be read ({type(exc).__name__})"
            log.warning(stats["refused"])
            return stats
    if profile.needs_confirmation:
        stats["refused"] = (f"profile for {client.name} still has needs_confirmation set; "
                            "nothing is prepared until the CV data is confirmed")
        log.warning(stats["refused"])
        return stats
    out_dir = Path(out_dir) if out_dir else OUT_DIR
    now = now or datetime.now(timezone.utc)
    cap = client.daily_cap if limit is None else limit
    todo = candidates(conn, client, min_score)
    stats["candidates"] = len(todo)
    for job in todo[:max(cap, 0)]:
        jid = job["id"]
        try:
            try:
                tailored = tailor(conn, job, profile, transport=transport)
            except ClaimValidationError as exc:
                _fail(conn, jid, f"tailored CV rejected: {exc}")
                stats["failed"] += 1
                continue
            except TailorError as exc:
                log.warning("job %s: tailoring failed, will retry (%s)", jid, exc)
                stats["retry"] += 1
                continue
            try:
                pdf = render(tailored, out_dir / f"{client.name}_{jid}.pdf")
            except RenderError as exc:
                _fail(conn, jid, f"CV could not be rendered: {exc}")
                stats["failed"] += 1
                continue
            drafted = draft(conn, job, client, profile,
                            {"score": job["score"], "rationale": job["rationale"]}, transport=transport)
            if drafted is None:
                stats["retry"] += 1
                continue
            problems = check(drafted, job, client, profile=profile)
            if problems:
                _fail(conn, jid, "email draft failed checks: " + "; ".join(problems))
                stats["failed"] += 1
                continue
            enqueue(conn, jid, client, drafted["subject"], drafted["body"], str(pdf), job["address"],
                    now=now)
            stats["queued"] += 1
        except Exception as exc:  # one bad job must not stop the others; it stays 'scored'
            conn.rollback()
            log.error("job %s: unexpected %s: %s", jid, type(exc).__name__, exc)
            stats["retry"] += 1
    log.info("prepare run for %s: %s", client.name, stats)
    return stats


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Tailor, draft and queue applications for scored jobs.")
    ap.add_argument("--client", required=True)
    ap.add_argument("--min-score", type=int, default=MIN_SCORE)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--db", default=str(ROOT / "data" / "jobs.db"))
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    client = ClientConfig.load(ROOT / "clients" / f"{args.client}.json")
    conn = db.connect(Path(args.db))
    try:
        db.init_schema(conn)
        print(json.dumps(run(conn, client, min_score=args.min_score, limit=args.limit)))
    finally:
        conn.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
