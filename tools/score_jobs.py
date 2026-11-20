"""Rank gate survivors by keyword overlap, then score job-fit with the LLM, in batches.

Usage:  python tools/score_jobs.py --client joshua [--db PATH] [--cap N]

.env variables: the key of the provider that config/model_routing.json routes "score_job" to
        (GROQ_API_KEY as shipped). A missing key fails every batch; jobs stay retriable.
Files:  data/jobs.db (reads jobs; writes job_scores and jobs.status; llm.complete writes
        model_calls), clients/<client>.json, profiles/<client>.json.
State:  only jobs with status email_eligible or digest_only are candidates. gated_out jobs are
        never sent to the model. A scored job becomes status "scored" and is not scored again.
        A job whose batch failed, or that the model left out of its reply, keeps its status
        and is retried next run.
Output: prints {"candidates", "cap", "scored", "retry_next_run"}. Exit 0 always.

Cost control: this is the only stage that calls a model for many items, and free-tier request
quotas are small. So (1) BATCH_SIZE jobs share one request, and (2) the default cap is derived
from llm.route("score_job"): the requests still unspent today (counting every call, retries
included, against both the task's own budget and the budget shared with other tasks on the same
model, e.g. extract_contact) times BATCH_SIZE jobs. The loop re-checks the remaining requests
before every batch and stops when they run out.
"""
import argparse
import json
import logging
import math
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:  # allow `python tools/score_jobs.py`
    sys.path.insert(0, str(ROOT))

from tools import db, llm  # noqa: E402
from tools.models import ClientConfig, MasterProfile  # noqa: E402

log = logging.getLogger("score_jobs")

TASK = "score_job"
BATCH_SIZE = 10               # jobs per model request: N jobs cost ceil(N / 10) requests
SCORABLE_STATUSES = ("email_eligible", "digest_only")
BODY_CHARS = 700              # per job, keeps a 10-job prompt small enough for free-tier TPM
TITLE_WEIGHT = 2              # a title/skill term in the job title counts double
FALLBACK_DAILY_REQUESTS = 20  # used only when the route declares no budget at all

SCHEMA = {
    "type": "object",
    "properties": {"scores": {"type": "array", "items": {
        "type": "object",
        "properties": {"job_id": {"type": "integer"}, "score": {"type": "integer"},
                       "rationale": {"type": "string"}},
        "required": ["job_id", "score", "rationale"]}}},
    "required": ["scores"],
}


def prefilter(jobs: list[dict], client: ClientConfig, cap: int) -> list[dict]:
    """At most `cap` jobs, best keyword overlap first; ties keep their input order."""
    terms = [t.lower() for t in [*client.titles, *client.skills] if t.strip()]

    def overlap(job: dict) -> int:
        title, body = (job.get("title") or "").lower(), (job.get("body") or "").lower()
        return sum(TITLE_WEIGHT * (t in title) + (t in body) for t in terms)

    return sorted(jobs, key=lambda j: -overlap(j))[:max(cap, 0)]


def _requests_remaining(conn) -> int | None:
    """Requests this task may still spend today, or None if the route sets no budget."""
    r = llm.route(TASK)
    today = datetime.now(timezone.utc).date().isoformat()

    def used(tasks: list[str]) -> int:
        marks = ",".join("?" * len(tasks))
        return conn.execute(f"SELECT COUNT(*) FROM model_calls WHERE created_at >= ? AND task IN ({marks})",
                            (today, *tasks)).fetchone()[0]

    left = []
    if r["daily_request_budget"] is not None:
        left.append(r["daily_request_budget"] - used([TASK]))
    if r["shared_daily_request_budget"] is not None:  # the pool score_job shares with extract_contact
        left.append(r["shared_daily_request_budget"] - used([TASK, *r["shared_with"]]))
    return max(min(left), 0) if left else None


def effective_cap(conn) -> int:
    """Default number of jobs to score today: remaining request budget x BATCH_SIZE."""
    remaining = _requests_remaining(conn)
    return (FALLBACK_DAILY_REQUESTS if remaining is None else remaining) * BATCH_SIZE


def _job_view(job: dict) -> dict:
    return {"job_id": job["id"], "title": job.get("title"), "company": job.get("company"),
            "location": job.get("location"), "salary": job.get("salary_text"),
            "description": (job.get("body") or "")[:BODY_CHARS]}


def _prompt(jobs: list[dict], client: ClientConfig, profile: MasterProfile) -> str:
    candidate = {"headline": profile.headline, "summary": profile.summary,
                 "skills": sorted({*profile.skills, *client.skills}),
                 "target_titles": client.titles, "work_modes": client.work_modes}
    return (
        "You rate how well job postings fit one candidate. For EACH job below give an integer "
        "score from 0 (no fit) to 100 (ideal fit) and a one-sentence rationale. Judge role "
        "and skill match only; do not invent facts about the candidate.\n"
        "Return one entry per job, using the job_id given, in the form "
        '{"scores": [{"job_id": int, "score": int, "rationale": str}]}.\n\n'
        f"CANDIDATE: {json.dumps(candidate)}\n\n"
        # JOBS_JSON must stay on one line: it is the machine-readable section of the prompt.
        f"JOBS_JSON:\n{json.dumps([_job_view(j) for j in jobs])}\n")


def _entry(item, wanted: set[int]) -> tuple[int, dict] | None:
    """(job_id, {"score", "rationale"}) for a well-formed reply entry for a requested job."""
    if not isinstance(item, dict):
        return None
    job_id, score, why = item.get("job_id"), item.get("score"), item.get("rationale")
    if isinstance(job_id, bool) or job_id not in wanted:
        return None
    if isinstance(score, bool) or not isinstance(score, (int, float)) or not math.isfinite(score):
        return None
    if not isinstance(why, str) or not why.strip():
        return None
    return job_id, {"score": max(0, min(100, int(round(score)))), "rationale": why.strip()}


def score_batch(conn, jobs: list[dict], client: ClientConfig, profile: MasterProfile, *,
                transport=None) -> dict[int, dict]:
    """One model request for `jobs`. Returns {job_id: {"score", "rationale"}} for the jobs the
    reply scored well-formedly; empty when the call failed. Never raises on a model failure."""
    if not jobs:
        return {}
    res = llm.complete(conn, TASK, _prompt(jobs, client, profile), json_schema=SCHEMA,
                       transport=transport)
    if not res["ok"]:
        log.warning("score batch of %d failed: %s", len(jobs), res["error"])
        return {}
    items = (res.get("data") or {}).get("scores")
    wanted = {j["id"] for j in jobs}
    out: dict[int, dict] = {}
    for item in items if isinstance(items, list) else []:
        parsed = _entry(item, wanted)
        if parsed:
            out.setdefault(parsed[0], parsed[1])
    return out


def score_one(conn, job: dict, client: ClientConfig, profile: MasterProfile, *,
              transport=None) -> dict | None:
    """Score a single job (a batch of one): {"score": 0-100, "rationale": str}, or None when
    the model call failed or its reply did not score this job."""
    return score_batch(conn, [job], client, profile, transport=transport).get(job["id"])


def run(conn, client: ClientConfig, profile: MasterProfile, cap: int | None = None, *,
        transport=None) -> dict:
    """Score the best `cap` gate survivors (default: effective_cap(conn)), BATCH_SIZE per request."""
    marks = ",".join("?" * len(SCORABLE_STATUSES))
    candidates = [dict(r) for r in conn.execute(
        f"SELECT * FROM jobs WHERE status IN ({marks}) ORDER BY id", SCORABLE_STATUSES)]
    cap = effective_cap(conn) if cap is None else cap
    chosen = prefilter(candidates, client, cap)
    model = llm.route(TASK)["model"]
    scored = retry = 0
    for i in range(0, len(chosen), BATCH_SIZE):
        batch = chosen[i:i + BATCH_SIZE]
        remaining = _requests_remaining(conn)
        if remaining is not None and remaining <= 0:
            log.warning("score_job request budget spent; %d job(s) wait for the next run",
                        len(chosen) - i)
            retry += len(chosen) - i
            break
        results = score_batch(conn, batch, client, profile, transport=transport)
        now = datetime.now(timezone.utc).isoformat()
        for job in batch:
            result = results.get(job["id"])
            if result is None:
                retry += 1  # status untouched: the gate's verdict survives and the job is retried
                continue
            conn.execute("INSERT INTO job_scores (job_id, client, score, rationale, model, created_at)"
                         " VALUES (?, ?, ?, ?, ?, ?)",
                         (job["id"], client.name, result["score"], result["rationale"], model, now))
            conn.execute("UPDATE jobs SET status = 'scored' WHERE id = ?", (job["id"],))
            scored += 1
        conn.commit()
    return {"candidates": len(candidates), "cap": cap, "scored": scored, "retry_next_run": retry}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Score gate survivors for job fit with the LLM.")
    ap.add_argument("--client", required=True, help="client name (clients/<name>.json)")
    ap.add_argument("--db", default=str(ROOT / "data" / "jobs.db"))
    ap.add_argument("--cap", type=int, default=None,
                    help="max jobs to score (default: derived from the route's request budget)")
    args = ap.parse_args(argv)
    client = ClientConfig.load(ROOT / "clients" / f"{args.client}.json")
    profile = MasterProfile.load(ROOT / "profiles" / f"{args.client}.json")
    conn = db.connect(Path(args.db))
    try:
        db.init_schema(conn)
        print(json.dumps(run(conn, client, profile, args.cap)))
    finally:
        conn.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
