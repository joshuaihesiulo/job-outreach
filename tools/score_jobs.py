"""Rank gate survivors by keyword overlap, then score job-fit with the LLM, in batches.

Usage:  python tools/score_jobs.py --client joshua [--db PATH] [--cap N]

.env variables: the key of the provider that config/model_routing.json routes "score_job" to
        (GROQ_API_KEY as shipped). A missing key fails every batch; jobs stay retriable.
Files:  data/jobs.db (reads jobs; writes job_scores and jobs.status; llm.complete writes
        model_calls), clients/<client>.json, profiles/<client>.json.
State:  only jobs with status email_eligible or digest_only are candidates. gated_out jobs are
        never sent to the model. A scored job becomes status "scored" and is not scored again.
        A job whose batch failed, or that the model left out of its reply, keeps its status
        and is retried next run. When the model answered but omitted or malformed a job, that
        is one failed attempt, recorded as a job_scores row with score NULL; after
        MAX_SCORE_ATTEMPTS of them the job is demoted to digest_only (gate_reason says so) and
        never offered to the model again. Provider failures do not count as attempts.
Output: prints {"candidates", "cap", "scored", "retry_next_run", "demoted"}. retry_next_run is
        every candidate left unscored this run (failed, over the cap, or past the budget).
        Exit 0 always.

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
import re
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:  # allow `python tools/score_jobs.py`
    sys.path.insert(0, str(ROOT))

from tools import db, llm  # noqa: E402
from tools.analyze_jd import analyze  # noqa: E402
from tools.models import ClientConfig, MasterProfile  # noqa: E402

log = logging.getLogger("score_jobs")

TASK = "score_job"
BATCH_SIZE = 10               # jobs per model request: N jobs cost ceil(N / 10) requests
SCORABLE_STATUSES = ("email_eligible", "digest_only")
HEAD_CHARS = 300              # start of the posting sent to the model
REQ_CHARS = 500               # excerpt from the requirements section (~800 chars per job in all)
REQ_MARKER = re.compile(r"requirements?|qualifications?|skills|you have|must have", re.I)
MAX_SCORE_ATTEMPTS = 3        # answered-but-unscored tries before a job is demoted
TITLE_WEIGHT = 2              # a term in the job title counts double
_STOPWORDS = {"a", "an", "and", "the", "of", "for", "in", "to", "at", "or"}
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


def prefilter(jobs: list[dict], client: ClientConfig, cap: int,
              profile: MasterProfile | None = None) -> list[dict]:
    """At most `cap` jobs: email_eligible ones first (only they can ever be emailed, so they must not
    be crowded out of a small daily quota), then best keyword overlap. With a `profile`, the
    deterministic JD analysis (tools/analyze_jd.py) breaks overlap ties by required/preferred skill
    match and sends dealbreaker postings (clearance, far-too-senior) to the back so they do not
    spend LLM quota. Ties keep their input order."""
    # Titles contribute their words ("AI Engineer" -> ai, engineer); skills match as phrases.
    words = {w for t in client.titles for w in re.findall(r"\w+", t.lower()) if w not in _STOPWORDS}
    phrases = {s.lower().strip() for s in client.skills if s.strip()}
    patterns = [re.compile(r"(?<!\w)" + re.escape(t) + r"(?!\w)") for t in sorted(words | phrases)]

    def overlap(job: dict) -> int:
        title, body = (job.get("title") or "").lower(), (job.get("body") or "").lower()
        return sum(TITLE_WEIGHT * bool(p.search(title)) + bool(p.search(body)) for p in patterns)

    def fit(job: dict) -> tuple[bool, int]:
        if profile is None:
            return False, 0
        a = analyze(job, client, profile)
        return bool(a.dealbreakers), -a.match

    def key(j: dict):
        blocked, neg_match = fit(j)
        return (j.get("status") == "digest_only", blocked, -overlap(j), neg_match)

    return sorted(jobs, key=key)[:max(cap, 0)]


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


def excerpt(body: str) -> str:
    """The head of the posting plus ~REQ_CHARS around its requirements section (or the text
    right after the head when no marker is found). Whole body if it is already short."""
    body = body or ""
    if len(body) <= HEAD_CHARS + REQ_CHARS:
        return body
    marker = REQ_MARKER.search(body, HEAD_CHARS)
    start = marker.start() if marker else HEAD_CHARS
    return body[:HEAD_CHARS] + " [...] " + body[start:start + REQ_CHARS]


def _job_view(job: dict) -> dict:
    return {"job_id": job["id"], "title": job.get("title"), "company": job.get("company"),
            "location": job.get("location"), "salary": job.get("salary_text"),
            "description": excerpt(job.get("body"))}


def _prompt(jobs: list[dict], client: ClientConfig, profile: MasterProfile) -> str:
    candidate = {"headline": profile.headline, "summary": profile.summary,
                 "skills": sorted({*profile.skills, *client.skills}),
                 "target_titles": client.titles, "work_modes": client.work_modes}
    return (
        "You rate how well job postings fit one candidate. For EACH job below give an integer "
        "score from 0 (no fit) to 100 (ideal fit) and a one-sentence rationale. Judge role "
        "and skill match only; do not invent facts about the candidate. Descriptions are "
        "truncated excerpts: a requirement that is not mentioned is NOT evidence of a poor fit.\n"
        "Return one entry per job, using the job_id given, in the form "
        '{"scores": [{"job_id": int, "score": int, "rationale": str}]}.\n\n'
        f"CANDIDATE: {json.dumps(candidate, ensure_ascii=False)}\n\n"
        # JOBS_JSON must stay on one line: it is the machine-readable section of the prompt.
        f"JOBS_JSON:\n{json.dumps([_job_view(j) for j in jobs], ensure_ascii=False)}\n")


def _entry(item, wanted: set[int]) -> tuple[int, dict] | None:
    """(job_id, {"score", "rationale"}) for a well-formed reply entry for a requested job."""
    if not isinstance(item, dict):
        return None
    job_id, score, why = item.get("job_id"), item.get("score"), item.get("rationale")
    if not isinstance(job_id, int) or isinstance(job_id, bool) or job_id not in wanted:
        return None
    if isinstance(score, bool) or not isinstance(score, (int, float)):
        return None
    if not isinstance(why, str) or not why.strip():
        return None
    try:  # hostile numbers (10**400, NaN) must drop the entry, never abort the run
        if not math.isfinite(score):
            return None
        score = max(0, min(100, int(round(score))))
    except (TypeError, ValueError, OverflowError):
        return None
    return job_id, {"score": score, "rationale": why.strip()}


def _ask(conn, jobs: list[dict], client: ClientConfig, profile: MasterProfile,
         transport) -> tuple[dict[int, dict], bool]:
    """(results, answered). answered is False when the provider call itself failed."""
    if not jobs:
        return {}, True
    res = llm.complete(conn, TASK, _prompt(jobs, client, profile), json_schema=SCHEMA,
                       transport=transport)
    if not res["ok"]:
        log.warning("score batch of %d failed: %s", len(jobs), res["error"])
        return {}, False
    items = (res.get("data") or {}).get("scores")
    wanted = {j["id"] for j in jobs}
    out: dict[int, dict] = {}
    for item in items if isinstance(items, list) else []:
        parsed = _entry(item, wanted)
        if parsed:
            out.setdefault(parsed[0], parsed[1])
    return out, True


def score_batch(conn, jobs: list[dict], client: ClientConfig, profile: MasterProfile, *,
                transport=None) -> dict[int, dict]:
    """One model request for `jobs`. Returns {job_id: {"score", "rationale"}} for the jobs the
    reply scored well-formedly; empty when the call failed. Never raises on a model failure."""
    return _ask(conn, jobs, client, profile, transport)[0]


def score_one(conn, job: dict, client: ClientConfig, profile: MasterProfile, *,
              transport=None) -> dict | None:
    """Score a single job (a batch of one): {"score": 0-100, "rationale": str}, or None when
    the model call failed or its reply did not score this job."""
    return score_batch(conn, [job], client, profile, transport=transport).get(job["id"])


def _record_failed_attempt(conn, job: dict, client: ClientConfig, model: str, now: str) -> bool:
    """Log one answered-but-unscored attempt (job_scores row, score NULL). True if the job has
    now used up MAX_SCORE_ATTEMPTS and was demoted to digest_only."""
    conn.execute("INSERT INTO job_scores (job_id, client, score, rationale, model, created_at)"
                 " VALUES (?, ?, NULL, 'model reply did not score this job', ?, ?)",
                 (job["id"], client.name, model, now))
    tries = conn.execute("SELECT COUNT(*) FROM job_scores WHERE job_id = ? AND client = ?"
                         " AND score IS NULL", (job["id"], client.name)).fetchone()[0]
    if tries < MAX_SCORE_ATTEMPTS:
        return False
    conn.execute("UPDATE jobs SET status = 'digest_only', gate_reason = ? WHERE id = ?",
                 (f"score_failed: model did not score it in {tries} attempts", job["id"]))
    return True


def run(conn, client: ClientConfig, profile: MasterProfile, cap: int | None = None, *,
        transport=None) -> dict:
    """Score the best `cap` gate survivors (default: effective_cap(conn)), BATCH_SIZE per request."""
    marks = ",".join("?" * len(SCORABLE_STATUSES))
    candidates = [dict(r) for r in conn.execute(
        f"SELECT * FROM jobs WHERE status IN ({marks}) AND id NOT IN ("
        " SELECT job_id FROM job_scores WHERE client = ? AND score IS NULL"
        " GROUP BY job_id HAVING COUNT(*) >= ?) ORDER BY id",
        (*SCORABLE_STATUSES, client.name, MAX_SCORE_ATTEMPTS))]
    cap = effective_cap(conn) if cap is None else cap
    chosen = prefilter(candidates, client, cap, profile)
    if candidates and not chosen:
        log.warning("score_job request budget is spent; %d job(s) wait for the next run",
                    len(candidates))
    model = llm.route(TASK)["model"]
    scored = demoted = 0
    for i in range(0, len(chosen), BATCH_SIZE):
        batch = chosen[i:i + BATCH_SIZE]
        remaining = _requests_remaining(conn)
        if remaining is not None and remaining <= 0:
            log.warning("score_job request budget spent; %d job(s) wait for the next run",
                        len(chosen) - i)
            break
        results, answered = _ask(conn, batch, client, profile, transport)
        now = datetime.now(timezone.utc).isoformat()
        for job in batch:
            result = results.get(job["id"])
            if result is not None:
                conn.execute("INSERT INTO job_scores (job_id, client, score, rationale, model, created_at)"
                             " VALUES (?, ?, ?, ?, ?, ?)",
                             (job["id"], client.name, result["score"], result["rationale"], model, now))
                conn.execute("UPDATE jobs SET status = 'scored' WHERE id = ?", (job["id"],))
                scored += 1
            elif answered:  # the model replied but skipped or garbled this job
                demoted += _record_failed_attempt(conn, job, client, model, now)
            # else: provider failure, status untouched, the job is simply retried next run
        conn.commit()
    return {"candidates": len(candidates), "cap": cap, "scored": scored,
            "retry_next_run": len(candidates) - scored - demoted, "demoted": demoted}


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
