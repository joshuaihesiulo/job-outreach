import copy
import json
from dataclasses import asdict

import pytest

from tests.test_pipeline_e2e import (EMAIL_BODY, NOW, POSTING, client, conn, make_transport, profile,  # noqa: F401
                                     _offline)
from tools import normalize, prepare_outbox
from tools.prepare_outbox import candidates, run


def _ready(conn, score=85, verified=True, reachability="email_eligible", status="scored"):
    normalize.ingest(conn, [POSTING])
    # the contact stage would have renamed the company from the address domain; mimic that
    conn.execute("UPDATE jobs SET status = ?, reachability = ?, company = 'Zenithanalytics'",
                 (status, reachability))
    conn.execute("INSERT INTO job_scores (job_id, client, score, rationale) VALUES (1, 'ada', ?, 'fits')",
                 (score,))
    if verified is not None:
        conn.execute("INSERT INTO contacts (job_id, address, confidence) VALUES (1, 'careers@z.ng', ?)",
                     ("verified" if verified else "unverified",))
    conn.commit()


def _prepare(conn, client, profile, tmp_path, transport=None, **kw):
    return run(conn, client, profile, out_dir=tmp_path / "cvs", now=NOW,
               transport=transport or make_transport(profile, []), **kw)


def _gemini(text):
    return lambda url, headers, payload, timeout: (
        200, {"candidates": [{"content": {"parts": [{"text": text}]}}]}, {})


def test_only_scored_email_eligible_verified_jobs_above_the_bar_are_candidates(conn, client):
    _ready(conn)
    assert [j["id"] for j in candidates(conn, client, 60)] == [1]
    assert candidates(conn, client, 90) == []


@pytest.mark.parametrize("kw", [dict(verified=False), dict(verified=None), dict(reachability="digest_only"),
                                dict(status="email_eligible"), dict(score=10)])
def test_other_jobs_are_never_prepared(conn, client, profile, tmp_path, kw):
    _ready(conn, **kw)
    res = _prepare(conn, client, profile, tmp_path)
    assert res["candidates"] == 0 and res["queued"] == 0
    assert conn.execute("SELECT COUNT(*) FROM outbox").fetchone()[0] == 0


def test_a_fabricated_cv_claim_fails_the_job_and_queues_nothing(conn, client, profile, tmp_path):
    _ready(conn)
    cv = copy.deepcopy(asdict(profile))
    cv["skills"].append("Kubernetes")
    res = _prepare(conn, client, profile, tmp_path, transport=_gemini(json.dumps(cv)))
    assert res["failed"] == 1 and res["queued"] == 0
    assert conn.execute("SELECT status FROM jobs").fetchone()[0] == "failed"
    assert conn.execute("SELECT COUNT(*) FROM outbox").fetchone()[0] == 0


def test_a_model_outage_leaves_the_job_to_retry(conn, client, profile, tmp_path):
    _ready(conn)
    res = _prepare(conn, client, profile, tmp_path, transport=lambda *a: (500, {"error": "down"}, {}))
    assert res["retry"] == 1 and res["failed"] == 0
    assert conn.execute("SELECT status FROM jobs").fetchone()[0] == "scored"


def test_an_unsendable_draft_fails_the_job(conn, client, profile, tmp_path):
    _ready(conn)
    base = make_transport(profile, [])

    def transport(url, headers, payload, timeout):
        if "Write a short application email" in payload["contents"][0]["parts"][0]["text"]:
            bad = json.dumps({"subject": "Application: AI Engineer", "body": EMAIL_BODY + " [LINK]"})
            return 200, {"candidates": [{"content": {"parts": [{"text": bad}]}}]}, {}
        return base(url, headers, payload, timeout)

    res = _prepare(conn, client, profile, tmp_path, transport=transport)
    assert res["failed"] == 1 and "placeholder" in conn.execute("SELECT gate_reason FROM jobs").fetchone()[0]


def test_limit_caps_how_many_are_prepared(conn, client, profile, tmp_path):
    _ready(conn)
    assert _prepare(conn, client, profile, tmp_path, limit=0)["queued"] == 0
    assert _prepare(conn, client, profile, tmp_path, limit=1)["queued"] == 1


def test_default_profile_is_read_from_profiles_dir_and_refused_when_missing(conn, client, tmp_path, monkeypatch):
    monkeypatch.setattr(prepare_outbox, "ROOT", tmp_path)
    assert run(conn, client)["refused"]
