import copy
import json
from dataclasses import asdict
from pathlib import Path

import pytest

from tools import db, llm
from tools.models import MasterProfile
from tools.tailor_cv import (SCHEMA, ClaimValidationError, TailorError, tailor,
                             validate_claims)


@pytest.fixture(autouse=True)
def _offline(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "test-key-not-real")
    monkeypatch.setattr(llm, "_sleep", lambda s: None)


@pytest.fixture
def profile():
    return MasterProfile(
        name="Ada Test", email="ada@example.com", phone="+234 800 000 0000",
        headline="AI engineer", summary="Builds LLM pipelines for 3 clients.",
        roles=[
            {"employer": "Acme Labs", "title": "ML Engineer", "start": "2021-03", "end": "2023-06",
             "bullets": ["Cut inference cost by 35% across 4 services", "Built a RAG search tool",
                         "Wrote Python data pipelines"]},
            {"employer": "Beta Works", "title": "Data Analyst", "start": "2019-01", "end": "2021-02",
             "bullets": ["Reported weekly KPIs to 12 managers", "Automated Excel reporting"]},
        ],
        projects=[{"name": "CV Bot", "description": "Tailors CVs using 1 LLM call", "stack": ["Python"]}],
        skills=["Python", "SQL", "LLM"],
        education=[{"degree": "BSc Computer Science", "school": "University of Aba", "year": "2018"}],
        links=["https://github.com/ada"], needs_confirmation=False)


@pytest.fixture
def conn(tmp_path):
    c = db.connect(tmp_path / "t.db")
    db.init_schema(c)
    return c


def _row(**kw):
    d = dict(id=1, title="AI Engineer", company="Acme", location=None, body="Python and LLM work",
             salary_text=None)
    d.update(kw)
    return d


def _ok(text):
    body = {"candidates": [{"content": {"parts": [{"text": text}]}}]}
    return lambda url, headers, payload, timeout: (200, body)


def _cv(profile):
    return copy.deepcopy(asdict(profile))


def _with(profile, **over):
    cv = _cv(profile)
    cv.update(over)
    return cv


def _reordered(profile):
    cv = _cv(profile)
    cv["roles"].reverse()
    cv["skills"].reverse()
    return json.dumps(cv)


def _with_skill(profile, skill):
    cv = _cv(profile)
    cv["skills"].append(skill)
    return json.dumps(cv)


def _with_shifted_dates(profile):
    cv = _cv(profile)
    cv["roles"][0]["start"] = "2018-01"
    return json.dumps(cv)


def _reworded_bullets(profile):
    cv = _cv(profile)
    cv["roles"][0]["bullets"] = ["Wrote Python data pipelines",
                                 "Developed retrieval-augmented search tooling",
                                 "Reduced inference spend 35% over 4 services"]
    return json.dumps(cv)


# --- the brief's six tests ---

def test_tailored_cv_keeps_only_profile_employers_and_dates(profile, conn):
    out = tailor(conn, _row(title="AI Engineer"), profile, transport=_ok(_reordered(profile)))
    assert {r["employer"] for r in out["roles"]} <= {r["employer"] for r in profile.roles}
    for r in out["roles"]:
        src = next(p for p in profile.roles if p["employer"] == r["employer"])
        assert (r["start"], r["end"]) == (src["start"], src["end"])


def test_invented_employer_is_reported_as_unsupported(profile):
    bad = {"roles": [{"employer": "NASA", "title": "Engineer", "start": "2020", "end": "2021"}]}
    assert any("NASA" in c for c in validate_claims(bad, profile))


def test_invented_employer_fails_the_run(profile, conn):
    with pytest.raises(ClaimValidationError):
        tailor(conn, _row(), profile, transport=_ok(
            '{"roles":[{"employer":"NASA","title":"x","start":"2020","end":"2021"}]}'))


def test_skill_not_in_profile_fails_the_run(profile, conn):
    with pytest.raises(ClaimValidationError):
        tailor(conn, _row(), profile, transport=_ok(_with_skill(profile, "Kubernetes")))


def test_altered_employment_dates_fail_the_run(profile, conn):
    with pytest.raises(ClaimValidationError):
        tailor(conn, _row(), profile, transport=_ok(_with_shifted_dates(profile)))


def test_reordering_and_rewording_bullets_is_allowed(profile, conn):
    out = tailor(conn, _row(), profile, transport=_ok(_reworded_bullets(profile)))
    assert out["roles"][0]["bullets"] != profile.roles[0]["bullets"]


# --- fail closed on the fields the brief does not list ---

def test_untouched_profile_is_valid(profile):
    assert validate_claims(_cv(profile), profile) == []


def _set_summary(cv):
    cv["summary"] = "Builds LLM pipelines for 30 clients."


@pytest.mark.parametrize("mutate,needle", [
    (lambda cv: cv.update(phone="+234 811 111 1111"), "phone"),
    (lambda cv: cv.update(email="other@example.com"), "email"),
    (lambda cv: cv.update(name="Someone Else"), "name"),
    (lambda cv: cv.update(headline="Principal AI Architect"), "headline"),
    (lambda cv: cv["education"].append({"degree": "PhD Machine Learning", "school": "MIT"}), "PhD"),
    (lambda cv: cv["education"][0].update(degree="MSc Computer Science"), "MSc"),
    (lambda cv: cv["projects"].append({"name": "Invented Project", "description": "x"}), "Invented"),
    (lambda cv: cv["projects"][0].update(stack=["Python", "Rust"]), "Rust"),
    (lambda cv: cv["projects"][0].update(description="Tailors CVs using 9 LLM calls"), "9"),
    (lambda cv: cv["links"].append("https://evil.example"), "evil"),
    (lambda cv: cv.update(needs_confirmation=True), "needs_confirmation"),
    (lambda cv: cv.update(certifications=["AWS Pro"]), "certifications"),
    (lambda cv: cv["roles"][0].update(title="CTO"), "CTO"),
    (lambda cv: cv["roles"][0].update(end="2024-01"), "2024-01"),
    (lambda cv: cv["roles"][0].update(location="London"), "location"),
    (_set_summary, "30"),
])
def test_fabrication_in_any_field_is_reported(profile, mutate, needle):
    cv = _cv(profile)
    mutate(cv)
    claims = validate_claims(cv, profile)
    assert claims and any(needle in c for c in claims)


def test_fabricated_metric_in_bullet_is_rejected(profile, conn):
    cv = _cv(profile)
    cv["roles"][0]["bullets"][1] = "Built a RAG search tool that improved throughput by 40%"
    with pytest.raises(ClaimValidationError):
        tailor(conn, _row(), profile, transport=_ok(json.dumps(cv)))


def test_number_from_another_role_may_not_migrate(profile):
    cv = _cv(profile)
    cv["roles"][1]["bullets"][0] = "Reported weekly KPIs to 35 managers"  # 35 belongs to Acme
    assert any("35" in c for c in validate_claims(cv, profile))


def test_number_tokens_must_match_exactly(profile):
    cv = _cv(profile)
    cv["roles"][0]["bullets"] = ["Reduced cost by 35.0% over 4 services"]
    assert validate_claims(cv, profile)  # 35.0 is not 35: fail closed
    cv["roles"][0]["bullets"] = ["Reduced cost by 35 percent over 4 services"]
    assert validate_claims(cv, profile) == []


def test_number_in_bullet_may_be_the_roles_own_year(profile):
    cv = _cv(profile)
    cv["roles"][0]["bullets"] = ["Since 2021 wrote Python data pipelines"]
    assert validate_claims(cv, profile) == []
    cv["roles"][0]["bullets"] = ["Since 2015 wrote Python data pipelines"]
    assert validate_claims(cv, profile)


def test_large_number_words_and_nonascii_digits_are_not_a_loophole(profile):
    cv = _cv(profile)
    cv["roles"][0]["bullets"] = ["Saved a million dollars"]
    assert validate_claims(cv, profile)
    cv["roles"][0]["bullets"] = ["Cut cost by ٣٥%"]  # Arabic-Indic 35 is in the source
    assert validate_claims(cv, profile) == []
    cv["roles"][0]["bullets"] = ["Cut cost by ٩٩%"]
    assert validate_claims(cv, profile)


def test_near_miss_employer_is_rejected_but_case_and_spacing_pass(profile):
    cv = _cv(profile)
    cv["roles"][0]["employer"] = "  ACME   labs "
    assert validate_claims(cv, profile) == []
    cv["roles"][0]["employer"] = "Acme Laboratories"
    assert validate_claims(cv, profile)
    cv["roles"][0]["employer"] = "Acme Labs Inc"
    assert validate_claims(cv, profile)


def test_title_cannot_be_swapped_between_roles_of_one_employer(profile):
    profile.roles.append({"employer": "Acme Labs", "title": "Intern", "start": "2020-01",
                          "end": "2020-12", "bullets": ["Filed reports"]})
    cv = _cv(profile)
    cv["roles"][0]["title"] = "Intern"  # Intern title on the ML Engineer dates
    assert validate_claims(cv, profile)


def test_malformed_shapes_fail_closed(profile):
    assert validate_claims("not a dict", profile)
    assert validate_claims({"roles": "oops"}, profile)
    assert validate_claims({"roles": ["oops"]}, profile)
    assert validate_claims({"skills": "Python"}, profile)
    assert validate_claims({"skills": [3]}, profile)
    assert validate_claims({"roles": [{"employer": "Acme Labs", "title": "ML Engineer",
                                       "start": "2021-03", "end": "2023-06", "bullets": "x"}]},
                           profile)


def test_validator_works_against_the_placeholder_profile():
    p = MasterProfile.load(Path(__file__).resolve().parent.parent / "profiles" / "joshua.json")
    assert validate_claims(_cv(p), p) == []
    assert validate_claims({"skills": ["Python"]}, p)  # the placeholder profile lists no skills
    assert validate_claims({"roles": [{"employer": "Acme", "title": "x", "start": "1", "end": "2"}]}, p)


# --- tailor() behaviour ---

def test_flag_comes_from_the_profile_not_the_model(profile, conn):
    profile.needs_confirmation = True
    cv = _cv(profile)
    del cv["needs_confirmation"]
    out = tailor(conn, _row(), profile, transport=_ok(json.dumps(cv)))
    assert out["needs_confirmation"] is True


def test_model_cannot_clear_needs_confirmation(profile):
    profile.needs_confirmation = True
    cv = _cv(profile)
    cv["needs_confirmation"] = False
    assert validate_claims(cv, profile)


def test_non_ok_llm_result_raises_tailor_error(profile, conn):
    with pytest.raises(TailorError) as exc:
        tailor(conn, _row(), profile, transport=lambda *a: (500, {"error": "boom"}))
    assert not isinstance(exc.value, ClaimValidationError)


def test_reply_that_is_not_an_object_raises(profile, conn):
    with pytest.raises(TailorError):
        tailor(conn, _row(), profile, transport=_ok("[1, 2]"))


def test_prompt_forbids_invention_and_contains_job_and_profile(profile, conn):
    seen = {}

    def transport(url, headers, payload, timeout):
        seen["prompt"] = json.dumps(payload)
        return _ok(_reordered(profile))(url, headers, payload, timeout)

    tailor(conn, _row(title="Prompt Check Role"), profile, transport=transport)
    assert "Prompt Check Role" in seen["prompt"] and "Acme Labs" in seen["prompt"]
    assert "NEVER" in seen["prompt"]


def test_claim_error_carries_the_claims(profile, conn):
    with pytest.raises(ClaimValidationError) as exc:
        tailor(conn, _row(), profile, transport=_ok(_with_skill(profile, "Kubernetes")))
    assert any("Kubernetes" in c for c in exc.value.claims)


# --- constrained headline tailoring ---

def test_headline_exact_match_passes(profile):
    assert validate_claims(_with(profile, headline=profile.headline), profile) == []


def test_headline_recombining_profile_words_passes(profile):
    # words from the headline, skills and role titles, with a connective and punctuation
    for h in ("ML Engineer & Python LLM", "Data Analyst and ML Engineer",
              "LLM / SQL | AI engineer, Python"):
        assert validate_claims(_with(profile, headline=h), profile) == [], h


def test_headline_with_a_word_not_in_the_profile_is_rejected(profile):
    claims = validate_claims(_with(profile, headline="Senior AI engineer"), profile)
    assert any("senior" in c for c in claims)


def test_headline_adding_years_of_experience_is_rejected(profile):
    claims = validate_claims(_with(profile, headline="AI engineer, 10 years"), profile)
    assert any("'10'" in c for c in claims) and any("years" in c for c in claims)
    assert validate_claims(_with(profile, headline="AI engineer 5x"), profile)
    assert validate_claims(_with(profile, headline="AI engineer ١٠"), profile)  # Arabic-Indic 10


def test_headline_number_allowed_only_if_in_profile_skills(profile):
    profile.skills.append("GPT-4")
    assert validate_claims(_with(profile, headline="GPT-4 engineer"), profile) == []
    assert validate_claims(_with(profile, headline="GPT-5 engineer"), profile)


def test_headline_non_text_is_rejected(profile):
    assert validate_claims(_with(profile, headline=["AI engineer"]), profile)


# --- completeness: "nothing to verify" must not mean "verified" ---

@pytest.mark.parametrize("cv_factory", [
    lambda p: {"roles": [], "skills": []},
    lambda p: {},
    lambda p: {"skills": ["Python"]},
    lambda p: {"roles": _cv(p)["roles"]},
    lambda p: {"name": "Ada Test"},
    lambda p: _with(p, roles=[]),
    lambda p: _with(p, skills=[]),
    lambda p: _with(p, headline=""),
    lambda p: _with(p, headline="   "),
    lambda p: _with(p, summary=""),
    lambda p: _with(p, projects=[]),
    lambda p: _with(p, education=[]),
    lambda p: _with(p, links=[]),
    lambda p: _with(p, projects=[], education=[], links=[]),
    lambda p: _with(p, roles=[dict(r, bullets=[]) for r in _cv(p)["roles"]]),
    lambda p: _with(p, roles=[{k: v for k, v in r.items() if k != "bullets"} for r in _cv(p)["roles"]]),
])
def test_empty_or_gutted_cv_is_rejected(profile, conn, cv_factory):
    cv = cv_factory(profile)
    assert validate_claims(cv, profile)
    with pytest.raises(ClaimValidationError):
        tailor(conn, _row(), profile, transport=_ok(json.dumps(cv)))


def test_missing_field_is_a_claim_not_a_fallback(profile):
    cv = _cv(profile)
    del cv["phone"]
    assert any("phone" in c and "missing" in c for c in validate_claims(cv, profile))


def test_keeping_at_least_half_the_roles_is_allowed(profile):
    cv = _cv(profile)
    cv["roles"] = cv["roles"][:1]  # 1 of 2
    assert validate_claims(cv, profile) == []
    profile.roles.append(dict(profile.roles[1], employer="Gamma Co"))
    cv = _cv(profile)
    cv["roles"] = cv["roles"][:1]  # 1 of 3: less than ceil(3/2) = 2
    assert any("at least 2" in c for c in validate_claims(cv, profile))
    cv["roles"] = cv["roles"] + _cv(profile)["roles"][1:2]
    assert validate_claims(cv, profile) == []


def test_duplicate_skills_and_bullets_are_rejected(profile):
    cv = _with(profile, skills=["Python", "python", "SQL"])
    assert any("more than once" in c for c in validate_claims(cv, profile))
    cv = _cv(profile)
    cv["roles"][0]["bullets"] = ["Built a RAG search tool", "built  a rag search tool"]
    assert any("more than once" in c for c in validate_claims(cv, profile))


def test_placeholder_profile_empty_lists_are_not_demanded():
    p = MasterProfile(
        name="Joshua Ihesiulo", email="j@example.com", phone="TODO", headline="TODO", summary="TODO",
        roles=[{"employer": "TODO", "title": "TODO", "start": "TODO", "end": "TODO", "bullets": ["TODO"]}],
        projects=[], skills=[], education=[], links=[], needs_confirmation=True)
    assert p.skills == [] and validate_claims(_cv(p), p) == []


def test_schema_required_matches_what_the_validator_enforces(profile):
    required = set(SCHEMA["required"])
    assert "needs_confirmation" not in required
    for field in _cv(profile):
        cv = _cv(profile)
        del cv[field]
        flagged = any(f"required field {field!r} is missing" in c for c in validate_claims(cv, profile))
        assert flagged == (field in required), field
