from datetime import date

import pytest

from tools.analyze_jd import analyze
from tools.models import ClientConfig, MasterProfile


@pytest.fixture
def client():
    return ClientConfig(
        name="joshua", email="j@example.com", titles=["AI Engineer"], skills=["python", "llm", "n8n"],
        salary_floor_ngn_monthly=1, locations=["Nigeria"], work_auth=["Nigeria"], work_modes=["remote"],
        blocklist=[], daily_cap=5, review_window_hours=3, tone="x", requires_operator_approval=False)


@pytest.fixture
def profile():
    return MasterProfile(
        name="J", email="j@example.com", phone="1", headline="h", summary="s",
        roles=[{"employer": "Independent", "title": "Dev", "start": "2023-01", "end": "Present"}],
        projects=[], skills=["Python", "React.js", "LangChain", "JavaScript (ES6+)"], education=[],
        links=[], needs_confirmation=False)


def _job(body, title="AI Engineer"):
    return {"title": title, "body": body, "location": None}


def test_required_and_preferred_are_split_by_language(client, profile):
    a = analyze(_job("Requirements:\n- Python and SQL\nNice to have:\n- LangChain, Docker"), client, profile)
    assert set(a.required) == {"python", "sql"}
    assert set(a.preferred) == {"langchain", "docker"}


def test_match_is_70_30_weighted_and_only_counts_what_the_candidate_has(client, profile):
    a = analyze(_job("Requirements:\n- Python, SQL\nNice to have:\n- LangChain, Docker"), client, profile)
    assert a.match == round(0.7 * 50 + 0.3 * 50)
    assert a.matched == ["python", "langchain"] and set(a.missing) == {"sql", "docker"}


def test_aliases_and_word_boundaries(client, profile):
    a = analyze(_job("We use React.js and JavaScript daily, not Java."), client, profile)
    assert "react" in a.matched and "javascript" in a.matched and "java" in a.missing


def test_required_wins_when_a_skill_is_in_both_sections(client, profile):
    a = analyze(_job("Must have: Python\nBonus: Python, Docker"), client, profile)
    assert a.required == ["python"] and a.preferred == ["docker"]


def test_no_known_skills_means_zero_match_not_a_crash(client, profile):
    a = analyze(_job("Cook meals for a large restaurant."), client, profile)
    assert a.match == 0 and a.matched == [] and a.dealbreakers == []


def test_only_preferred_skills_are_not_penalised_by_an_empty_required_block(client, profile):
    a = analyze(_job("Bonus points for Python."), client, profile)
    assert a.match == 100


def test_dealbreakers_and_red_flags(client, profile):
    a = analyze(_job("Active security clearance required. We need a rockstar who can wear many hats."),
                client, profile)
    assert a.dealbreakers == ["security clearance"]
    assert set(a.red_flags) == {"rockstar", "wear many hats"}


def test_years_gap_is_a_dealbreaker_only_when_far_below(client, profile, monkeypatch):
    import tools.analyze_jd as m
    monkeypatch.setattr(m, "_today", lambda: date(2026, 1, 1))  # candidate has ~3 years
    assert analyze(_job("8+ years of experience with Python"), client, profile).dealbreakers
    assert not analyze(_job("4 years of experience with Python"), client, profile).dealbreakers
    assert analyze(_job("8+ years of experience"), client, profile).min_years == 8


def test_unknown_candidate_years_never_create_a_dealbreaker(client, profile):
    profile.roles = []
    assert not analyze(_job("10 years of experience"), client, profile).dealbreakers


# --- wiring ---

def test_prefilter_pushes_dealbreaker_postings_behind_equal_ones(client, profile):
    from tools.score_jobs import prefilter
    rows = [{"id": 1, "title": "AI Engineer", "body": "Python. Security clearance required."},
            {"id": 2, "title": "AI Engineer", "body": "Python."}]
    assert [r["id"] for r in prefilter(rows, client, cap=2, profile=profile)] == [2, 1]
    assert [r["id"] for r in prefilter(rows, client, cap=2)] == [1, 2]  # no profile: old behaviour


def test_tailor_prompt_lists_only_profile_skills_in_posting_order(profile):
    from tools.tailor_cv import _prompt
    p = _prompt(_job("Requirements: LangChain, Docker, Python"), profile)
    line = p.split("PRIORITY_SKILLS: ", 1)[1].split("\n", 1)[0]
    assert line == '["LangChain", "Python"]'  # Docker is a gap: never offered; spelling is the profile's


def test_email_prompt_names_strongest_matches(client, profile):
    from tools.draft_email import _prompt
    p = _prompt({"title": "AI Engineer", "company": "Acme", "body": "Must have: Python"}, client, profile,
                {"rationale": "fits"})
    assert 'STRONGEST_MATCHES' in p and '["Python"]' in p
