import json

import pytest

from tools import db, llm
from tools.draft_email import check, draft
from tools.models import ClientConfig, MasterProfile

POSTING = ("We are hiring an AI Engineer to build retrieval pipelines for our support team. "
           "You will ship Python services and own evaluation of the LLM answers.")


@pytest.fixture(autouse=True)
def _offline(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "test-key-not-real")
    monkeypatch.setattr(llm, "_sleep", lambda s: None)


@pytest.fixture
def client():
    return ClientConfig(name="ada", email="ada@example.com", titles=["AI Engineer"], skills=[],
                        salary_floor_ngn_monthly=0, locations=[], work_auth=[], work_modes=[],
                        blocklist=[], daily_cap=5, review_window_hours=3,
                        tone="Concise, warm and professional.", requires_operator_approval=False)


@pytest.fixture
def profile():
    return MasterProfile(
        name="Ada Test", email="ada@example.com", phone="+234 800 000 0000",
        headline="AI engineer", summary="Builds LLM pipelines.",
        roles=[{"employer": "Acme Labs", "title": "ML Engineer", "start": "2021-03",
                "end": "2023-06", "bullets": ["Built a RAG search tool"]}],
        projects=[], skills=["Python"], education=[],
        links=["https://github.com/ada", "linkedin.com/in/ada"], needs_confirmation=False)


@pytest.fixture
def conn(tmp_path):
    c = db.connect(tmp_path / "t.db")
    db.init_schema(c)
    return c


def _row(**kw):
    d = dict(id=1, title="AI Engineer", company="Acme", location=None, body=POSTING,
             source_url="https://jobs.example.com/p/1", salary_text=None)
    d.update(kw)
    return d


def _score():
    return {"score": 8, "rationale": "Strong Python and RAG match."}


def _ok(payload):
    body = {"candidates": [{"content": {"parts": [{"text": json.dumps(payload)}]}}]}
    return lambda url, headers, p, timeout: (200, body)


def _http_error(status):
    return lambda url, headers, p, timeout: (status, {"error": {"message": "nope"}})


def _body_naming(company):
    return (f"Dear {company} team,\n\nI saw that you are hiring an AI Engineer to build retrieval "
            "pipelines for your support team. At Acme Labs I built a RAG search tool in Python "
            "that answers questions from internal documents, which is close to the evaluation "
            "work you describe. I would enjoy talking about how I could help your team ship it "
            f"reliably, and I am excited about {company}.\n\nBest regards,\nAda Test")


def _good_draft_dict(company="Acme", title="AI Engineer"):
    return {"subject": f"Application for {title} at {company}", "body": _body_naming(company)}


def _good_draft():
    return _good_draft_dict()


def test_draft_returns_subject_and_body(conn, client, profile):
    d = draft(conn, _row(company="Acme", title="AI Engineer"), client, profile,
              _score(), transport=_ok(_good_draft()))
    assert d["subject"].strip() and len(d["body"].split()) >= 60


def test_draft_prompt_carries_posting_rationale_tone_and_profile(conn, client, profile):
    seen = {}

    def spy(url, headers, p, timeout):
        seen["prompt"] = json.dumps(p)
        return _ok(_good_draft())(url, headers, p, timeout)
    draft(conn, _row(), client, profile, _score(), transport=spy)
    for needle in ("retrieval pipelines", "Strong Python and RAG match", "warm and professional",
                   "Acme Labs"):
        assert needle in seen["prompt"]


def test_check_rejects_unfilled_placeholders(client):
    assert check({"subject": "Application", "body": "Dear [Hiring Manager], I ..."},
                 _row(), client)


@pytest.mark.parametrize("marker", ["[Your Name]", "{{company}}", "TODO fix this", "<Company>"])
def test_check_rejects_each_placeholder_form(client, marker):
    d = _good_draft_dict()
    d["body"] += f"\n{marker}"
    assert any("placeholder" in p.lower() for p in check(d, _row(), client))


def test_check_rejects_body_that_never_names_the_company(client):
    assert any("company" in p.lower() for p in
               check({"subject": "Application for AI Engineer",
                      "body": "I am a strong fit for this role. " * 20}, _row(company="Acme"), client))


def test_check_rejects_subject_missing_the_role_title(client):
    assert check({"subject": "Job application", "body": _body_naming("Acme")},
                 _row(company="Acme", title="AI Engineer"), client)


def test_check_passes_a_specific_draft(client):
    assert check(_good_draft_dict(company="Acme", title="AI Engineer"),
                 _row(company="Acme", title="AI Engineer"), client) == []


def test_check_rejects_short_body(client):
    d = {"subject": "AI Engineer at Acme", "body": "Dear Acme team, hire me.\n\nAda Test"}
    assert any("words" in p for p in check(d, _row(), client))


def test_check_rejects_wrong_signoff(client):
    d = _good_draft_dict()
    d["body"] = d["body"].replace("Ada Test", "Someone Else")
    assert any("signoff" in p.lower() for p in check(d, _row(), client))


def test_signoff_uses_the_profiles_full_name_when_given(client, profile):
    d = _good_draft_dict()
    d["body"] = d["body"].replace("Ada Test", "Ada")
    assert check(d, _row(), client) == []
    assert any("signoff" in p.lower() for p in check(d, _row(), client, profile=profile))


def test_check_rejects_any_tracking_pixel_or_image_beacon(client):
    assert check({"subject": "Application for AI Engineer at Acme",
                  "body": _body_naming("Acme") + '<img src="https://t.example/x.gif">'},
                 _row(company="Acme", title="AI Engineer"), client)


def test_check_rejects_img_tag_even_with_allowed_host(client, profile):
    d = _good_draft_dict()
    d["body"] += '\n<IMG src="https://github.com/ada/x.png">'
    assert any("img" in p.lower() for p in check(d, _row(), client, profile=profile))


def test_profile_link_url_is_permitted(client, profile):
    d = _good_draft_dict()
    d["body"] = d["body"].replace("Best regards,",
                                  "My work: https://github.com/ada/rag-tool and "
                                  "www.linkedin.com/in/ada\n\nBest regards,")
    assert check(d, _row(), client, profile=profile) == []


def test_posting_own_url_is_permitted(client, profile):
    d = _good_draft_dict()
    d["body"] = d["body"].replace("Best regards,", "Posting: https://jobs.example.com/p/1\n\nBest regards,")
    assert check(d, _row(), client, profile=profile) == []


def test_unrelated_external_url_is_rejected(client, profile):
    d = _good_draft_dict()
    d["body"] = d["body"].replace("Best regards,", "See https://t.example/track?id=9\n\nBest regards,")
    assert any("url" in p.lower() for p in check(d, _row(), client, profile=profile))


def test_profile_link_not_permitted_without_a_profile(client):
    d = _good_draft_dict()
    d["body"] = d["body"].replace("Best regards,", "See https://github.com/ada\n\nBest regards,")
    assert any("url" in p.lower() for p in check(d, _row(), client))


# --- NULL company: never invent one --------------------------------------------------------

def _null_draft(greeting="Hello,", extra=""):
    return {"subject": "Application for AI Engineer",
            "body": (f"{greeting}\n\nI saw that you are hiring an AI Engineer to "
                     "build retrieval pipelines for our support team, and that work is close to what I "
                     "do. I built a RAG search tool in Python that answers questions from internal "
                     "documents, and I would enjoy talking about how I could help you ship it "
                     f"reliably and measure the quality of its answers. {extra}\n\nBest regards,\nAda Test")}


def test_null_company_draft_with_generic_greeting_and_posting_quote_passes(client):
    for company in (None, "", "  "):
        assert check(_null_draft(), _row(company=company), client) == []
        assert check(_null_draft("Hi,"), _row(company=company), client) == []


def test_null_company_rejects_invented_company_name(client):
    d = _null_draft(extra="I would love to join Zenith Dynamics and grow with the Zenith team.")
    assert any("company" in p.lower() for p in check(d, _row(company=None), client))
    d = _null_draft()
    d["subject"] = "AI Engineer at Zenith Dynamics"
    assert any("company" in p.lower() for p in check(d, _row(company=None), client))


def test_null_company_rejects_dear_x_team_greeting(client):
    for g in ("Dear Hiring team,", "Dear Acme team,", "Dear Sir,"):
        assert any("greeting" in p.lower() for p in
                   check(_null_draft(g), _row(company=None), client)), g


def test_null_company_requires_a_quote_from_the_posting(client):
    d = _null_draft()
    d["body"] = d["body"].replace("build retrieval pipelines for our support team",
                                  "do interesting engineering")
    assert any("posting" in p.lower() for p in check(d, _row(company=None), client))


def test_null_company_still_requires_title_in_subject(client):
    d = _null_draft()
    d["subject"] = "Job application"
    assert any("title" in p.lower() for p in check(d, _row(company=None), client))


def test_model_failure_returns_none(conn, client, profile):
    assert draft(conn, _row(), client, profile, _score(), transport=_http_error(429)) is None


def test_malformed_model_reply_returns_none(conn, client, profile):
    for bad in ({"subject": "x"}, {"subject": "", "body": "b"}, {"subject": 3, "body": "b"}):
        assert draft(conn, _row(), client, profile, _score(), transport=_ok(bad)) is None


def test_null_company_allows_the_clients_own_employer_when_profile_is_given(client, profile):
    d = _null_draft(extra="At Acme Labs I shipped the same kind of service.")
    assert check(d, _row(company=None), client, profile=profile) == []
    assert any("company" in p.lower() for p in check(d, _row(company=None), client))
