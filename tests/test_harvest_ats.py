import json
from pathlib import Path

from tools import harvest_ats
from tools.harvest_ats import parse_ashby, parse_greenhouse, parse_lever, parse_workable

FIX = Path(__file__).parent / "fixtures"
ROOT = FIX.parent.parent


def _load(name):
    return json.loads((FIX / name).read_text(encoding="utf-8"))


def test_greenhouse_parser_sets_employer_domain_from_registry():
    emp = {"company": "Acme", "domain": "acme.io", "ats": "greenhouse", "slug": "acme"}
    jobs = parse_greenhouse(_load("greenhouse_board.json"), emp)
    assert jobs and all(j.employer_domain == "acme.io" for j in jobs)
    assert all(j.source == "greenhouse" for j in jobs)


def test_greenhouse_body_is_plain_text_and_fields_filled():
    emp = {"company": "Moniepoint", "domain": "moniepoint.com"}
    jobs = parse_greenhouse(_load("greenhouse_board.json"), emp)
    for j in jobs:
        assert j.company == "Moniepoint" and j.title and j.location
        assert j.source_url.startswith("http") and j.external_id
        assert j.body and "<" not in j.body and "&lt;" not in j.body and "&amp;" not in j.body
        assert j.posted_at is not None


def test_lever_ashby_workable_parsers():
    emp = {"company": "Co", "domain": "co.com"}
    for parser, name, source in [(parse_lever, "lever_board.json", "lever"),
                                 (parse_ashby, "ashby_board.json", "ashby"),
                                 (parse_workable, "workable_board.json", "workable")]:
        jobs = parser(_load(name), emp)
        assert jobs, source
        for j in jobs:
            assert j.source == source and j.employer_domain == "co.com"
            assert j.title and j.source_url.startswith("http") and j.body and "<" not in j.body
            assert j.external_id


def test_salary_period_is_canonical_or_omitted():
    assert harvest_ats._salary(100, 200, "USD", "per-year-salary") == "USD 100 - 200 per year"
    assert harvest_ats._salary(100, 200, "USD", "per-month-salary") == "USD 100 - 200 per month"
    assert harvest_ats._salary(100, None, "USD", "fortnightly") == "USD 100"
    assert harvest_ats._salary(None, None, "USD", "year") is None
    assert harvest_ats._salary(15, None, "USD", "per-hour-wage") == "USD 15 per hour"
    # compound periods are not week/month: omit the clause rather than mislabel
    assert harvest_ats._salary(100, 200, "USD", "bi-weekly") == "USD 100 - 200"
    assert harvest_ats._salary(100, 200, "USD", "semi-monthly") == "USD 100 - 200"


def test_harvest_skips_ats_none_and_survives_one_failure(monkeypatch):
    emps = [{"company": "A", "ats": "none", "slug": None, "domain": "a.com"},
            {"company": "B", "ats": "greenhouse", "slug": "b", "domain": "b.com"},
            {"company": "C", "ats": "greenhouse", "slug": "c", "domain": "c.com"}]

    def fake_get(session, ats, slug):
        if slug == "b":
            raise ValueError("boom")
        return _load("greenhouse_board.json")
    monkeypatch.setattr(harvest_ats, "_get", fake_get)
    jobs = harvest_ats.harvest(None, emps)
    assert jobs and all(j.employer_domain == "c.com" for j in jobs)


def test_registry_entries_have_required_keys():
    employers = json.loads((ROOT / "config" / "employers.json").read_text(encoding="utf-8"))
    assert len(employers) == 50
    for e in employers:
        assert {"company", "ats", "careers_url", "domain", "hires_from_nigeria"} <= e.keys()
        assert e["ats"] in {"greenhouse", "lever", "ashby", "workable", "none"}
        assert e["hires_from_nigeria"] in (True, False, None)
        if e["hires_from_nigeria"] is True:
            assert e.get("evidence"), f"{e['company']}: hires_from_nigeria=true needs evidence"
