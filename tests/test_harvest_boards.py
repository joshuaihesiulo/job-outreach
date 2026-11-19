import logging
from datetime import datetime, timezone
from pathlib import Path

from tools import harvest_boards
from tools.harvest_boards import (parse_jobberman, parse_jobberman_detail, parse_myjobmag,
                                  parse_myjobmag_detail)

FIX = Path(__file__).parent / "fixtures"


def _read(name):
    return (FIX / name).read_text(encoding="utf-8")


def test_jobberman_parser_extracts_company_title_and_url():
    jobs = parse_jobberman(_read("jobberman_list.html"))
    assert len(jobs) >= 5
    assert all(j.source == "jobberman" and j.title for j in jobs)
    assert all(j.source_url.startswith("http") for j in jobs)
    # Jobberman hides some employers behind "Anonymous employer"; that placeholder must
    # become None, never be stored as a company name.
    named = [j for j in jobs if j.company]
    assert len(named) >= 5
    assert not any("anonymous" in (j.company or "").lower() for j in jobs)
    assert any(j.company is None for j in jobs)


def test_jobberman_extracts_location_salary_and_id():
    jobs = parse_jobberman(_read("jobberman_list.html"))
    j = next(x for x in jobs if x.company == "Fiberone Broadband Limited")
    assert j.location == "Lagos"
    assert j.salary_text == "NGN 400,000 - 600,000"  # free text passed through
    assert j.external_id and j.external_id.isdigit()
    assert j.employer_domain is None
    # "Confidential" is not a salary
    assert next(x for x in jobs if x.title == "System Architect/Engineer").salary_text is None


def test_myjobmag_parser_extracts_company_title_and_url():
    jobs = parse_myjobmag(_read("myjobmag_list.html"))
    assert len(jobs) >= 5
    assert all(j.source == "myjobmag" and j.company and j.title for j in jobs)
    assert all(j.source_url.startswith("https://www.myjobmag.com/job/") for j in jobs)
    # the " at <company>" suffix is site decoration, not part of the role title
    assert not any(j.title.endswith(" at " + j.company) for j in jobs)
    assert all(j.posted_at is None or j.posted_at <= datetime.now(timezone.utc) for j in jobs)


def test_parser_returns_empty_list_when_markup_changed(caplog):
    with caplog.at_level(logging.WARNING):
        assert parse_jobberman("<html><body>redesigned</body></html>") == []
        assert parse_myjobmag("<html><body>redesigned</body></html>") == []
    assert "listing-cards-components" in caplog.text
    assert "li.job-list-li" in caplog.text


def test_card_without_company_gets_none_not_placeholder():
    html = ('<ul><li class="job-list-li"><ul><li class="job-logo"><a href="/x"></a></li>'
            '<li class="job-info"><ul><li class="mag-b"><h2><a href="/job/dev-1">Dev</a></h2></li>'
            '<li class="job-desc">Apply to jobs@example.com</li></ul></li></ul></li></ul>')
    [job] = parse_myjobmag(html)
    assert job.company is None and job.title == "Dev"


def test_detail_pages_yield_full_body_with_application_instructions():
    jb = parse_jobberman_detail(_read("jobberman_detail.html"))
    assert "Responsibilities" in jb["body"] and "Share on WhatsApp" not in jb["body"]
    mj = parse_myjobmag_detail(_read("myjobmag_detail.html"))
    assert "Method of Application" in mj["body"]
    assert mj["location"] == "Lagos"


def test_one_board_failing_does_not_abort_the_other(monkeypatch):
    def fake_get(session, url):
        if "jobberman" in url:
            raise ValueError("boom")
        return _read("myjobmag_list.html")
    monkeypatch.setattr(harvest_boards, "_get", fake_get)
    jobs = harvest_boards.harvest(None, "software developer", detail_limit=0)
    assert jobs and all(j.source == "myjobmag" for j in jobs)


def test_detail_failure_keeps_list_snippet(monkeypatch):
    def fake_get(session, url):
        if "/job/" in url or "/listings/" in url:
            raise ValueError("boom")
        return _read("myjobmag_list.html")
    monkeypatch.setattr(harvest_boards, "_get", fake_get)
    jobs = harvest_boards.harvest(None, "x", detail_limit=3)
    assert jobs and all(j.body for j in jobs)


def test_detail_parsers_warn_naming_selector_when_markup_changed(caplog):
    with caplog.at_level(logging.WARNING):
        assert parse_jobberman_detail("<html><body>redesigned</body></html>") == {"body": None}
        assert parse_myjobmag_detail("<html><body>redesigned</body></html>")["body"] is None
    assert "article div.container" in caplog.text
    assert "#printable" in caplog.text


def test_jobberman_detail_warns_when_summary_marker_missing(caplog):
    html = "<article><div class='container'>Some text without the marker</div></article>"
    with caplog.at_level(logging.WARNING):
        assert parse_jobberman_detail(html)["body"] == "Some text without the marker"
    assert "Job summary" in caplog.text


def test_harvest_replaces_snippets_with_detail_text_and_location(monkeypatch):
    def fake_get(session, url):
        if "/job/" in url:
            return _read("myjobmag_detail.html")
        if "/listings/" in url:
            return _read("jobberman_detail.html")
        return _read("jobberman_list.html" if "jobberman" in url else "myjobmag_list.html")
    monkeypatch.setattr(harvest_boards, "_get", fake_get)
    jobs = harvest_boards.harvest(None, "x", detail_limit=2)
    mj = [j for j in jobs if j.source == "myjobmag"]
    jb = [j for j in jobs if j.source == "jobberman"]
    assert all("Method of Application" in j.body and j.location == "Lagos" for j in mj[:2])
    assert all("Responsibilities" in j.body for j in jb[:2])
    # beyond detail_limit the list snippet stays
    assert "Method of Application" not in mj[2].body


def test_unexpected_parser_error_does_not_abort_run(monkeypatch):
    monkeypatch.setitem(harvest_boards.PARSERS, "jobberman", lambda html: [][0])
    monkeypatch.setattr(harvest_boards, "_get", lambda s, u: _read("myjobmag_list.html"))
    jobs = harvest_boards.harvest(None, "x", detail_limit=0)
    assert jobs and all(j.source == "myjobmag" for j in jobs)
