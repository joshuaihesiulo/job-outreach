import copy
import re
from dataclasses import asdict
from pathlib import Path

import pytest
from pypdf import PdfReader

from tools.models import MasterProfile
from tools.render_cv import RenderError, render

ROOT = Path(__file__).resolve().parent.parent


@pytest.fixture
def profile():
    return MasterProfile(
        name="Ada Test", email="ada@example.com", phone="+234 800 000 0000",
        headline="AI engineer", summary="Builds LLM pipelines for 3 clients.",
        roles=[
            {"employer": "Acme Labs", "title": "ML Engineer", "start": "2021-03", "end": "2023-06",
             "bullets": ["Cut inference cost by 35% across 4 services", "Built a RAG search tool"]},
            {"employer": "Beta Works", "title": "Data Analyst", "start": "2019-01", "end": "2021-02",
             "bullets": ["Reported weekly KPIs to 12 managers", "Automated Excel reporting"]},
        ],
        projects=[{"name": "CV Bot", "description": "Tailors CVs using 1 LLM call", "stack": ["Python"]}],
        skills=["Python", "SQL", "LLM"],
        education=[{"degree": "BSc Computer Science", "school": "University of Aba", "year": "2018"}],
        links=["https://github.com/ada"], needs_confirmation=False)


def _tailored(profile):
    return copy.deepcopy(asdict(profile))


def _tailored_with_many_roles(profile, n):
    cv = _tailored(profile)
    cv["roles"] = [{"employer": f"Employer {i}", "title": f"Role {i}", "start": "2020", "end": "2021",
                    "bullets": [f"Did thing {i} number one", f"Did thing {i} number two"]}
                   for i in range(1, n + 1)]
    return cv


def _pdf_text(path):
    return "\n".join(page.extract_text() for page in PdfReader(str(path)).pages)


def _squash(s):
    return re.sub(r"\s+", "", s)


def test_renders_a_nonempty_single_file_pdf(tmp_path, profile):
    p = render(_tailored(profile), tmp_path / "cv.pdf")
    assert p.exists() and p.stat().st_size > 1000
    assert p.read_bytes()[:5] == b"%PDF-"
    assert list(tmp_path.iterdir()) == [p]


def test_pdf_contains_name_headline_and_every_employer(tmp_path, profile):
    text = _pdf_text(render(_tailored(profile), tmp_path / "cv.pdf"))
    assert profile.name in text and profile.headline in text
    for r in profile.roles:
        assert r["employer"] in text


def test_long_cv_paginates_rather_than_truncating(tmp_path, profile):
    p = render(_tailored_with_many_roles(profile, 25), tmp_path / "cv.pdf")
    text = _pdf_text(p)
    assert len(PdfReader(str(p)).pages) > 1
    for i in range(1, 26):
        assert f"Role {i}" in text and f"Employer {i}" in text
    assert "Did thing 25 number two" in text


def test_every_section_and_field_appears(tmp_path, profile):
    text = _pdf_text(render(_tailored(profile), tmp_path / "cv.pdf"))
    for heading in ("Summary", "Experience", "Projects", "Skills", "Education"):
        assert heading in text
    for s in ("ada@example.com", "+234 800 000 0000", profile.summary, "ML Engineer", "2021-03",
              "Cut inference cost by 35% across 4 services", "CV Bot", "Tailors CVs using 1 LLM call",
              "Python", "BSc Computer Science", "University of Aba", "2018", "https://github.com/ada"):
        assert s in text


def test_naira_sign_and_accents_survive_a_round_trip(tmp_path, profile):
    cv = _tailored(profile)
    cv["roles"][0]["bullets"] = ["Saved ₦5,000,000 for a café in Aba", "Résumé naïve Ọ̀gbọ́nọ Zoë"]
    text = _pdf_text(render(cv, tmp_path / "cv.pdf"))
    assert "₦5,000,000" in text
    assert "café" in text and "naïve" in text and "Zoë" in text


def test_placeholder_profile_renders_without_empty_section_headings(tmp_path):
    p = MasterProfile(
        name="Joshua Ihesiulo", email="j@example.com", phone="TODO", headline="TODO", summary="TODO",
        roles=[{"employer": "TODO", "title": "TODO", "start": "TODO", "end": "TODO", "bullets": ["TODO"]}],
        projects=[], skills=[], education=[], links=[], needs_confirmation=True)
    text = _pdf_text(render(asdict(p), tmp_path / "cv.pdf"))
    assert p.name in text and "Experience" in text
    for heading in ("Projects", "Skills", "Education", "Links"):
        assert heading not in text


def test_long_bullet_and_long_url_wrap_across_lines_and_start_inside_the_margin(tmp_path, profile):
    bullet = " ".join(f"word{i}" for i in range(60))
    assert len(bullet) > 300
    url = "https://example.com/" + "a" * 140
    assert len(url) > 150
    cv = _tailored(profile)
    cv["roles"][0]["bullets"] = [bullet]
    cv["links"] = [url]
    p = render(cv, tmp_path / "cv.pdf")
    text = _pdf_text(p)
    assert _squash(bullet) in _squash(text)
    assert _squash(url) in _squash(text)
    # 140 unbroken characters cannot fit one 174 mm line at 9 pt, so it must span several lines.
    assert sum("aaaaaaaaaa" in line for line in text.splitlines()) >= 2
    page = PdfReader(str(p)).pages[0]
    xs = []
    page.extract_text(visitor_text=lambda t, cm, tm, fd, fs: xs.append(tm[4] + cm[4]) if t.strip() else None)
    assert xs and min(xs) >= 17 * 72 / 25.4  # nothing starts left of the 18 mm margin (small tolerance)


def test_a_character_the_font_cannot_draw_raises(tmp_path, profile):
    cv = _tailored(profile)
    cv["summary"] = "Fluent in 日本語"
    with pytest.raises(RenderError, match="日"):
        render(cv, tmp_path / "cv.pdf")
    assert not (tmp_path / "cv.pdf").exists()


@pytest.mark.parametrize("mutate", [
    lambda cv: cv.pop("roles"),
    lambda cv: cv.update(name=""),
    lambda cv: cv.update(summary=None),
    lambda cv: cv["roles"][0].pop("employer"),
])
def test_malformed_input_raises_rather_than_emitting_a_partial_cv(tmp_path, profile, mutate):
    cv = _tailored(profile)
    mutate(cv)
    with pytest.raises(RenderError):
        render(cv, tmp_path / "cv.pdf")
    assert not (tmp_path / "cv.pdf").exists()


def test_roles_are_rendered_newest_first_whatever_order_they_arrive_in(tmp_path, profile):
    def role(emp, end):
        return {"employer": emp, "title": "T", "start": "2000", "end": end, "bullets": ["b1", "a1"]}
    cv = _tailored(profile)
    cv["roles"] = [role("OldCo", "2021"), role("MidCo", "Jan 2022"), role("OddCo", "sometime"),
                   role("NowCo", "Present"), role("SlashCo", "05/2023"), role("IsoCo", "2023-05"),
                   role("BlankCo", "")]
    text = _pdf_text(render(cv, tmp_path / "cv.pdf"))
    names = ["OldCo", "MidCo", "OddCo", "NowCo", "SlashCo", "IsoCo", "BlankCo"]
    # Present/blank first (incoming order kept), ties stable, unparseable last.
    assert sorted(names, key=text.index) == ["NowCo", "BlankCo", "SlashCo", "IsoCo", "MidCo", "OldCo", "OddCo"]
    assert text.index("b1") < text.index("a1")  # bullet order untouched


def test_a_missing_or_odd_end_date_degrades_instead_of_raising(tmp_path, profile):
    def role(emp, **dates):
        return {"employer": emp, "title": "T", "bullets": ["b"], **dates}
    cv = _tailored(profile)
    cv["roles"] = [role("OldCo", start="2015", end=2018), role("NullCo", start="2022", end=None),
                   role("BareCo")]
    text = _pdf_text(render(cv, tmp_path / "cv.pdf"))
    assert sorted(["OldCo", "NullCo", "BareCo"], key=text.index) == ["NullCo", "BareCo", "OldCo"]
    assert "2015 – 2018" in text


def test_ties_break_on_later_start_and_a_range_uses_its_last_year(tmp_path, profile):
    def role(emp, start, end):
        return {"employer": emp, "title": "T", "start": start, "end": end, "bullets": ["b"]}
    cv = _tailored(profile)
    cv["roles"] = [role("EarlyCo", "2010", "Present"), role("RangeCo", "2019", "2020-2023"),
                   role("LateCo", "2023", "Present")]
    text = _pdf_text(render(cv, tmp_path / "cv.pdf"))
    assert sorted(["EarlyCo", "RangeCo", "LateCo"], key=text.index) == ["LateCo", "EarlyCo", "RangeCo"]


def test_a_failed_write_leaves_no_file_and_raises_render_error(tmp_path, profile):
    blocker = tmp_path / "blocker"
    blocker.write_text("x")
    with pytest.raises(RenderError):
        render(_tailored(profile), blocker / "cv.pdf")
    assert [p.name for p in tmp_path.iterdir()] == ["blocker"]
