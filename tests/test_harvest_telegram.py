import json
from pathlib import Path

import pytest
import requests

from tools import db, harvest_telegram
from tools.harvest_telegram import fetch_channel, harvest, parse_channel_html

ROOT = Path(__file__).resolve().parent.parent
FIX = Path(__file__).parent / "fixtures"


def _fixture():
    return (FIX / "tme_channel.html").read_text(encoding="utf-8")


def _post(text_html, post="c/1"):
    return (f'<div class="tgme_widget_message" data-post="{post}">'
            f'<div class="tgme_widget_message_text">{text_html}</div></div>')


def test_parses_messages_from_real_fixture():
    jobs = parse_channel_html(_fixture(), "ngtechjobs")
    assert len(jobs) >= 5
    assert all(j.source == "telegram" for j in jobs)
    assert all(j.source_url.startswith("https://t.me/ngtechjobs/") for j in jobs)
    assert all(j.body.strip() for j in jobs)


def test_message_id_comes_from_post_attribute():
    jobs = parse_channel_html(_fixture(), "c")
    assert all(j.source_url.rsplit("/", 1)[1].isdigit() for j in jobs)


def test_posts_with_no_text_are_skipped():
    jobs = parse_channel_html(
        '<div class="tgme_widget_message" data-post="c/9">'
        '<div class="tgme_widget_message_photo"></div></div>', "c")
    assert jobs == []


def test_no_account_credentials_are_referenced_anywhere():
    src = (ROOT / "tools" / "harvest_telegram.py").read_text(encoding="utf-8")
    for forbidden in ("api_id", "api_hash", "bot_token", "telethon", "pyrogram"):
        assert forbidden not in src.lower()


def test_fixture_company_and_title_are_extracted_and_never_the_channel():
    jobs = parse_channel_html(_fixture(), "legitremotejobs")
    first = jobs[0]
    assert first.company == "LEAM Consulting Limited"
    assert first.title == "Customer Service Representative"
    assert first.posted_at is not None and first.posted_at.tzinfo is not None
    assert first.external_id == "4106"
    assert not any("legitremotejobs" in (j.company or "").lower() for j in jobs)


def test_company_is_none_when_post_does_not_name_one():
    (job,) = parse_channel_html(_post("Hiring: Project Manager (Remote)<br/>This company is "
                                      "looking for an organized person"), "c")
    assert job.company is None


@pytest.mark.parametrize("text, company", [
    ("Backend Engineer<br/>Employer: Paystack Ltd<br/>Lagos", "Paystack Ltd"),
    ("Engagement Moderators<br/>ModSquad is recruiting remote moderators", "ModSquad"),
    ("We are hiring a nurse<br/>Our team is hiring staff", None),
    ("Senior Cloud Engineer at Moniepoint", "Moniepoint"),
    ("Data Entry Clerk at Home", None),
    ("Remote Customer Support at Home", None),
    ("Marketing Manager at Confidential", None),
    ("Dev<br/>Company: Confidential", None),
    ("Dev<br/>Company: Remote - Lagos", None),
    ("Dev<br/>Company: Not specified", None),
    ("Dev<br/>Company: The Vault Recruitment", "Vault Recruitment"),
    ("Dev<br/>Company: The", None),
    ("Marketing Manager at Confidential Group", None),
    ("Analyst at Remote Team", None),
    ("Role at Lagos Branch", None),
    ("Clerk at Home Based", None),
    ("Dev at Remote Company", None),
    ("Dev<br/>Company: Lagos Ventures Ltd", "Lagos Ventures Ltd"),
    ("Dev<br/>Company: Lagos Ventures", None),
    ("Dev at NA", None),
    ("Dev at State Government", None),
    ("Dev at Confidential Services", None),
    ("Dev at Hidden Services", None),
    ("Dev at Remote Solutions", None),
    ("Dev at Home Technologies", None),
    ("Dev at Lagos Technology", None),
    ("Dev<br/>Company: Johnson and Johnson", "Johnson and Johnson"),
    ("Dev<br/>Company: Remote Staffing Ltd", "Remote Staffing Ltd"),
])
def test_company_extraction_patterns(text, company):
    (job,) = parse_channel_html(_post(text), "c")
    assert job.company == company


def test_title_strips_decoration():
    html = _post("&#128226; <b>**HIRING:** #Hiring Data Analyst</b><br/>Company: Acme")
    (job,) = parse_channel_html(html, "c")
    assert job.title == "Data Analyst"


def test_title_falls_back_to_next_line_when_first_is_only_decoration():
    (job,) = parse_channel_html(_post("HIRING<br/>NYSC Internship Opportunities"), "c")
    assert job.title == "NYSC Internship Opportunities"


class _Resp:
    def __init__(self, text="", status=200):
        self.text, self.status_code = text, status

    def raise_for_status(self):
        if self.status_code >= 400:
            raise requests.HTTPError(str(self.status_code))


class _Session:
    def __init__(self, pages):
        self.pages, self.calls, self.headers = pages, [], {}

    def get(self, url, params=None, timeout=None, headers=None):
        self.calls.append((url, params))
        page = self.pages.get(url)
        if isinstance(page, Exception):
            raise page
        return _Resp(page or "" if not params else "")  # older pages are empty


def test_fetch_channel_requests_web_preview_with_browser_user_agent_and_before():
    seen = {}

    class S:
        def get(self, url, params=None, timeout=None, headers=None):
            seen.update(url=url, params=params, headers=headers)
            return _Resp("<html/>")

    assert fetch_channel(S(), "abc", before=55) == "<html/>"
    assert seen["url"] == "https://t.me/s/abc"
    assert seen["params"] == {"before": 55}
    assert "Mozilla" in seen["headers"]["User-Agent"]


@pytest.fixture
def conn(tmp_path):
    c = db.connect(tmp_path / "t.db")
    db.init_schema(c)
    return c


@pytest.fixture(autouse=True)
def _no_sleep(monkeypatch):
    monkeypatch.setattr(harvest_telegram, "_sleep", lambda s: None)


def test_one_dead_channel_does_not_abort_the_others(monkeypatch, conn):
    session = _Session({
        "https://t.me/s/dead": requests.ConnectionError("down"),
        "https://t.me/s/good": _post("Hiring: Dev<br/>Company: Acme Ltd", "good/5"),
    })
    monkeypatch.setattr(harvest_telegram.requests, "Session", lambda: session)
    jobs = harvest(conn, ["dead", "good"])
    assert [j.source_url for j in jobs] == ["https://t.me/good/5"]


def test_no_company_jobs_are_marked_digest_only_in_the_db(monkeypatch, conn):
    html = (_post("Hiring: Project Manager<br/>Send your CV to hr@x.com", "c/1")
            + _post("Hiring: Dev<br/>Company: Acme Ltd", "c/2"))
    session = _Session({"https://t.me/s/c": html})
    monkeypatch.setattr(harvest_telegram.requests, "Session", lambda: session)
    harvest(conn, ["c"])
    rows = {r["external_id"]: r for r in conn.execute("SELECT * FROM jobs")}
    assert rows["1"]["company"] is None and rows["1"]["reachability"] == "digest_only"
    assert rows["2"]["company"] == "Acme Ltd" and rows["2"]["reachability"] is None


def test_default_channels_come_from_config_and_are_verified():
    channels = json.loads((ROOT / "config" / "telegram_channels.json").read_text(encoding="utf-8"))
    assert channels and all(c["channel"] and c["verified_on"] for c in channels)
    assert harvest_telegram.load_channels() == [c["channel"] for c in channels]


def test_harvest_pages_back_from_the_oldest_post_id(monkeypatch):
    session = _Session({"https://t.me/s/c": _post("Hiring: Dev<br/>Company: A Ltd", "c/40")
                        + _post("Hiring: Ops<br/>Company: B Ltd", "c/30")})
    monkeypatch.setattr(harvest_telegram.requests, "Session", lambda: session)
    harvest(None, ["c"])
    assert session.calls == [("https://t.me/s/c", None), ("https://t.me/s/c", {"before": 30})]


def test_later_harvest_repairs_company_less_rows_left_unmarked_by_a_crashed_run(monkeypatch, conn):
    conn.execute("INSERT INTO jobs (content_hash, source, source_url, company, title, body) "
                 "VALUES ('h1', 'telegram', 'https://t.me/c/1', NULL, 't', 'b')")
    conn.execute("INSERT INTO jobs (content_hash, source, source_url, company, title, body, reachability) "
                 "VALUES ('h2', 'telegram', 'https://t.me/c/2', NULL, 't', 'b2', 'emailable')")
    conn.commit()
    monkeypatch.setattr(harvest_telegram.requests, "Session", lambda: _Session({}))
    harvest(conn, ["c"])
    got = {r["content_hash"]: r["reachability"] for r in conn.execute("SELECT * FROM jobs")}
    assert got == {"h1": "digest_only", "h2": "emailable"}  # existing value is not overwritten


def test_warns_when_a_company_less_job_ends_up_unmarked(monkeypatch, conn, caplog):
    monkeypatch.setattr(harvest_telegram.requests, "Session",
                        lambda: _Session({"https://t.me/s/c": _post("Hiring: PM<br/>x", "c/1")}))
    monkeypatch.setattr(harvest_telegram, "content_hash", lambda job: "no-such-hash")
    with caplog.at_level("WARNING", logger="harvest_telegram"):
        harvest(conn, ["c"])
    assert "not marked digest_only" in caplog.text
