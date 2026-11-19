import json
from pathlib import Path

from tools import harvest_feeds
from tools.harvest_feeds import PARSERS, parse_arbeitnow, parse_remoteok, parse_remotive

FIX = Path(__file__).parent / "fixtures"


def _load(name):
    return json.loads((FIX / f"{name}.json").read_text(encoding="utf-8"))


def test_remoteok_skips_legal_notice_element():
    payload = _load("remoteok")
    assert "legal" in payload[0]  # the fixture really carries the notice
    jobs = parse_remoteok(payload)
    assert len(jobs) == len(payload) - 1
    assert not any("legal" in (j.company or "").lower() for j in jobs)


def test_arbeitnow_drops_non_remote_entries():
    payload = _load("arbeitnow")
    assert any(not d["remote"] for d in payload["data"])  # filter is exercised
    jobs = parse_arbeitnow(payload)
    assert all(j.source == "arbeitnow" for j in jobs)
    assert len(jobs) == sum(1 for d in payload["data"] if d["remote"])


def test_every_parser_fills_required_fields():
    assert set(PARSERS) == {"remoteok", "remotive", "arbeitnow", "himalayas"}
    for name, parser in PARSERS.items():
        jobs = parser(_load(name))
        assert jobs, name
        for j in jobs:
            assert j.company and j.title and j.source_url and j.body
            assert j.source == name


def test_bodies_are_plain_text_not_html():
    for name, parser in PARSERS.items():
        for j in parser(_load(name)):
            assert "<" not in j.body and "&nbsp;" not in j.body, name


def test_record_with_blank_body_is_dropped():
    payload = _load("remotive")
    payload["jobs"][0]["description"] = "<p> </p>"
    assert len(parse_remotive(payload)) == len(payload["jobs"]) - 1


def test_remotive_rate_limit_is_at_least_30_seconds():
    assert harvest_feeds.MIN_INTERVAL_SECONDS["remotive"] >= 30


def test_network_error_on_one_feed_does_not_abort_the_others(monkeypatch):
    import requests

    def fake_get(session, source, params=None):
        if source == "remoteok":
            raise requests.ConnectionError("down")
        return _load(source)

    monkeypatch.setattr(harvest_feeds, "_get", fake_get)
    jobs = harvest_feeds.harvest(None, ["remoteok", "arbeitnow"])
    assert jobs and {j.source for j in jobs} == {"arbeitnow"}
