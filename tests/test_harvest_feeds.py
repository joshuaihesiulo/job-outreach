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


def test_himalayas_salary_uses_canonical_period():
    salaries = [j.salary_text for j in harvest_feeds.parse_himalayas(_load("himalayas")) if j.salary_text]
    assert "USD 230,000 - 270,000 per year" in salaries
    assert not any("annual" in s for s in salaries)


def test_remoteok_zero_salary_is_none():
    payload = _load("remoteok")
    zero_ids = {str(d["id"]) for d in payload[1:] if not d["salary_min"] and not d["salary_max"]}
    assert zero_ids
    for j in parse_remoteok(payload):
        if j.external_id in zero_ids:
            assert j.salary_text is None


def test_salary_period_normalisation():
    s = harvest_feeds._salary
    for raw, word in [("annual", "year"), ("ANNUALLY", "year"), ("per_year", "year"), ("Monthly", "month"),
                      ("weekly", "week"), ("daily", "day"), ("hourly", "hour"), ("hour", "hour")]:
        assert s(10, 20, "USD", raw) == f"USD 10 - 20 per {word}"
    assert s(10, 20, "USD", "fortnightly") == "USD 10 - 20"
    assert s(0, 0, "USD", "annual") is None


def test_persisted_recent_request_makes_next_run_wait(monkeypatch, tmp_path):
    monkeypatch.setattr(harvest_feeds, "STATE", tmp_path / ".tmp" / "feeds_state.json")
    clock = {"t": 1000.0}
    slept = []
    monkeypatch.setattr(harvest_feeds, "_now", lambda: clock["t"])
    monkeypatch.setattr(harvest_feeds, "_sleep", lambda s: (slept.append(s), clock.update(t=clock["t"] + s)))

    class Resp:
        def raise_for_status(self): pass
        def json(self): return {}

    class Session:
        def get(self, *a, **k): return Resp()

    harvest_feeds._get(Session(), "remotive")
    assert slept == []                     # first ever request: no wait
    clock["t"] += 10                       # a "second process" 10 s later
    harvest_feeds._get(Session(), "remotive")
    assert slept == [20]                   # waits out the remaining 20 s


class _Resp:
    def raise_for_status(self): pass
    def json(self): return {}


class _Session:
    def get(self, *a, **k): return _Resp()


def _fake_clock(monkeypatch, tmp_path, start=1000.0):
    monkeypatch.setattr(harvest_feeds, "STATE", tmp_path / ".tmp" / "feeds_state.json")
    clock, slept = {"t": start}, []
    monkeypatch.setattr(harvest_feeds, "_now", lambda: clock["t"])
    monkeypatch.setattr(harvest_feeds, "_sleep", lambda s: slept.append(s))
    return slept


def test_unwritable_state_path_does_not_stop_the_harvest(monkeypatch, tmp_path):
    _fake_clock(monkeypatch, tmp_path)
    blocker = tmp_path / "blocker"
    blocker.write_text("a file, so mkdir/write under it fails with OSError")
    monkeypatch.setattr(harvest_feeds, "STATE", blocker / "feeds_state.json")
    monkeypatch.setattr(harvest_feeds.requests.Session, "get",
                        lambda self, url, **k: type("R", (), {
                            "raise_for_status": lambda s: None,
                            "json": lambda s: _load("arbeitnow") if "arbeitnow" in url else _load("remoteok"),
                        })())
    jobs = harvest_feeds.harvest(None, ["remoteok", "arbeitnow"])
    assert {j.source for j in jobs} == {"remoteok", "arbeitnow"}


def test_wrong_shaped_state_file_is_treated_as_empty(monkeypatch, tmp_path):
    slept = _fake_clock(monkeypatch, tmp_path)
    for content in ('[]', '"x"', '{"remotive": "soon"}', '{not json'):
        harvest_feeds.STATE.parent.mkdir(exist_ok=True)
        harvest_feeds.STATE.write_text(content)
        assert harvest_feeds._load_state() == {}
        harvest_feeds._get(_Session(), "remotive")  # must not raise, must not wait
    assert slept == []


def test_future_timestamp_wait_is_clamped_to_the_interval(monkeypatch, tmp_path):
    slept = _fake_clock(monkeypatch, tmp_path)
    harvest_feeds.STATE.parent.mkdir(exist_ok=True)
    harvest_feeds.STATE.write_text('{"remotive": 9999999999}')
    harvest_feeds._get(_Session(), "remotive")
    assert slept == [harvest_feeds.MIN_INTERVAL_SECONDS["remotive"]]
