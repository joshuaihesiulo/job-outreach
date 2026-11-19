"""Data models shared by every stage of the job-outreach pipeline.

Usage:  from tools.models import JobPosting, ClientConfig, MasterProfile
        cfg = ClientConfig.load(ROOT / "clients" / "joshua.json")

.env variables: none (callers pass file paths).
Files: clients/<name>.json (ClientConfig), profiles/<name>.json (MasterProfile).
State: none.
Output: dataclass instances; load() raises ValueError naming any missing key,
because a silent default would poison every downstream email.
"""
import json
from dataclasses import dataclass, fields
from datetime import datetime
from pathlib import Path


@dataclass
class JobPosting:
    source: str
    source_url: str
    company: str | None
    title: str
    location: str | None
    body: str
    salary_text: str | None
    posted_at: datetime | None
    employer_domain: str | None
    external_id: str | None


def _read(path: Path, required: list[str]) -> dict:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    missing = [k for k in required if k not in data]
    if missing:
        raise ValueError(f"{path}: missing required key(s): {', '.join(missing)}")
    return data


@dataclass
class ClientConfig:
    name: str
    email: str
    titles: list[str]
    skills: list[str]
    salary_floor_ngn_monthly: int
    locations: list[str]
    work_auth: list[str]
    work_modes: list[str]
    blocklist: list[str]
    daily_cap: int
    review_window_hours: int
    tone: str
    requires_operator_approval: bool

    @classmethod
    def load(cls, path: Path) -> "ClientConfig":
        path = Path(path)
        keys = [f.name for f in fields(cls) if f.name != "name"]
        data = _read(path, keys)
        # name is the filename stem; per-client company cooldowns are keyed on it.
        return cls(name=path.stem, **{k: data[k] for k in keys})


@dataclass
class MasterProfile:
    name: str
    email: str
    phone: str
    headline: str
    summary: str
    roles: list[dict]
    projects: list[dict]
    skills: list[str]
    education: list[dict]
    links: list[str]
    # True while any placeholder remains; the email sender refuses to send while set.
    needs_confirmation: bool

    @classmethod
    def load(cls, path: Path) -> "MasterProfile":
        keys = [f.name for f in fields(cls)]
        data = _read(Path(path), keys)
        return cls(**{k: data[k] for k in keys})
