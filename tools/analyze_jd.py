"""Deterministic job-posting analysis (no LLM call, so it costs no daily quota).

Usage:  from tools.analyze_jd import analyze
        a = analyze(job, client, profile)   # -> Analysis

Techniques taken from the job-description-analyzer / tailored-resume-generator skills:
  * split the posting into required vs preferred requirements from its own wording;
  * extract hard-skill keywords and map them to what the candidate really has;
  * match = 70% required coverage + 30% preferred coverage (0-100);
  * flag dealbreakers (clearance, citizenship, years far above the candidate's) and red flags.

Safety: `matched` only ever contains skills present in the client config or confirmed profile, so
it is safe to hand to the CV/email prompts as "emphasise these". Nothing here invents a claim.

.env variables: none.  Files: none.  State: none.
Output: Analysis dataclass. Skills are lowercase canonical keys (see `canon`).
"""
import re
from dataclasses import dataclass, field
from datetime import date

from tools.models import ClientConfig, MasterProfile

REQUIRED_WEIGHT = 0.7
YEARS_DEALBREAKER_RATIO = 0.5  # candidate has less than half the years asked for

# Skills the candidate may lack but that postings commonly demand: needed so gaps are visible.
EXTRA_VOCAB = ("sql", "java", "typescript", "node", "docker", "kubernetes", "aws", "azure", "gcp",
               "terraform", "postgresql", "mongodb", "django", "flask", "fastapi", "pytorch",
               "tensorflow", "scikit-learn", "pandas", "spark", "kafka", "graphql", "vue", "angular",
               "c++", "c#", "php", "ruby", "rust", "rag", "mlops", "airflow")

_PREFERRED = re.compile(r"nice[- ]to[- ]have|bonus|preferred|a plus|ideally|good to have|desirable", re.I)
_REQUIRED = re.compile(r"requirements?|must[- ]have|qualifications?|what you(?:'ll| will) need|"
                       r"you have|essential|required", re.I)
_YEARS = re.compile(r"(\d{1,2})\s*\+?\s*(?:years?|yrs?)", re.I)
_DEALBREAKERS = (("security clearance", re.compile(r"security clearance|top secret", re.I)),
                 ("citizenship required", re.compile(r"must be a (?:u\.?s\.?|uk|eu|canadian) citizen", re.I)))
_RED_FLAGS = ("rockstar", "ninja", "guru", "wear many hats", "like a family", "work hard, play hard",
              "unlimited pto", "unlimited vacation", "commission-only", "commission only",
              "commission-based")
_YEAR4 = re.compile(r"(?:19|20)\d{2}")


def _today() -> date:
    return date.today()


def canon(skill: str) -> str:
    """'JavaScript (ES6+)' -> 'javascript', 'React.js' -> 'react', 'Make.com' stays."""
    s = re.sub(r"\(.*?\)", "", skill).lower().strip()
    return re.sub(r"\.js$", "", s)


@dataclass
class Analysis:
    required: list[str] = field(default_factory=list)
    preferred: list[str] = field(default_factory=list)
    matched: list[str] = field(default_factory=list)   # candidate has it; posting order, required first
    missing: list[str] = field(default_factory=list)
    match: int = 0
    min_years: int | None = None
    dealbreakers: list[str] = field(default_factory=list)
    red_flags: list[str] = field(default_factory=list)


def _pattern(term: str) -> re.Pattern:
    return re.compile(r"(?<!\w)" + re.escape(term) + r"(?!\w)", re.I)


def _candidate_years(profile: MasterProfile) -> float | None:
    starts = [int(m.group()) for r in profile.roles for m in [_YEAR4.search(str(r.get("start", "")))] if m]
    return None if not starts else max(_today().year - min(starts), 0)


def analyze(job: dict, client: ClientConfig | None, profile: MasterProfile) -> Analysis:
    have = {canon(s) for s in (*(client.skills if client else ()), *profile.skills) if s.strip()}
    patterns = {t: _pattern(t) for t in sorted(have | set(EXTRA_VOCAB))}
    text = f"{job.get('title') or ''}\n{job.get('body') or ''}"

    required: list[str] = []
    preferred: list[str] = []
    state = "required"
    for line in text.splitlines():
        header = len(line.strip()) <= 60
        if _PREFERRED.search(line):
            line_state = "preferred"
            if header:
                state = "preferred"
        else:
            line_state = state
            if header and _REQUIRED.search(line):
                state = line_state = "required"
        bucket = required if line_state == "required" else preferred
        for term, pat in patterns.items():
            if pat.search(line) and term not in bucket:
                bucket.append(term)
    preferred = [t for t in preferred if t not in required]

    def coverage(terms: list[str]) -> float | None:
        return None if not terms else sum(t in have for t in terms) / len(terms)

    req, pref = coverage(required), coverage(preferred)
    if req is None and pref is None:
        match = 0
    elif req is None:
        match = round(100 * pref)
    elif pref is None:
        match = round(100 * req)
    else:
        match = round(100 * (REQUIRED_WEIGHT * req + (1 - REQUIRED_WEIGHT) * pref))

    ordered = [*required, *preferred]
    years = [int(m.group(1)) for m in _YEARS.finditer(text)]
    min_years = max(years) if years else None
    dealbreakers = [name for name, pat in _DEALBREAKERS if pat.search(text)]
    mine = _candidate_years(profile)
    if min_years and mine is not None and mine < min_years * YEARS_DEALBREAKER_RATIO:
        dealbreakers.append(f"{min_years}+ years required")
    lowered = text.lower()
    return Analysis(required=required, preferred=preferred,
                    matched=[t for t in ordered if t in have], missing=[t for t in ordered if t not in have],
                    match=match, min_years=min_years, dealbreakers=dealbreakers,
                    red_flags=[f for f in _RED_FLAGS if f in lowered])
