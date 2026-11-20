"""Normalize free-text salary to a (min, max) range in NGN per month, and gate it on a floor.

Usage:  python tools/salary.py "TEXT" [--rate N] [--floor N]   (quick manual check)
        library: salary.parse(text, usd_ngn_rate), salary.meets_floor(parsed, floor_ngn_monthly)

.env variables: USD_NGN_RATE (default 1600) -- read only by the CLI above; library callers
        pass the rate in, it is never hard-coded in the parsing logic.
Files: none.  State: none.
Output: CLI prints the parsed range and the floor verdict.

Rules:
- Currency is required and never guessed: NGN (naira sign, "NGN", or a standalone "N") or USD
  ("$", "USD"). Only numbers directly tied to a marker are pay (phones, dates, headcounts are
  ignored; leading-zero and % figures rejected). No anchored amount, or both kinds -> None.
- Period: hour/day/week/month/year words and abbreviations (mo, pm, pa) only when adjacent to the
  amount (right after it with no digit or punctuation break, or right before it). Annualised figures are
  divided by 12. Assumptions: hourly = 40 h/week x 52 weeks / 12 (~173.3 h/month); daily = 5
  days/week x 52 / 12 (~21.7 days/month); weekly = 52 / 12.
- No period stated: USD is annual (job-listing convention). NGN under 2,000,000 is monthly,
  otherwise annual.
- "k" / "m" suffixes expand; a comma followed by a non-3-digit group ("35,3k") is a decimal
  comma. Only the first two figures are used (min, max); a reversed pair is sorted.
- meets_floor compares the TOP of the range. None -> "unknown" (never "fail"): a missing salary
  must not gate a job out.
"""
import argparse
import os
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:  # allow `python tools/salary.py`
    sys.path.insert(0, str(ROOT))

ANNUAL_THRESHOLD_NGN = 2_000_000
# Sanity ceiling on the final monthly NGN figure (~$31k/month): above it the number is a phone or
# account number that touched a currency-like marker, so the parse is untrustworthy -> None.
MAX_MONTHLY_NGN = 50_000_000

# Monthly multiplier per canonical period (applied to the stated amount).
_PERIOD_TO_MONTHLY = {
    "hour": 40 * 52 / 12,
    "day": 5 * 52 / 12,
    "week": 52 / 12,
    "month": 1.0,
    "year": 1 / 12,
}
_PERIOD_PATTERNS = [  # ordered by tie-break priority: month wins a genuine tie (Nigerian convention)
    ("month", r"(?<![a-z])(?:monthly|month|mo|mth|pm)(?![a-z])"),
    ("year", r"(?<![a-z])(?:annually|annual|annum|yearly|year|pa)(?![a-z])"),
    ("week", r"(?<![a-z])(?:weekly|week)(?![a-z])"),
    ("day", r"(?<![a-z])(?:daily|day)(?![a-z])"),
    ("hour", r"(?<![a-z])(?:hourly|hours|hour|hrs|hr)(?![a-z])"),
]
# An amount only counts when tied to a currency marker (prefix "₦250,000", "USD 5k" or suffix
# "250,000 NGN"); numbers elsewhere (phones, dates, headcounts) are never pay.
_NUM = r"\d{1,3}(?: \d{3})+(?!\d)|\d+(?:,\d+)*(?:\.\d+)?"
_AMT = rf"(?:{_NUM})\s*(?:[kKmM])?(?![A-Za-z\d])(?!\s*%)"
_PRE = r"(?:(?:₦|(?<![A-Za-z])(?i:ngn|usd)|\$)\s*|(?<![A-Za-z])N(?=\d))"  # bare "N" must touch the digit
_RANGE = r"\s*(?:-|–|—|(?<![A-Za-z])to(?![A-Za-z]))\s*"
_PREFIXED = re.compile(
    rf"(?P<cur>{_PRE})(?P<a>{_AMT})(?:{_RANGE}(?P<cur2>{_PRE})?(?P<b>{_AMT}))?"
)
_SUFFIXED = re.compile(
    rf"(?<![\w,.])(?P<a>{_AMT})(?:{_RANGE}(?P<b>{_AMT}))?\s*(?P<cur>(?<![A-Za-z])(?i:ngn|usd)(?![A-Za-z]))"
)
_FIGURE = re.compile(rf"({_NUM})\s*([kKmM])?")


def _currency(marker: str) -> str:
    return "USD" if marker.startswith("$") or marker.lower().startswith("usd") else "NGN"


def _to_number(token: str) -> float | None:
    m = _FIGURE.match(token.strip())
    raw, suffix = m.group(1), m.group(2)
    if raw.startswith("0") and not raw.startswith("0."):
        return None  # leading zero: phone number or code, not pay
    raw = raw.replace(" ", "")
    if "," in raw:
        head, _, tail = raw.rpartition(",")
        # "35,3k": a final comma group that is not exactly 3 digits is a decimal comma.
        raw = f"{head.replace(',', '')}.{tail}" if len(tail) != 3 and "." not in raw else raw.replace(",", "")
    return float(raw) * {"k": 1_000, "m": 1_000_000}.get((suffix or "").lower(), 1)


def _period(text: str, start: int, end: int) -> str | None:
    """Period token nearest the amount: after it (no digit/sentence break within 20 chars, so
    "$2,000 per month" and "$20/hour" work) or directly before it ("Monthly: N250,000"). The
    smaller gap wins; a genuine tie goes to the earlier _PERIOD_PATTERNS entry (month first)."""
    after = re.match(r"[^\d.,;:\n]{0,20}", text[end:]).group(0).lower()
    before = re.search(r"([a-z.]+)\s*[:\-]?\s*$", text[:start].lower())
    cands = []  # (distance, priority, name)
    for prio, (name, pat) in enumerate(_PERIOD_PATTERNS):
        for m in re.finditer(pat, after):
            cands.append((m.start(), prio, name))
        if before and re.fullmatch(pat, before.group(1)):
            cands.append((len(text[:start]) - before.end(1), prio, name))
    return min(cands)[2] if cands else None


_UNIT_AFTER = re.compile(r"\s+(?:hours?|hrs?|days?|weeks?|months?|years?)(?![A-Za-z])", re.I)
_DOTTED = re.compile(r"(?<![A-Za-z])p\.([am])(?![A-Za-z])\.?", re.I)


def _partner_ok(m: re.Match, a: float, b: float, text: str) -> bool:
    """An unanchored range partner ("- 40 hours/week") must exceed the first amount and not be a
    count of time units. A currency-anchored or k/m-suffixed partner is accepted outright."""
    cur2 = m.groupdict().get("cur2")
    if cur2 or m.groupdict().get("cur") and m.re is _SUFFIXED or m.group("b").rstrip()[-1:] in "kKmM":
        return True
    return b > a and not _UNIT_AFTER.match(text, m.end("b"))


def _evaluate(m: re.Match, text: str, is_usd: bool, rate: float):
    """-> (has_explicit_period, (min, max) NGN/month) for one anchored amount, or None if invalid."""
    figures = [_to_number(m.group("a"))]
    end = m.end("a")
    if m.group("b"):
        b = _to_number(m.group("b"))
        if b is not None and figures[0] is not None and _partner_ok(m, figures[0], b, text):
            figures.append(b)
            end = m.end()
    if None in figures or min(figures) <= 0:
        return None
    ngn = sorted(f * (rate if is_usd else 1.0) for f in figures)
    period = _period(text, m.start(), end)
    explicit = period is not None
    if period is None:
        # USD: a bare dollar figure means per year. NGN: 2M threshold (naira are quoted monthly).
        period = "year" if is_usd or ngn[-1] >= ANNUAL_THRESHOLD_NGN else "month"
    factor = _PERIOD_TO_MONTHLY[period]
    return explicit, (round(ngn[0] * factor), round(ngn[-1] * factor))


def parse(text: str | None, usd_ngn_rate: float) -> tuple[int, int] | None:
    """Return (min, max) NGN per month, or None when absent, unparseable or currency-less.

    With several anchored amounts (fees, bonuses, budgets), the one with an adjacent period word
    is the salary; if none or several have one, the lowest (conservative) wins."""
    if not text:
        return None
    text = _DOTTED.sub(lambda m: "p" + m.group(1).lower(), text)  # p.a. -> pa, p.m. -> pm
    matches = list(_PREFIXED.finditer(text)) + list(_SUFFIXED.finditer(text))
    currencies = {_currency(m.group("cur")) for m in matches}
    currencies |= {_currency(m.groupdict()["cur2"]) for m in matches if m.groupdict().get("cur2")}
    if len(currencies) != 1:  # no anchored amount, or conflicting currencies: never guess
        return None
    results = [r for m in matches if (r := _evaluate(m, text, currencies == {"USD"}, usd_ngn_rate))]
    if not results:
        return None
    explicit = [r for r in results if r[0]] or results
    best = min(explicit, key=lambda r: r[1][::-1])[1]
    return None if max(best) > MAX_MONTHLY_NGN else best


def meets_floor(parsed: tuple[int, int] | None, floor_ngn_monthly: int) -> str:
    """'pass' if the top of the range reaches the floor, 'fail' if not, 'unknown' if no salary."""
    if parsed is None:
        return "unknown"
    return "pass" if max(parsed) >= floor_ngn_monthly else "fail"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("text")
    ap.add_argument("--rate", type=float, default=float(os.environ.get("USD_NGN_RATE", 1600)))
    ap.add_argument("--floor", type=int, default=200_000)
    args = ap.parse_args()
    parsed = parse(args.text, args.rate)
    print(parsed, meets_floor(parsed, args.floor))


if __name__ == "__main__":
    main()
