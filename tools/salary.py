"""Normalize free-text salary to a (min, max) range in NGN per month, and gate it on a floor.

Usage:  python tools/salary.py "TEXT" [--rate N] [--floor N]   (quick manual check)
        library: salary.parse(text, usd_ngn_rate), salary.meets_floor(parsed, floor_ngn_monthly)

.env variables: USD_NGN_RATE (default 1600) -- read only by the CLI above; library callers
        pass the rate in, it is never hard-coded in the parsing logic.
Files: none.  State: none.
Output: CLI prints the parsed range and the floor verdict.

Rules:
- Currency is required and never guessed: NGN (naira sign, "NGN", or a standalone "N" before a
  digit) or USD ("$", "USD"). No marker, or both kinds present, -> None.
- Period: hour/day/week/month/year words and abbreviations (pm, pa). Annualised figures are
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

# Monthly multiplier per canonical period (applied to the stated amount).
_PERIOD_TO_MONTHLY = {
    "hour": 40 * 52 / 12,
    "day": 5 * 52 / 12,
    "week": 52 / 12,
    "month": 1.0,
    "year": 1 / 12,
}
# Order matters: first match wins (so "per hour" is not read as a month word, etc).
_PERIOD_PATTERNS = [
    ("hour", r"\b(?:hour|hours|hourly|hr|hrs)\b"),
    ("day", r"\b(?:day|daily)\b"),
    ("week", r"\b(?:week|weekly)\b"),
    ("month", r"\b(?:month|monthly|pm|p\.m\.?)(?![a-z])"),
    ("year", r"\b(?:annum|year|yearly|annual|annually|pa|p\.a\.?)(?![a-z])"),
]
_NUMBER = re.compile(r"(\d[\d,]*(?:\.\d+)?)([kKmM])?(?![A-Za-z])")
_NGN = re.compile(r"₦|\bNGN\b|(?<![A-Za-z])N(?=\s*\d)")
_NGN_WORD = re.compile(r"\bngn\b", re.IGNORECASE)
_USD = re.compile(r"\$|\busd\b", re.IGNORECASE)


def _to_number(raw: str, suffix: str | None) -> float:
    if "," in raw:
        head, _, tail = raw.rpartition(",")
        # "35,3k": a final comma group that is not exactly 3 digits is a decimal comma.
        raw = f"{head.replace(',', '')}.{tail}" if len(tail) != 3 and "." not in raw else raw.replace(",", "")
    value = float(raw)
    return value * {"k": 1_000, "m": 1_000_000}.get((suffix or "").lower(), 1)


def _period(text: str) -> str | None:
    lowered = text.lower()
    for name, pattern in _PERIOD_PATTERNS:
        if re.search(pattern, lowered):
            return name
    return None


def parse(text: str | None, usd_ngn_rate: float) -> tuple[int, int] | None:
    """Return (min, max) NGN per month, or None when absent, unparseable or currency-less."""
    if not text:
        return None
    is_ngn = bool(_NGN.search(text) or _NGN_WORD.search(text))
    is_usd = bool(_USD.search(text))
    if is_ngn == is_usd:  # neither marker, or conflicting markers: never guess
        return None
    figures = [_to_number(m.group(1), m.group(2)) for m in _NUMBER.finditer(text)][:2]
    figures = [f for f in figures if f > 0]
    if not figures:
        return None
    rate = usd_ngn_rate if is_usd else 1.0
    ngn = sorted(f * rate for f in figures)
    period = _period(text)
    if period is None:
        # USD: a bare dollar figure means per year. NGN: 2M threshold (naira are quoted monthly).
        period = "year" if is_usd or ngn[-1] >= ANNUAL_THRESHOLD_NGN else "month"
    factor = _PERIOD_TO_MONTHLY[period]
    low, high = (round(v * factor) for v in (ngn[0], ngn[-1]))
    return low, high


def meets_floor(parsed: tuple[int, int] | None, floor_ngn_monthly: int) -> str:
    """'pass' if the top of the range reaches the floor, 'fail' if not, 'unknown' if no salary."""
    if parsed is None:
        return "unknown"
    return "pass" if parsed[1] >= floor_ngn_monthly else "fail"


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
