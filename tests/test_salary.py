import pytest

from tools.salary import meets_floor, parse


@pytest.mark.parametrize("text,expected", [
    ("₦250,000 - ₦400,000 per month", (250_000, 400_000)),
    ("NGN 300k monthly",              (300_000, 300_000)),
    ("₦3,600,000 per annum",          (300_000, 300_000)),
    ("$2,000 per month",              (3_200_000, 3_200_000)),
    ("$48,000 a year",                (6_400_000, 6_400_000)),
])
def test_parses_to_monthly_ngn(text, expected):
    assert parse(text, usd_ngn_rate=1600) == expected


# Review Focus 1: salary absent or unparseable
@pytest.mark.parametrize("text", [None, "", "Competitive salary", "Attractive remuneration"])
def test_unparseable_salary_returns_none(text):
    assert parse(text, usd_ngn_rate=1600) is None


def test_unknown_salary_is_unknown_not_fail():
    assert meets_floor(None, 200_000) == "unknown"


def test_range_passes_when_its_top_clears_the_floor():
    assert meets_floor((150_000, 260_000), 200_000) == "pass"


def test_range_fails_only_when_its_top_is_below_the_floor():
    assert meets_floor((80_000, 120_000), 200_000) == "fail"


# Real-world shapes emitted by the harvesters
@pytest.mark.parametrize("text,expected", [
    ("USD 120,000 - 150,000 per year", (16_000_000, 20_000_000)),
    ("$170k - $200k",                  (22_666_667, 26_666_667)),  # no period: annual
    ("$14 - $20/hour",                 (3_882_667, 5_546_667)),    # 14*1600*173.33
    ("$35,3k- $52k",                   (4_706_667, 6_933_333)),    # malformed comma = 35.3k
    ("USD 5,000 per week",             (34_666_667, 34_666_667)),
    ("USD 100 per day",                (3_466_667, 3_466_667)),
    ("₦150,000 per month",             (150_000, 150_000)),
    ("N250,000 - N400,000",            (250_000, 400_000)),        # no period, under 2M: monthly
    ("₦5,000,000",                     (416_667, 416_667)),        # no period, >= 2M: annual
    ("NGN 2m pa",                      (166_667, 166_667)),
    ("₦400,000 - ₦250,000 pm",         (250_000, 400_000)),        # reversed order is sorted
])
def test_real_world_shapes(text, expected):
    assert parse(text, usd_ngn_rate=1600) == expected


@pytest.mark.parametrize("text", [
    "Confidential",
    "250,000 per month",     # no currency marker: never guess
    "$100 or ₦100,000",      # conflicting currencies
    "$0",
])
def test_no_currency_or_conflict_is_none(text):
    assert parse(text, usd_ngn_rate=1600) is None


def test_rate_is_a_parameter():
    assert parse("$1,000 per month", usd_ngn_rate=1500) == (1_500_000, 1_500_000)


@pytest.mark.parametrize("parsed,expected", [
    ((200_000, 200_000), "pass"),
    ((199_999, 199_999), "fail"),
])
def test_floor_boundary(parsed, expected):
    assert meets_floor(parsed, 200_000) == expected


@pytest.mark.parametrize("text,expected", [
    ("$170k - $200k", (22_666_667, 26_666_667)),  # bare USD: annual
    ("$500",          (66_667, 66_667)),          # bare USD: annual, not monthly
    ("₦250,000",      (250_000, 250_000)),        # bare NGN under 2M: monthly
    ("₦3,600,000",    (300_000, 300_000)),        # bare NGN at/over 2M: annual
])
def test_no_period_defaults(text, expected):
    assert parse(text, usd_ngn_rate=1600) == expected


# Amounts must be anchored to a currency marker; periods must sit next to the amount.
@pytest.mark.parametrize("text,expected", [
    ("₦100,000 monthly, call 08012345678",         (100_000, 100_000)),
    ("₦100,000 per month. Hiring 3000000 people",  (100_000, 100_000)),
    ("Lagos, 2026-11-01, N350,000",                (350_000, 350_000)),
    ("₦300,000 monthly, 10% bonus",                (300_000, 300_000)),
    ("₦150,000 monthly, 5 days a week",            (150_000, 150_000)),
    ("₦100,000 monthly. Apply daily",              (100_000, 100_000)),
    ("₦100,000 per month, 40 hours weekly",        (100_000, 100_000)),
    ("Monthly: ₦250,000 to ₦300,000",              (250_000, 300_000)),
    ("₦250,000 NGN per month",                     (250_000, 250_000)),
    ("250,000 NGN per month",                      (250_000, 250_000)),
    ("$3,000 per mo",                              (4_800_000, 4_800_000)),
    ("₦ 250 000",                                  (250_000, 250_000)),
    ("₦250 000 - ₦400 000 per month",              (250_000, 400_000)),
    ("Call 0801 234 5678. ₦120,000 per month",     (120_000, 120_000)),
    ("N350,000 - 400,000 monthly",                 (350_000, 400_000)),
    ("₦200k–₦300k/mo",                             (200_000, 300_000)),
    ("₦50,000 weekly, 40 hours",                   (216_667, 216_667)),
    ("Lagos 2026-11-01 ₦150,000 daily, apply monthly", (3_250_000, 3_250_000)),
    ("$2,000 per month, 5 days a week",            (3_200_000, 3_200_000)),
])
def test_amounts_anchored_and_period_adjacent(text, expected):
    assert parse(text, usd_ngn_rate=1600) == expected


@pytest.mark.parametrize("text", [
    "Call 08012345678 for details",
    "Posted 2026-11-01, 3000000 applicants, 15% growth",
    "5 days a week, 40 hours weekly",
    "₦08012345678",
    "10% of ₦ nothing",
    "N 2026 deadline, 3 openings",
])
def test_numbers_not_tied_to_a_currency_are_not_pay(text):
    assert parse(text, usd_ngn_rate=1600) is None


def test_meets_floor_uses_the_top_even_for_unsorted_tuples():
    assert meets_floor((260_000, 150_000), 200_000) == "pass"
