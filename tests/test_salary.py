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
