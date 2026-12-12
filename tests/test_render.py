from startupiq.render import dedupe_items, fmt_money, suggest_currency

USER_LIST = [
    "Validate local market demand and customer willingness to pay $140/month",
    "Validate customer demand and willingness to pay 140.0 USD per month for weekly stunt sessions via pre-sales.",
    "Conduct local pre-sales to validate customer willingness to pay 140.00 USD monthly for superhero stunt classes.",
    "Obtain binding vendor quotes for rigging ($25,000 baseline budget)",
    "Obtain binding vendor quotes for rigging (budgeted at 25000.0 USD)",
    "Test local digital ad conversion rates against the $75 CAC",
    "Test digital marketing conversion rates locally against 75.0 USD CAC",
    "Confirm local zoning rules for the facility",
]


def test_repeated_verify_items_collapse():
    out = dedupe_items(USER_LIST)
    assert len(out) <= 4 and out[0] == USER_LIST[0]


def test_distinct_items_are_kept_and_limit_applies():
    items = ["Interview bakery owners about pricing", "Check food licence rules in Pune",
             "Get two courier quotes for cold delivery", "Test an Instagram ad with Rs 2000", "Ask schools about bottle volumes"]
    assert dedupe_items(items) == items and len(dedupe_items(items, limit=2)) == 2


def test_currency_and_money_formats():
    assert suggest_currency("Bengaluru, India") == "INR" and suggest_currency("") == "USD"
    assert fmt_money(7327974, "INR") == "₹73.28 lakh" and fmt_money(12345678, "INR").endswith("crore")
    assert fmt_money(1234567, "USD") == "$1.23M" and fmt_money(None) == "Unknown"
