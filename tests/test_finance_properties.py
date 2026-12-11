"""Property-style tests for the deterministic financial engine (seeded, reproducible, no extra deps)."""
import math
import random

import pytest

from startupiq import finance_model as FM
from startupiq.finance_model import Drivers, plausibility_flags, simulate
from tests import fixtures as F

RNG_SEED = 20261211
N = 150


def rand_drivers(rng, **fixed):
    d = dict(arpc=rng.uniform(1, 500), new1=rng.uniform(0, 200), growth_pct=rng.uniform(-10, 15),
             churn_pct=rng.uniform(0, 30), var_pct=rng.uniform(0, 90), cac=rng.uniform(0, 400),
             fixed=rng.uniform(0, 20000), funding=rng.uniform(0, 200000), tax_pct=rng.uniform(0, 40),
             startup_costs_total=rng.uniform(0, 50000))
    d.update(fixed)
    return Drivers(**d)


def cases(n=N, **fixed):
    rng = random.Random(RNG_SEED)
    return [rand_drivers(rng, **fixed) for _ in range(n)]


def clone(d, **kw):
    vals = dict(arpc=d.arpc, new1=d.new1, growth_pct=d.growth_pct, churn_pct=d.churn_pct, var_pct=d.var_pct, cac=d.cac,
                fixed=d.fixed, funding=d.funding, tax_pct=d.tax_pct, startup_costs_total=d.startup_costs_total)
    vals.update(kw)
    return Drivers(**vals)


# ------------------------------------------------------------------ accounting identities
def test_every_month_obeys_the_accounting_identities():
    for d in cases():
        rows, _ = simulate(d)
        assert [r.month for r in rows] == list(range(1, 25))
        prev_cash = d.funding - d.startup_costs_total
        for r in rows:
            assert r.customers >= 0 and r.new_customers >= 0
            assert abs(r.revenue - r.customers * d.arpc) <= 0.01 + d.arpc * 0.006
            assert abs(r.variable_costs - r.revenue * d.var_pct / 100) <= 0.02
            assert abs(r.operating_profit - (r.revenue - r.variable_costs - r.marketing_spend - r.fixed_costs)) <= 0.03
            assert r.tax == 0 or r.operating_profit > 0
            assert abs(r.net_profit - (r.operating_profit - r.tax)) <= 0.02
            assert r.cash_flow == r.net_profit
            assert abs(r.cash_balance - (prev_cash + r.net_profit)) <= 0.02
            prev_cash = r.cash_balance


def test_ending_cash_reconciles_with_funding_startup_costs_and_profits():
    for d in cases():
        rows, m = simulate(d)
        assert abs(m.ending_cash_24m - (d.funding - d.startup_costs_total + sum(r.net_profit for r in rows))) <= 0.5


def test_customer_recurrence_matches_the_definition():
    for d in cases(40):
        rows, _ = simulate(d)
        for a, b in zip(rows, rows[1:]):
            expected = a.customers * (1 - d.churn_pct / 100) + b.new_customers
            assert abs(b.customers - expected) <= 0.02 + 1e-6 * expected


# ------------------------------------------------------------------ metric consistency
def test_min_cash_cash_out_and_capital_metrics_agree_with_the_monthly_rows():
    for d in cases():
        rows, m = simulate(d)
        lowest = min(r.cash_balance for r in rows)
        assert m.min_cash == lowest and rows[m.min_cash_month - 1].cash_balance == lowest
        first_neg = next((r.month for r in rows if r.cash_balance < 0), None)
        assert m.cash_out_month == first_neg and (m.cash_out_month is None) == (lowest >= 0)
        assert abs(m.additional_capital_required - max(0.0, -lowest)) <= 0.01
        assert abs(m.recommended_raise - 1.2 * m.additional_capital_required) <= 0.02
        assert m.revenue_24m >= m.revenue_12m - 1e-6
        be = next((r.month for r in rows if r.operating_profit >= 0), None)
        assert m.operating_break_even_month == be


def test_recommended_raise_actually_prevents_running_out_of_cash():
    checked = 0
    for d in cases(200):
        _, m = simulate(d)
        if m.recommended_raise > 0:
            funded = clone(d, funding=d.funding + m.recommended_raise)
            _, m2 = simulate(funded)
            assert m2.min_cash >= 0 and m2.cash_out_month is None and m2.recommended_raise == 0
            checked += 1
    assert checked > 20            # the property was exercised on a meaningful number of cases


def test_unit_economics_formulas():
    for d in cases():
        _, m = simulate(d)
        contrib = d.arpc * (1 - d.var_pct / 100)
        assert abs(m.contribution_per_customer_monthly - contrib) <= 1e-3
        if d.churn_pct > 0:
            assert abs(m.ltv - contrib / (d.churn_pct / 100)) <= 0.01 + 1e-6 * m.ltv
        if contrib > 0 and d.fixed > 0:
            assert abs(m.break_even_customers - d.fixed / contrib) <= 0.01 + 1e-6 * m.break_even_customers
        if contrib > 0 and d.cac > 0:
            assert abs(m.cac_payback_months - d.cac / contrib) <= 0.01 + 1e-6 * m.cac_payback_months


# ------------------------------------------------------------------ monotonicity
def test_more_funding_never_lowers_cash_and_raises_it_one_for_one():
    for d in cases(60):
        _, a = simulate(d)
        _, b = simulate(clone(d, funding=d.funding + 1000))
        assert abs((b.ending_cash_24m - a.ending_cash_24m) - 1000) <= 0.5 and b.additional_capital_required <= a.additional_capital_required + 0.01


def test_higher_churn_never_increases_customers():
    for d in cases(60, churn_pct=5):
        worse = clone(d, churn_pct=15)
        assert simulate(worse)[1].customers_24m <= simulate(d)[1].customers_24m + 1e-6


def test_higher_price_and_lower_fixed_costs_never_hurt_operating_profit():
    for d in cases(60):
        base = simulate(d)[1].operating_profit_24m
        assert simulate(clone(d, arpc=d.arpc * 1.2))[1].operating_profit_24m >= base - 1e-6
        assert simulate(clone(d, fixed=d.fixed * 0.8))[1].operating_profit_24m >= base - 1e-6


def test_with_free_acquisition_better_scenario_drivers_never_lose_money_relative_to_worse():
    """With cac = 0 more customers always helps, so scenario ordering is guaranteed; with cac > 0 it is not."""
    for d in cases(60, cac=0):
        better = clone(d, new1=d.new1 * 1.3, churn_pct=d.churn_pct * 0.8, arpc=d.arpc * 1.1, fixed=d.fixed * 0.9)
        worse = clone(d, new1=d.new1 * 0.6, churn_pct=min(100, d.churn_pct * 1.4), arpc=d.arpc * 0.9, fixed=d.fixed * 1.1)
        c_b, c_m, c_w = (simulate(x)[1].ending_cash_24m for x in (better, d, worse))
        assert c_b >= c_m - 1e-6 and c_m >= c_w - 1e-6


def test_expensive_acquisition_can_make_the_optimistic_scenario_burn_more_cash():
    """Documents why the engine does not assume 'optimistic >= realistic': growth costs money when CAC is high."""
    d = Drivers(arpc=10, new1=10, growth_pct=0, churn_pct=10, var_pct=20, cac=500, fixed=0, funding=0, tax_pct=0,
                startup_costs_total=0)
    more_growth = clone(d, new1=20)
    assert simulate(more_growth)[1].min_cash < simulate(d)[1].min_cash


# ------------------------------------------------------------------ edge cases
def test_zero_and_full_variable_cost_edge_cases():
    _, zero_contrib = simulate(Drivers(0, 10, 0, 5, 0, 5, 100, 1000, 0, 0))
    assert zero_contrib.break_even_customers is None and zero_contrib.cac_payback_months is None and zero_contrib.ltv == 0
    _, full_var = simulate(Drivers(50, 10, 0, 5, 100, 5, 100, 1000, 0, 0))
    assert full_var.break_even_customers is None and full_var.contribution_per_customer_monthly == 0


def test_zero_customers_and_zero_costs():
    rows, m = simulate(Drivers(10, 0, 0, 5, 0, 0, 0, 500, 0, 0))
    assert all(r.customers == 0 and r.revenue == 0 for r in rows) and m.ending_cash_24m == 500
    assert m.operating_break_even_month == 1 and m.recommended_raise == 0 and m.cash_out_month is None


def test_full_churn_keeps_only_each_months_new_customers():
    rows, _ = simulate(Drivers(10, 7, 0, 100, 0, 0, 0, 0, 0, 0))
    assert all(r.customers == 7 for r in rows)


def test_negative_growth_decays_acquisition_and_extreme_growth_is_capped():
    rows, _ = simulate(Drivers(10, 100, -50, 0, 0, 0, 0, 0, 0, 0))
    assert rows[0].new_customers == 100 and rows[1].new_customers == 50 and rows[-1].new_customers < 0.01
    rows, _ = simulate(Drivers(10, 1e6, 100, 0, 0, 0, 0, 0, 0, 0))
    assert max(r.new_customers for r in rows) <= FM.MAX_NEW_CUSTOMERS


def test_custom_horizon_and_tax_without_loss_carryforward():
    rows, m = simulate(Drivers(100, 1, 0, 0, 0, 0, 50, 0, 50, 0), months=6)
    assert len(rows) == 6 and m.revenue_12m == m.revenue_24m          # slices cope with short horizons
    losses_then_profit = simulate(Drivers(100, 1, 100, 0, 0, 0, 150, 0, 25, 0))[0]
    taxed = [r for r in losses_then_profit if r.operating_profit > 0]
    assert taxed and all(abs(r.tax - r.operating_profit * 0.25) <= 0.01 for r in taxed)


# ------------------------------------------------------------------ validation boundaries
VALID = dict(arpc=10, new1=10, growth_pct=0, churn_pct=5, var_pct=20, cac=5, fixed=100, funding=1000, tax_pct=20, startup_costs_total=0)


@pytest.mark.parametrize("field,lo,hi", [("arpc", 0, 1e9), ("new1", 0, FM.MAX_NEW_CUSTOMERS), ("growth_pct", -50, 100),
                                         ("churn_pct", 0, 100), ("var_pct", 0, 100), ("cac", 0, 1e9), ("fixed", 0, 1e12),
                                         ("funding", 0, 1e13), ("tax_pct", 0, 100), ("startup_costs_total", 0, 1e13)])
def test_driver_bounds_are_inclusive_and_reject_outside_values(field, lo, hi):
    assert Drivers(**{**VALID, field: lo}).validate() == [] and Drivers(**{**VALID, field: hi}).validate() == []
    for bad in (lo - 0.01 if lo else -0.01, hi * 1.0001 + 1):
        assert Drivers(**{**VALID, field: bad}).validate(), (field, bad)
    for bad in (math.nan, math.inf, -math.inf, None):
        assert Drivers(**{**VALID, field: bad}).validate(), (field, bad)


# ------------------------------------------------------------------ plausibility flags, boundary by boundary
def flags(**kw):
    return " | ".join(plausibility_flags(Drivers(**{**VALID, **kw})))


@pytest.mark.parametrize("kw,needle,fires", [
    ({"growth_pct": 20}, "growth", False), ({"growth_pct": 20.01}, "growth", True),
    ({"churn_pct": 0}, "Churn is 0%", True), ({"churn_pct": 0.99}, "far below typical", True), ({"churn_pct": 1}, "churn", False),
    ({"var_pct": 4.99}, "unusually low", True), ({"var_pct": 5}, "unusually low", False),
    ({"cac": 0}, "acquisition cost is 0", True), ({"cac": 0.01}, "acquisition cost is 0", False),
    ({"tax_pct": 60}, "Tax rate", False), ({"tax_pct": 60.01}, "Tax rate", True),
    ({"funding": 99, "startup_costs_total": 100}, "lower than total startup costs", True),
    ({"funding": 100, "startup_costs_total": 100}, "lower than total startup costs", False)])
def test_plausibility_flag_boundaries(kw, needle, fires):
    assert (needle in flags(**kw)) is fires


def test_cac_payback_flag_triggers_just_above_36_months():
    contribution = 10 * 0.8
    assert "36 months" not in flags(cac=36 * contribution)
    assert "36 months" in flags(cac=36 * contribution + 1)


def test_sane_inputs_raise_no_flags():
    assert plausibility_flags(Drivers(**VALID)) == []


# ------------------------------------------------------------------ scenario assembly
def test_scenario_drivers_apply_multipliers_and_clamp_churn():
    a = F.assumptions_obj()
    base, missing = FM.drivers_from_assumptions(a)
    assert missing == [] and base.startup_costs_total == 8000
    opt = FM.apply_adjustment(base, a.optimistic)
    assert opt.new1 == base.new1 * 1.3 and opt.arpc == base.arpc * 1.1 and opt.fixed == base.fixed * 0.95 and opt.growth_pct == base.growth_pct
    clamp = FM.apply_adjustment(clone(base, churn_pct=60), a.pessimistic.model_copy(update={"churn_mult": 3.0}))
    assert clamp.churn_pct == 100


def test_invalid_scenario_drivers_name_the_scenario():
    a = F.assumptions_obj(new_customers_month1=F.A(9e6, "customers"))
    with pytest.raises(ValueError, match="optimistic scenario"):
        FM.run_scenarios(a)


def test_missing_driver_names_are_reported_in_the_flags():
    a = F.assumptions_obj(monthly_churn_pct=F.A(None, "%"), cac_per_new_customer=F.A(None, "USD"), missing_inputs=["extra note"])
    rep = FM.run_scenarios(a)
    text = " ".join(rep.plausibility_flags)
    assert rep.status == "insufficient_inputs" and "monthly_churn_pct" in text and "cac_per_new_customer" in text and "extra note" in text


def test_compact_results_and_allowed_numbers_contents():
    rep = F.fin_report()
    c = FM.compact_results(rep)
    assert [r["month"] for r in c["realistic_quarterly_rows"]] == [1, 3, 6, 9, 12, 15, 18, 21, 24]
    assert set(c["scenarios"]) == {"optimistic", "realistic", "pessimistic"}
    real = rep.scenarios[1].metrics
    allowed = FM.allowed_numbers(rep)
    for v in (real.recommended_raise, real.revenue_12m, rep.startup_costs_total, 220, 9000, 20000):
        assert any(abs(v - a) < 1e-6 for a in allowed), v
    insufficient = FM.compact_results(FM.run_scenarios(F.assumptions_obj(avg_revenue_per_customer_monthly=F.A(None, "USD"), missing_inputs=["x"])))
    assert insufficient["scenarios"] == {} and "realistic_quarterly_rows" not in insufficient


def test_buffer_constant_is_consistent_with_the_documented_simplification():
    assert f"{int(FM.RAISE_BUFFER * 100)}% buffer" in " ".join(FM.SIMPLIFICATIONS)
