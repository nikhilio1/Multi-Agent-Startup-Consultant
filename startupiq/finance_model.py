"""Deterministic financial engine. The LLM never does arithmetic: it proposes labelled
assumptions, this module computes, and a second LLM pass only interprets the results.

Simplifications (reported verbatim in every FinancialReport):
* Cash flow equals net profit (no receivables, inventory or capex after month 0).
* Tax is charged on positive monthly operating profit only; losses are not carried forward
  (conservative).
* Revenue is earned on end-of-month active customers.
* Startup costs are paid in month 0 out of initial funding.
"""
import math
from typing import List, Optional, Tuple

from .schemas import (FinancialAssumptions, FinancialReport, MonthRow, ScenarioAdjustment,
                      ScenarioMetrics, ScenarioResult)

HORIZON_MONTHS = 24
RAISE_BUFFER = 0.20
MAX_NEW_CUSTOMERS = 1e7

SIMPLIFICATIONS = [
    "Cash flow equals net profit: no receivables, inventory or capital expenditure after month 0.",
    "Tax applies to positive monthly operating profit only; losses are not carried forward.",
    "Revenue is earned on end-of-month active customers.",
    "Startup costs are paid in month 0 from initial funding.",
    f"Recommended raise = cash shortfall plus a {int(RAISE_BUFFER * 100)}% buffer.",
]

REQUIRED_DRIVERS = [
    "avg_revenue_per_customer_monthly", "new_customers_month1",
    "monthly_growth_of_new_customers_pct", "monthly_churn_pct",
    "variable_cost_pct_of_revenue", "cac_per_new_customer", "fixed_costs_monthly",
    "initial_funding", "tax_rate_pct",
]


class Drivers:
    """Plain numeric drivers for one scenario."""

    def __init__(self, arpc, new1, growth_pct, churn_pct, var_pct, cac, fixed, funding,
                 tax_pct, startup_costs_total):
        self.arpc, self.new1, self.growth_pct, self.churn_pct = arpc, new1, growth_pct, churn_pct
        self.var_pct, self.cac, self.fixed, self.funding = var_pct, cac, fixed, funding
        self.tax_pct, self.startup_costs_total = tax_pct, startup_costs_total

    def validate(self) -> List[str]:
        errs = []
        for name, val, lo, hi in [
            ("avg revenue per customer", self.arpc, 0, 1e9), ("new customers month 1", self.new1, 0, MAX_NEW_CUSTOMERS),
            ("growth %", self.growth_pct, -50, 100), ("churn %", self.churn_pct, 0, 100),
            ("variable cost %", self.var_pct, 0, 100), ("CAC", self.cac, 0, 1e9),
            ("fixed costs", self.fixed, 0, 1e12), ("initial funding", self.funding, 0, 1e13),
            ("tax %", self.tax_pct, 0, 100), ("startup costs", self.startup_costs_total, 0, 1e13),
        ]:
            if val is None or not math.isfinite(val):
                errs.append(f"{name} is not a finite number")
            elif not lo <= val <= hi:
                errs.append(f"{name} must be between {lo:g} and {hi:g} (got {val:g})")
        return errs


def drivers_from_assumptions(a: FinancialAssumptions) -> Tuple[Optional[Drivers], List[str]]:
    """Return (drivers, missing). Missing = driver names whose value is null (UNKNOWN)."""
    vals = {k: getattr(a, k).value for k in REQUIRED_DRIVERS}
    missing = [k for k, v in vals.items() if v is None]
    if missing:
        return None, missing
    return Drivers(vals["avg_revenue_per_customer_monthly"], vals["new_customers_month1"],
                   vals["monthly_growth_of_new_customers_pct"], vals["monthly_churn_pct"],
                   vals["variable_cost_pct_of_revenue"], vals["cac_per_new_customer"],
                   vals["fixed_costs_monthly"], vals["initial_funding"], vals["tax_rate_pct"],
                   sum(c.amount for c in a.startup_costs)), []


def apply_adjustment(d: Drivers, adj: ScenarioAdjustment) -> Drivers:
    return Drivers(d.arpc * adj.price_mult, d.new1 * adj.new_customers_mult, d.growth_pct,
                   min(100.0, d.churn_pct * adj.churn_mult), d.var_pct, d.cac * adj.cac_mult,
                   d.fixed * adj.fixed_costs_mult, d.funding, d.tax_pct, d.startup_costs_total)


def simulate(d: Drivers, months: int = HORIZON_MONTHS) -> Tuple[List[MonthRow], ScenarioMetrics]:
    cash = d.funding - d.startup_costs_total
    customers, rows = 0.0, []
    for m in range(1, months + 1):
        new = min(MAX_NEW_CUSTOMERS, d.new1 * (1 + d.growth_pct / 100) ** (m - 1))
        customers = customers * (1 - d.churn_pct / 100) + new
        revenue = customers * d.arpc
        var = revenue * d.var_pct / 100
        marketing = new * d.cac
        op = revenue - var - marketing - d.fixed
        tax = max(0.0, op) * d.tax_pct / 100
        net = op - tax
        cash += net
        rows.append(MonthRow(
            month=m, new_customers=round(new, 2), customers=round(customers, 2),
            revenue=round(revenue, 2), variable_costs=round(var, 2),
            marketing_spend=round(marketing, 2), fixed_costs=round(d.fixed, 2),
            operating_profit=round(op, 2), tax=round(tax, 2), net_profit=round(net, 2),
            cash_flow=round(net, 2), cash_balance=round(cash, 2)))

    contribution = d.arpc * (1 - d.var_pct / 100)
    churn = d.churn_pct / 100
    ltv = contribution / churn if churn > 0 else None
    min_row = min(rows, key=lambda r: r.cash_balance)
    shortfall = max(0.0, -min_row.cash_balance)
    raise_amt = round(shortfall * (1 + RAISE_BUFFER), 2)
    buffer_amt = round(raise_amt - round(shortfall, 2), 2)
    metrics = ScenarioMetrics(
        revenue_12m=round(sum(r.revenue for r in rows[:12]), 2),
        revenue_24m=round(sum(r.revenue for r in rows), 2),
        operating_profit_12m=round(sum(r.operating_profit for r in rows[:12]), 2),
        operating_profit_24m=round(sum(r.operating_profit for r in rows), 2),
        ending_cash_24m=rows[-1].cash_balance,
        min_cash=min_row.cash_balance, min_cash_month=min_row.month,
        cash_out_month=next((r.month for r in rows if r.cash_balance < 0), None),
        operating_break_even_month=next((r.month for r in rows if r.operating_profit >= 0), None),
        contribution_per_customer_monthly=round(contribution, 4),
        break_even_customers=round(d.fixed / contribution, 2) if contribution > 0 else None,
        ltv=round(ltv, 2) if ltv is not None else None,
        ltv_to_cac=round(ltv / d.cac, 2) if ltv is not None and d.cac > 0 else None,
        cac_payback_months=round(d.cac / contribution, 2) if contribution > 0 and d.cac > 0 else None,
        additional_capital_required=round(shortfall, 2),
        recommended_raise=raise_amt,
        customers_12m=rows[11].customers if len(rows) >= 12 else rows[-1].customers,
        customers_24m=rows[-1].customers,
        buffer_amount=buffer_amt,
        buffer_share_of_raise_pct=round(buffer_amt / raise_amt * 100, 2) if raise_amt > 0 else 0.0,
    )
    return rows, metrics


def plausibility_flags(d: Drivers) -> List[str]:
    """Rule-based sanity checks. Flags are passed to the reviewer prompt, never hidden."""
    flags = []
    if d.growth_pct > 20:
        flags.append(f"Monthly growth of new customers is {d.growth_pct:g}%, sustained for 24 months; "
                     "this compounds to an implausibly large acquisition rate for most startups.")
    if d.churn_pct == 0:
        flags.append("Churn is 0%: lifetime value is unbounded and retention is almost certainly overstated.")
    elif d.churn_pct < 1:
        flags.append(f"Monthly churn of {d.churn_pct:g}% is far below typical consumer or SMB benchmarks.")
    if d.var_pct < 5:
        flags.append(f"Variable cost of {d.var_pct:g}% of revenue is unusually low.")
    if d.cac == 0:
        flags.append("Customer acquisition cost is 0: every customer arrives for free.")
    if d.tax_pct > 60:
        flags.append(f"Tax rate of {d.tax_pct:g}% is unusually high.")
    if d.arpc > 0 and d.cac > 0:
        contribution = d.arpc * (1 - d.var_pct / 100)
        if contribution > 0 and d.cac / contribution > 36:
            flags.append("CAC takes more than 36 months of contribution to recover.")
    if d.funding < d.startup_costs_total:
        flags.append("Initial funding is lower than total startup costs: cash is negative from month 0.")
    return flags


def run_scenarios(a: FinancialAssumptions) -> FinancialReport:
    """Build the computed part of a FinancialReport. Never fabricates: if any required
    driver is UNKNOWN (null) it returns status='insufficient_inputs' with no scenarios."""
    base, missing = drivers_from_assumptions(a)
    startup_total = round(sum(c.amount for c in a.startup_costs), 2)
    if base is None:
        return FinancialReport(
            status="insufficient_inputs", currency=a.currency, assumptions=a, scenarios=[],
            startup_costs_total=startup_total, simplifications=SIMPLIFICATIONS, narrative=None,
            plausibility_flags=[f"Cannot compute: missing inputs {', '.join(missing)}."]
            + [f"Analyst also reported missing: {m}" for m in a.missing_inputs])
    errs = base.validate()
    if errs:
        raise ValueError("Invalid financial drivers: " + "; ".join(errs))
    scenarios = []
    for name, drv in (("optimistic", apply_adjustment(base, a.optimistic)), ("realistic", base),
                      ("pessimistic", apply_adjustment(base, a.pessimistic))):
        bad = drv.validate()
        if bad:
            raise ValueError(f"Invalid {name} scenario drivers: " + "; ".join(bad))
        rows, metrics = simulate(drv)
        scenarios.append(ScenarioResult(name=name, metrics=metrics, monthly=rows))
    return FinancialReport(
        status="computed", currency=a.currency, assumptions=a, scenarios=scenarios,
        startup_costs_total=startup_total, plausibility_flags=plausibility_flags(base),
        simplifications=SIMPLIFICATIONS, narrative=None)


def compact_results(report: FinancialReport) -> dict:
    """Token-efficient view for prompts: metrics for each scenario plus quarterly realistic rows."""
    out = {"status": report.status, "currency": report.currency,
           "startup_costs_total": report.startup_costs_total,
           "plausibility_flags": report.plausibility_flags,
           "simplifications": report.simplifications, "scenarios": {}}
    for s in report.scenarios:
        out["scenarios"][s.name] = s.metrics.model_dump(mode="json")
    real = next((s for s in report.scenarios if s.name == "realistic"), None)
    if real:
        out["realistic_quarterly_rows"] = [r.model_dump(mode="json") for r in real.monthly
                                           if r.month in (1, 3, 6, 9, 12, 15, 18, 21, 24)]
    return out


def allowed_numbers(report: FinancialReport) -> List[float]:
    """Every number an LLM may legitimately quote about the financials."""
    nums: List[float] = [report.startup_costs_total]
    a = report.assumptions
    for k in REQUIRED_DRIVERS:
        v = getattr(a, k).value
        if v is not None:
            nums.append(v)
    nums += [c.amount for c in a.startup_costs]
    for s in report.scenarios:
        nums += [v for v in s.metrics.model_dump().values() if isinstance(v, (int, float))]
        nums += [r.revenue for r in s.monthly] + [r.cash_balance for r in s.monthly]
    return nums
