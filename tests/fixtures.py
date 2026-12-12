"""Scripted fakes: a FakeLLM that returns valid agent outputs, and a FakeSearch."""
import re
from datetime import date
from typing import Callable, Dict, List

from startupiq.agents import Deps
from startupiq.finance_model import run_scenarios
from startupiq.schemas import *  # noqa

TODAY = date(2026, 12, 10)
IDEA = "A subscription app that connects local farmers with restaurants for daily fresh ingredient orders"
RAW = {"idea": IDEA, "name": "FarmLink", "industry": "Food supply", "target_customers": "Independent restaurants",
       "geography": "India", "budget": 20000, "currency": "USD", "team_size": 3}


def ev_ids(user: str) -> List[str]:
    return ["E1", "E2"] if '"id":"E1"' in user else []


def lab(ids):  # VERIFIED only when there is evidence
    return Label.VERIFIED if ids else Label.ASSUMPTION


def claim(text, ids, conf="medium"):
    return Claim(statement=text, label=lab(ids), evidence_ids=ids, methodology=None, confidence=conf)


# ---------------------------------------------------------------- idea gate
def idea_gate(idx, system, user):
    """A CLEAR verdict that restates the founder's own words, like a faithful model."""
    import json
    m = re.search(r'<founder_input>\s*(\{.*?\})\s*</founder_input>', user, re.S)
    data = json.loads(m.group(1)) if m else {}
    return IdeaGate(verdict="CLEAR", offering=data.get("idea"), customer=data.get("target_customers"),
                    problem=None if data.get("target_customers") else data.get("idea"),
                    revenue_logic=None, missing_elements=["revenue"],
                    clarifying_questions=[], reason="The text names an offering and a customer.")


# ---------------------------------------------------------------- research planner
def research_plan(*_):
    return ResearchPlan(queries=[
        ResearchQuery(purpose="competitors", query="farm to restaurant marketplace India competitors"),
        ResearchQuery(purpose="market_size", query="India restaurant fresh produce procurement market size 2026"),
        ResearchQuery(purpose="customer_pain_points", query="restaurant owners produce sourcing problems India"),
        ResearchQuery(purpose="pricing", query="B2B fresh produce delivery subscription pricing"),
        ResearchQuery(purpose="trends", query="B2B agritech marketplace trends 2026")])


# ---------------------------------------------------------------- market
def market(idx, system, user):
    ids = ev_ids(user)
    has = bool(ids)
    est = lambda v, lbl, m: SizeEstimate(value=v, currency="USD", unit_description="annual spend, India, 2025",
                                         label=lbl, methodology=m, assumptions=["share of urban restaurants"],
                                         evidence_ids=ids if lbl == Label.VERIFIED else [])
    unk = SizeEstimate(value=None, currency="USD", unit_description="not established", label=Label.UNKNOWN,
                       methodology=None, assumptions=["needs sourced restaurant count"], evidence_ids=[])
    size = MarketSize(
        tam=est(5e9, Label.VERIFIED, "Figure reported by cited source") if has else unk,
        sam=est(1e9, Label.ESTIMATED, "TAM x share of urban restaurants (20%)") if has else unk,
        som=est(5e7, Label.ESTIMATED, "SAM x 5% obtainable share in 3 years") if has else unk,
        scope_note="India, annual, USD")
    return MarketReport(
        summary="Demand exists but evidence is limited." if has else "No evidence was retrieved.",
        evidence_status="sufficient" if has else "insufficient",
        research_gaps=[] if has else ["No web evidence retrieved"],
        customer_segments=[CustomerSegment(name="Independent restaurants", description="1-3 outlets",
                                           estimated_size_note=None, key_pain_points=["inconsistent produce quality"],
                                           willingness_to_pay_note=None, label=lab(ids), evidence_ids=ids)],
        customer_pain_points=[claim("Restaurants struggle with inconsistent produce quality", ids)],
        competitors=[Competitor(name="Example Marketplace" if has else "Manual sourcing from wholesalers",
                                competitor_type="direct" if has else "indirect", description="Sells produce to restaurants",
                                strengths=["scale"], weaknesses=["quality variance"], pricing_note=None,
                                label=lab(ids), evidence_ids=ids)],
        market_trends=[claim("B2B food marketplaces are growing", ids)],
        market_size=size,
        swot=SWOT(strengths=[claim("Direct farmer relationships", [])], weaknesses=[claim("Small team", [])],
                  opportunities=[claim("Digitisation of procurement", ids)], threats=[claim("Incumbent price cuts", ids)]),
        entry_barriers=[claim("Cold-chain logistics cost", ids)],
        competitive_positioning="Differentiate on freshness guarantees; unproven.",
        conflicting_findings=[], human_verification_needed=["Verify restaurant willingness to pay"])


# ---------------------------------------------------------------- finance
def A(value, unit, ids=(), label=None, why="Conservative assumption"):
    return Assumption(value=value, unit=unit, label=label or (Label.UNKNOWN if value is None else Label.ASSUMPTION),
                      rationale=why, evidence_ids=list(ids))


def assumptions_obj(**over):
    d = dict(
        currency="USD", revenue_model_summary="Monthly subscription per restaurant",
        avg_revenue_per_customer_monthly=A(220, "USD/month"), new_customers_month1=A(6, "customers"),
        monthly_growth_of_new_customers_pct=A(4, "%"), monthly_churn_pct=A(6, "%"),
        variable_cost_pct_of_revenue=A(25, "%"), cac_per_new_customer=A(120, "USD"),
        fixed_costs_monthly=A(9000, "USD/month"), initial_funding=A(20000, "USD"), tax_rate_pct=A(20, "%"),
        startup_costs=[CostItem(name="MVP build", amount=6000, label=Label.ASSUMPTION, rationale="Contract developer"),
                       CostItem(name="Legal and setup", amount=2000, label=Label.ASSUMPTION, rationale="Estimate")],
        optimistic=ScenarioAdjustment(new_customers_mult=1.3, churn_mult=0.8, price_mult=1.1, cac_mult=0.85,
                                      fixed_costs_mult=0.95, rationale="Strong referrals"),
        pessimistic=ScenarioAdjustment(new_customers_mult=0.6, churn_mult=1.4, price_mult=0.9, cac_mult=1.3,
                                       fixed_costs_mult=1.1, rationale="Slow adoption"),
        missing_inputs=[])
    d.update(over)
    return FinancialAssumptions(**d)


def assumptions(idx, system, user):
    m = re.search(r'"budget":([0-9.]+)', user)
    return assumptions_obj(initial_funding=A(float(m.group(1)) if m else 0.0, "USD"))


def fin_report():
    return run_scenarios(assumptions_obj())


def narrative(idx, system, user):
    import json
    m = re.search(r"respond to each, in order\):\n(\[.*\])", user)
    flags = json.loads(m.group(1)) if m else []
    return FinancialNarrative(
        overall_assessment="Viable only with additional capital under the realistic scenario.",
        unit_economics_assessment="Contribution per customer covers CAC within a year.",
        key_sensitivities=[Sensitivity(driver="churn", effect="Higher churn lowers lifetime value")],
        financial_risks=[Risk(category="cash", description="Runway ends before break-even", likelihood="medium",
                              impact="high", mitigation="Raise the recommended amount")],
        recommendations=["Validate price with 10 restaurants"], funding_guidance="Raise the recommended raise.",
        plausibility_responses=["Acknowledged."] * len(flags), human_verification_needed=["Validate CAC"])


# ---------------------------------------------------------------- product
def product(idx, system, user):
    ids = ev_ids(user)
    revision = "REVISION REQUEST" in user
    feats = [Feature(name="Order placement", description="Restaurants order daily", moscow="MUST", in_mvp=True, effort="M",
                     addresses_pain_point="inconsistent produce quality", rationale="Core flow"),
             Feature(name="Farmer catalogue", description="List produce", moscow="MUST", in_mvp=True, effort="S",
                     addresses_pain_point="inconsistent produce quality", rationale="Supply side"),
             Feature(name="Delivery tracking", description="Track drivers", moscow="SHOULD", in_mvp=False, effort="L",
                     addresses_pain_point="late deliveries", rationale="Later"),
             Feature(name="Loyalty rewards", description="Points", moscow="WONT", in_mvp=False, effort="M",
                     addresses_pain_point="retention", rationale="Not now")]
    return ProductStrategy(
        vision="Fresh produce, direct from farms, every morning.",
        core_problems=[claim("Inconsistent produce quality for restaurants", ids)],
        solution_summary="A simple ordering app for restaurants.", unique_value_proposition="Daily freshness commitment.",
        mvp_goal="Test whether 10 restaurants reorder weekly.", features=feats if not revision else feats[:3],
        mvp_success_metrics=["10 restaurants reorder weekly (assumed target)"], out_of_scope_for_mvp=["Loyalty program"],
        tech_stack=[TechChoice(layer="Backend", choice="Python + SQLite", rationale="Cheap and simple",
                               alternatives_considered=["Node"], cost_note=None)],
        roadmap=[RoadmapPhase(name="Build", timeframe="Months 0-3", goals=["MVP"], deliverables=["App"],
                              exit_criteria=["10 pilot users"], budget_note=None),
                 RoadmapPhase(name="Pilot", timeframe="Months 4-6", goals=["Retention"], deliverables=["Reports"],
                              exit_criteria=["Weekly reorders"], budget_note=None)],
        monetization=[MonetizationOption(model="Monthly subscription", description="Per restaurant",
                                         fit_with_financial_assumptions="Matches the subscription assumption", recommended=True)],
        risks=[Risk(category="operational", description="Cold-chain failures", likelihood="medium", impact="high",
                    mitigation="Start with a small radius")],
        improvements_from_findings=[Improvement(source="market", finding="Quality is the top pain", product_change="Freshness focus"),
                                    Improvement(source="financial", finding="Runway is short", product_change="Lean MVP")]
        + ([Improvement(source="feedback", finding="I1", product_change="Smaller MVP")] if revision else []),
        consistency_notes=[], revision_response="I1: shrank the MVP to three features" if revision else None,
        human_verification_needed=["Interview restaurants"])


# ---------------------------------------------------------------- evaluator
class FakeEvaluator:
    def __init__(self, verdicts):
        self.verdicts, self.had_i1 = verdicts, False

    def __call__(self, idx, system, user):
        v = self.verdicts[min(idx, len(self.verdicts) - 1)]
        issues = []
        if v == "NEEDS_REVISION":
            self.had_i1 = True
            issues.append(Issue(id="I1", severity="major", area="product", description="MVP too large for budget",
                                evidence="features list", required_action="Cut the MVP to 3 features",
                                owner="product_strategist", status="open"))
        elif self.had_i1:
            issues.append(Issue(id="I1", severity="major", area="product", description="MVP too large for budget",
                                evidence="features list", required_action="Cut the MVP", owner="product_strategist",
                                status="resolved" if v == "APPROVED" else "open"))
        if v == "NOT_VIABLE_AS_STATED":
            issues.append(Issue(id="I2", severity="critical", area="financial", description="Cash runs out in month 4",
                                evidence="realistic cash_out_month", required_action="Raise more capital",
                                owner="human", status="open"))
        return FeasibilityEvaluation(
            verdict=v, market_evidence_score=4, financial_viability_score=3, product_feasibility_score=4,
            internal_consistency_score=4, issues=issues, strengths=["Clear pain point"], rationale="Reasoned verdict.",
            human_decisions_required=["Decide on raising capital"])


# ---------------------------------------------------------------- pitch
def raise_from_prompt(user):
    """Read the realistic recommended_raise (or 'not computed') out of the rendered prompt, like a real model."""
    if '"status":"insufficient_inputs"' in user:
        return None
    m = re.search(r'"realistic":\{[^}]*?"recommended_raise":([0-9.]+)', user)
    return float(m.group(1)) if m else None


def pitch(idx, system, user, fin=None, null_ask=False):
    conditional = "pitch_mode to use: conditional" in user
    if fin is None and '"recommended_raise"' in user:
        raise_ = None if null_ask else raise_from_prompt(user)
    else:
        fin = fin or fin_report()
        raise_ = None if null_ask or fin.status != "computed" else next(
            s for s in fin.scenarios if s.name == "realistic").metrics.recommended_raise
    titles = ["Executive Summary", "Problem", "Solution", "Market Analysis", "Competitive Landscape", "Business Model",
              "Product and Roadmap", "Financial Plan", "Funding Requirements and Use of Funds",
              "Risks and Mitigation", "Assumptions and Limitations"]
    slides = [Slide(number=i + 1, title=f"Slide {i + 1}", bullets=["Point one", f"Raise {raise_:,.0f} USD" if raise_ and i == 9 else "Point two"],
                    speaker_notes="Notes " * 10, visual_suggestion=None, source_agents=["product"]) for i in range(11)]
    return PitchOutput(
        pitch_mode="conditional" if conditional else "investor_ready", executive_summary="Summary of the plan.",
        one_line_pitch="Fresh farm produce for restaurants.",
        plan_sections=[PlanSection(title=t, content="Content based on upstream data.", source_agents=["market"]) for t in titles],
        funding_ask=FundingAsk(amount=raise_, currency="USD", basis="Realistic scenario recommended raise.",
                               use_of_funds=[UseOfFunds(category="Product", percent=50, rationale="MVP"),
                                             UseOfFunds(category="Marketing", percent=30, rationale="CAC"),
                                             UseOfFunds(category="Operations", percent=20, rationale="Logistics")],
                               label=Label.ESTIMATED if raise_ is not None else Label.UNKNOWN),
        deck=slides, assumptions_and_limitations=["Pricing is an assumption"],
        open_issues=["MVP scope may be too large"] if conditional else [],
        disclaimers=["Projections are estimates, not guarantees.", "AI-generated; verify with professionals."])


# ---------------------------------------------------------------- fakes
class FakeLLM:
    def __init__(self, evaluator_verdicts=("APPROVED",), **overrides):
        self.handlers: Dict[type, Callable] = {
            IdeaGate: idea_gate, ResearchPlan: research_plan, MarketReport: market, FinancialAssumptions: assumptions,
            FinancialNarrative: narrative, ProductStrategy: product,
            FeasibilityEvaluation: FakeEvaluator(list(evaluator_verdicts)), PitchOutput: pitch}
        self.handlers.update(overrides)
        self.calls: List[dict] = []
        self.counts: Dict[type, int] = {}

    def generate_structured(self, system, user, schema, temperature=0.2, max_output_tokens=8192):
        idx = self.counts.get(schema, 0)
        self.counts[schema] = idx + 1
        self.calls.append({"schema": schema, "system": system, "user": user})
        out = self.handlers[schema](idx, system, user)
        if isinstance(out, Exception):
            raise out
        return out

    def n(self, schema) -> int:
        return self.counts.get(schema, 0)


class FakeSearch:
    def __init__(self, results_per_query=2, fail=False, empty=False):
        self.k, self.fail, self.empty, self.queries = results_per_query, fail, empty, []

    def search(self, query, max_results):
        self.queries.append(query)
        if self.fail:
            raise RuntimeError("network down")
        if self.empty:
            return []
        slug = re.sub(r"[^a-z0-9]+", "-", query.lower()).strip("-")
        return [{"url": f"https://example.org/{slug}/{i}?utm_source=x", "title": f"Result {i} for {query}",
                 "content": "Market size USD 5 billion. " + f"Content about {query}. " * 5, "score": 1.0 - i / 10,
                 "published_date": "2025-06-01" if i == 0 else None} for i in range(self.k)]


def deps(llm=None, search=None, **kw):
    return Deps(llm=llm or FakeLLM(), search=search or FakeSearch(), today=TODAY, **kw)
