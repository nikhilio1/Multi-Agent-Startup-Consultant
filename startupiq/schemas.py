"""Pydantic schemas for every StartupIQ agent output.

Design rules (see prompts/system/output_standards.txt):
* LLM-facing models have NO field defaults. Every field is required, and "unknown"
  is expressed with an explicit null (Optional[...]) or the UNKNOWN label. This stops
  Gemini from silently skipping fields, and keeps the JSON schema simple.
* LLM-facing models avoid dict[str, X] (poorly supported by structured output).
* Business rules that a JSON schema cannot express live in validators.py, not here.
* Internal models (StartupInput, EvidenceItem, FinancialReport, ...) may use defaults.
"""
import re
from enum import Enum
from typing import List, Literal, Optional

from pydantic import BaseModel, field_validator, model_validator

MIN_IDEA_WORDS = 8
MAX_IDEA_CHARS = 3000


# ----------------------------------------------------------------------------
# Shared building blocks
# ----------------------------------------------------------------------------
class Label(str, Enum):
    VERIFIED = "VERIFIED"      # supported by retrieved evidence
    ESTIMATED = "ESTIMATED"    # calculated with a stated methodology
    ASSUMPTION = "ASSUMPTION"  # supplied or assumed; needs validation
    UNKNOWN = "UNKNOWN"        # cannot currently be established


Confidence = Literal["high", "medium", "low"]


class Claim(BaseModel):
    statement: str
    label: Label
    evidence_ids: List[str]
    methodology: Optional[str]
    confidence: Confidence


class Risk(BaseModel):
    category: str
    description: str
    likelihood: Literal["low", "medium", "high"]
    impact: Literal["low", "medium", "high"]
    mitigation: str


# ----------------------------------------------------------------------------
# Input and evidence (internal)
# ----------------------------------------------------------------------------
def _clean(text: Optional[str], limit: int) -> Optional[str]:
    if text is None:
        return None
    text = text.replace("\x00", "")
    text = re.sub(r"[^\S\n]+", " ", text).strip()
    return text[:limit] or None


class StartupInput(BaseModel):
    idea: str
    name: Optional[str] = None
    industry: Optional[str] = None
    target_customers: Optional[str] = None
    geography: Optional[str] = None
    stage: Literal["idea", "prototype", "launched"] = "idea"
    budget: Optional[float] = None          # capital the founder can put in
    currency: str = "USD"
    team_size: Optional[int] = None
    business_model_hint: Optional[str] = None
    additional_context: Optional[str] = None

    @field_validator("idea", mode="before")
    @classmethod
    def _idea(cls, v):
        v = _clean(v if isinstance(v, str) else "", MAX_IDEA_CHARS) or ""
        if len(v.split()) < MIN_IDEA_WORDS:
            raise ValueError(f"Describe the startup idea in at least {MIN_IDEA_WORDS} words.")
        if not re.search(r"[^\W\d_]", v):
            raise ValueError("The idea must contain real words.")
        return v

    @field_validator("name", "industry", "target_customers", "geography",
                     "business_model_hint", mode="before")
    @classmethod
    def _short(cls, v):
        return _clean(v, 200) if isinstance(v, str) else v

    @field_validator("additional_context", mode="before")
    @classmethod
    def _ctx(cls, v):
        return _clean(v, 1500) if isinstance(v, str) else v

    @field_validator("budget")
    @classmethod
    def _budget(cls, v):
        if v is not None and (v != v or v < 0 or v > 1e12):
            raise ValueError("Budget must be a number between 0 and 1e12.")
        return v

    @field_validator("team_size")
    @classmethod
    def _team(cls, v):
        if v is not None and not 1 <= v <= 10000:
            raise ValueError("Team size must be between 1 and 10000.")
        return v

    @field_validator("currency")
    @classmethod
    def _cur(cls, v):
        v = (v or "").strip().upper()
        if not re.fullmatch(r"[A-Z]{3}", v):
            raise ValueError("Currency must be a 3-letter ISO code such as USD or INR.")
        return v

    def missing_fields(self) -> List[str]:
        """Optional fields the founder left blank. Agents must treat these as UNKNOWN."""
        checks = {
            "industry": self.industry, "target_customers": self.target_customers,
            "geography": self.geography, "budget": self.budget,
            "team_size": self.team_size, "business_model_hint": self.business_model_hint,
        }
        return [k for k, v in checks.items() if v is None]


class EvidenceItem(BaseModel):
    """One retrieved web result. Agents may cite it ONLY by id; code resolves the URL."""
    id: str
    url: str
    title: str
    published_date: Optional[str] = None
    snippet: str
    query_purpose: str = "other"
    retrieved_at: str = ""
    relevance: Optional[float] = None       # share of the idea's keywords found in this source (0-1)


# ----------------------------------------------------------------------------
# Idea gatekeeper (runs before any research)
# ----------------------------------------------------------------------------
class IdeaGate(BaseModel):
    verdict: Literal["CLEAR", "VAGUE", "NOT_A_BUSINESS"]
    offering: Optional[str]                  # what is sold or provided, in the founder's words
    customer: Optional[str]                  # who pays or uses it, in the founder's words
    problem: Optional[str]                   # the need it addresses, in the founder's words
    revenue_logic: Optional[str]             # how it earns money, only if the founder said so
    missing_elements: List[str]
    clarifying_questions: List[str]
    reason: str


# ----------------------------------------------------------------------------
# Research planner
# ----------------------------------------------------------------------------
class ResearchQuery(BaseModel):
    purpose: Literal["market_size", "competitors", "customer_pain_points", "trends",
                     "pricing", "regulation", "entry_barriers", "other"]
    query: str


class ResearchPlan(BaseModel):
    queries: List[ResearchQuery]


# ----------------------------------------------------------------------------
# Agent 1: Market Researcher
# ----------------------------------------------------------------------------
class SizeEstimate(BaseModel):
    value: Optional[float]            # null when it cannot be established
    currency: str
    unit_description: str             # e.g. "annual revenue, India, 2025"
    label: Label
    methodology: Optional[str]
    assumptions: List[str]
    evidence_ids: List[str]


class MarketSize(BaseModel):
    tam: SizeEstimate
    sam: SizeEstimate
    som: SizeEstimate
    scope_note: str


class CustomerSegment(BaseModel):
    name: str
    description: str
    estimated_size_note: Optional[str]
    key_pain_points: List[str]
    willingness_to_pay_note: Optional[str]
    label: Label
    evidence_ids: List[str]


class Competitor(BaseModel):
    name: str
    competitor_type: Literal["direct", "indirect"]
    description: str
    strengths: List[str]
    weaknesses: List[str]
    pricing_note: Optional[str]
    label: Label
    evidence_ids: List[str]


class SWOT(BaseModel):
    strengths: List[Claim]
    weaknesses: List[Claim]
    opportunities: List[Claim]
    threats: List[Claim]


class MarketReport(BaseModel):
    summary: str
    evidence_status: Literal["sufficient", "partial", "insufficient"]
    research_gaps: List[str]
    customer_segments: List[CustomerSegment]
    customer_pain_points: List[Claim]
    competitors: List[Competitor]
    market_trends: List[Claim]
    market_size: MarketSize
    swot: SWOT
    entry_barriers: List[Claim]
    competitive_positioning: str
    conflicting_findings: List[str]
    human_verification_needed: List[str]


# ----------------------------------------------------------------------------
# Agent 2: Financial Analyst (two LLM passes around a deterministic model)
# ----------------------------------------------------------------------------
class Assumption(BaseModel):
    value: Optional[float]
    unit: str
    label: Label
    rationale: str
    evidence_ids: List[str]


class CostItem(BaseModel):
    name: str
    amount: float
    label: Label
    rationale: str


class ScenarioAdjustment(BaseModel):
    """Multipliers applied to the realistic drivers. 1.0 = unchanged."""
    new_customers_mult: float
    churn_mult: float
    price_mult: float
    cac_mult: float
    fixed_costs_mult: float
    rationale: str


class FinancialAssumptions(BaseModel):
    currency: str
    revenue_model_summary: str
    avg_revenue_per_customer_monthly: Assumption
    new_customers_month1: Assumption
    monthly_growth_of_new_customers_pct: Assumption
    monthly_churn_pct: Assumption
    variable_cost_pct_of_revenue: Assumption
    cac_per_new_customer: Assumption
    fixed_costs_monthly: Assumption
    initial_funding: Assumption
    tax_rate_pct: Assumption
    startup_costs: List[CostItem]
    optimistic: ScenarioAdjustment
    pessimistic: ScenarioAdjustment
    missing_inputs: List[str]


class Sensitivity(BaseModel):
    driver: str
    effect: str


class FinancialNarrative(BaseModel):
    overall_assessment: str
    unit_economics_assessment: str
    key_sensitivities: List[Sensitivity]
    financial_risks: List[Risk]
    recommendations: List[str]
    funding_guidance: str
    plausibility_responses: List[str]
    human_verification_needed: List[str]


class MonthRow(BaseModel):
    month: int
    new_customers: float
    customers: float
    revenue: float
    variable_costs: float
    marketing_spend: float
    fixed_costs: float
    operating_profit: float
    tax: float
    net_profit: float
    cash_flow: float
    cash_balance: float


class ScenarioMetrics(BaseModel):
    revenue_12m: float
    revenue_24m: float
    operating_profit_12m: float
    operating_profit_24m: float
    ending_cash_24m: float
    min_cash: float
    min_cash_month: int
    cash_out_month: Optional[int]            # first month cash < 0 (None = never in horizon)
    operating_break_even_month: Optional[int]
    contribution_per_customer_monthly: float
    break_even_customers: Optional[float]    # fixed costs / contribution per customer
    ltv: Optional[float]                     # None when churn is 0
    ltv_to_cac: Optional[float]
    cac_payback_months: Optional[float]
    additional_capital_required: float       # shortfall beyond initial funding
    recommended_raise: float                 # shortfall + 20% buffer
    customers_12m: float = 0.0
    customers_24m: float
    buffer_amount: float = 0.0               # recommended_raise - shortfall
    buffer_share_of_raise_pct: float = 0.0   # buffer as % of the raise (16.67 for a 20% buffer)


class ScenarioResult(BaseModel):
    name: Literal["optimistic", "realistic", "pessimistic"]
    metrics: ScenarioMetrics
    monthly: List[MonthRow]


class FinancialReport(BaseModel):
    """Assembled by code: LLM assumptions + deterministic results + LLM narrative."""
    status: Literal["computed", "insufficient_inputs"]
    currency: str
    assumptions: FinancialAssumptions
    scenarios: List[ScenarioResult]
    startup_costs_total: float
    plausibility_flags: List[str]
    simplifications: List[str]
    narrative: Optional[FinancialNarrative]


# ----------------------------------------------------------------------------
# Agent 3: Product Strategist
# ----------------------------------------------------------------------------
class Feature(BaseModel):
    name: str
    description: str
    moscow: Literal["MUST", "SHOULD", "COULD", "WONT"]
    in_mvp: bool
    effort: Literal["S", "M", "L"]
    addresses_pain_point: str
    rationale: str


class TechChoice(BaseModel):
    layer: str
    choice: str
    rationale: str
    alternatives_considered: List[str]
    cost_note: Optional[str]


class RoadmapPhase(BaseModel):
    name: str
    timeframe: str
    goals: List[str]
    deliverables: List[str]
    exit_criteria: List[str]
    budget_note: Optional[str]


class MonetizationOption(BaseModel):
    model: str
    description: str
    fit_with_financial_assumptions: str
    recommended: bool


class Improvement(BaseModel):
    source: Literal["market", "financial", "feedback"]
    finding: str
    product_change: str


class ProductStrategy(BaseModel):
    vision: str
    core_problems: List[Claim]
    solution_summary: str
    unique_value_proposition: str
    mvp_goal: str
    features: List[Feature]
    mvp_success_metrics: List[str]
    out_of_scope_for_mvp: List[str]
    tech_stack: List[TechChoice]
    roadmap: List[RoadmapPhase]
    monetization: List[MonetizationOption]
    risks: List[Risk]
    improvements_from_findings: List[Improvement]
    consistency_notes: List[str]
    revision_response: Optional[str]      # null on first draft; what changed on a revision
    human_verification_needed: List[str]


# ----------------------------------------------------------------------------
# Orchestrator: Feasibility Evaluator
# ----------------------------------------------------------------------------
class Issue(BaseModel):
    id: str                                # I1, I2, ... stable across revisions
    severity: Literal["critical", "major", "minor"]
    area: Literal["market", "financial", "product", "consistency"]
    description: str
    evidence: str                          # where in the inputs the problem is visible
    required_action: str
    owner: Literal["product_strategist", "human"]
    status: Literal["open", "resolved"]


class FeasibilityEvaluation(BaseModel):
    verdict: Literal["APPROVED", "NEEDS_REVISION", "NOT_VIABLE_AS_STATED"]
    market_evidence_score: int             # 1-5
    financial_viability_score: int         # 1-5
    product_feasibility_score: int         # 1-5
    internal_consistency_score: int        # 1-5
    issues: List[Issue]
    strengths: List[str]
    rationale: str
    human_decisions_required: List[str]


# ----------------------------------------------------------------------------
# Agent 4: Pitch Generator
# ----------------------------------------------------------------------------
class UseOfFunds(BaseModel):
    category: str
    percent: float
    rationale: str


class FundingAsk(BaseModel):
    amount: Optional[float]                # null if the model could not compute a need
    currency: str
    basis: str                             # must reference the computed recommended_raise
    use_of_funds: List[UseOfFunds]
    label: Label


class PlanSection(BaseModel):
    title: str
    content: str
    source_agents: List[Literal["market", "financial", "product", "evaluation", "input"]]


class Slide(BaseModel):
    number: int
    title: str
    bullets: List[str]
    speaker_notes: str
    visual_suggestion: Optional[str]
    source_agents: List[Literal["market", "financial", "product", "evaluation", "input"]]


class PitchOutput(BaseModel):
    pitch_mode: Literal["investor_ready", "conditional"]
    executive_summary: str
    one_line_pitch: str
    plan_sections: List[PlanSection]
    funding_ask: FundingAsk
    deck: List[Slide]
    assumptions_and_limitations: List[str]
    open_issues: List[str]
    disclaimers: List[str]


# ----------------------------------------------------------------------------
# Final result returned by the orchestrator
# ----------------------------------------------------------------------------
class FinalResult(BaseModel):
    status: Literal["completed", "completed_with_warnings", "failed", "stopped"]
    startup: Optional[StartupInput]
    evidence: List[EvidenceItem]
    market: Optional[MarketReport]
    financial: Optional[FinancialReport]
    product: Optional[ProductStrategy]
    evaluation: Optional[FeasibilityEvaluation]
    pitch: Optional[PitchOutput]
    revision_count: int
    warnings: List[str]
    human_verification_needed: List[str]
    failure: Optional[str]
    # Set when the run stopped early because the idea is not ready for analysis.
    stop_reason: Optional[str] = None
    clarifying_questions: List[str] = []
    stopped_at: Optional[str] = None
    idea_gate: Optional[IdeaGate] = None

    @model_validator(mode="after")
    def _failed_has_reason(self):
        if self.status == "failed" and not self.failure:
            raise ValueError("A failed result must carry a failure reason.")
        if self.status == "stopped" and not self.stop_reason:
            raise ValueError("A stopped result must carry a stop reason.")
        return self
