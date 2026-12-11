"""Agent steps: render prompt -> call Gemini -> validate -> one repair attempt -> result.

Every step either returns a validated output or raises AgentFailure. Nothing is ever
replaced by invented content.
"""
from dataclasses import dataclass
from datetime import date
from typing import Callable, List, Optional, Sequence, Tuple, Type, TypeVar

from pydantic import BaseModel

from . import validators as V
from .finance_model import (allowed_numbers, compact_results, drivers_from_assumptions,
                            run_scenarios)
from .llm import LLM, LLMError, OutputParseError
from .prompt_loader import PromptError, data_block, load, render, untrusted
from .research import Search, fallback_plan, gather_evidence
from .schemas import (EvidenceItem, FeasibilityEvaluation, FinancialAssumptions,
                      FinancialNarrative, FinancialReport, MarketReport, PitchOutput,
                      ProductStrategy, ResearchPlan, StartupInput)

T = TypeVar("T", bound=BaseModel)
MAX_REVISIONS = 2


class AgentFailure(Exception):
    def __init__(self, agent: str, reason: str):
        super().__init__(f"{agent}: {reason}")
        self.agent, self.reason = agent, reason


class InputError(Exception):
    def __init__(self, messages: List[str]):
        super().__init__("; ".join(messages))
        self.messages = messages


@dataclass
class Deps:
    llm: LLM
    search: Search
    today: date
    max_revisions: int = MAX_REVISIONS


# ----------------------------------------------------------------------------
# Core runner
# ----------------------------------------------------------------------------
def run_structured(llm: LLM, agent: str, template: str, variables: dict, schema: Type[T],
                   check: Callable[[T], List[V.Finding]], temperature: float = 0.2,
                   max_output_tokens: int = 8192, max_attempts: int = 2) -> Tuple[T, List[str]]:
    """Returns (output, warnings). Raises AgentFailure if a blocking problem survives repair."""
    try:
        rendered = render(template, **variables)
    except PromptError as e:
        raise AgentFailure(agent, f"prompt could not be built ({e})") from None
    user = rendered.user
    best: Optional[T] = None          # last output with no blocking errors
    best_warnings: List[str] = []
    obj: Optional[T] = None
    findings: List[V.Finding] = []

    for attempt in range(1, max_attempts + 1):
        previous_text = ""
        try:
            obj = llm.generate_structured(rendered.system, user, schema, temperature, max_output_tokens)
            findings = check(obj)
            previous_text = obj.model_dump_json()
        except OutputParseError as e:
            obj = None
            findings = [V.E(f"The JSON did not match the schema: {e.details}")]
            previous_text = e.raw[:20000]
        except LLMError as e:
            if best is not None:   # repair call failed but we already hold a usable output
                return best, best_warnings
            raise AgentFailure(agent, str(e)) from None

        if obj is not None and not V.errors(findings):
            best, best_warnings = obj, [f.message for f in findings]
        if not findings:
            return obj, []
        if attempt < max_attempts:
            repair = render("orchestrator/validation_prompt", include_globals=False,
                            findings_json=data_block([{"severity": f.severity, "message": f.message}
                                                      for f in findings]),
                            previous_output_json=untrusted(previous_text))
            user = rendered.user + "\n\n" + repair.user

    if V.errors(findings):
        raise AgentFailure(agent, "output failed validation after a repair attempt: "
                           + " | ".join(f.message for f in V.errors(findings))[:900])
    return obj, [f.message for f in findings]


# ----------------------------------------------------------------------------
# Helpers
# ----------------------------------------------------------------------------
def evidence_view(evidence: Sequence[EvidenceItem]) -> list:
    return [{"id": e.id, "url": e.url, "title": e.title, "published_date": e.published_date,
             "snippet": e.snippet, "query_purpose": e.query_purpose} for e in evidence]


def finance_view(fin: FinancialReport) -> dict:
    """Compact financial view for downstream prompts (no 72 monthly rows)."""
    return {"status": fin.status, "currency": fin.currency,
            "assumptions": fin.assumptions.model_dump(mode="json"),
            "computed_results": compact_results(fin),
            "narrative": fin.narrative.model_dump(mode="json") if fin.narrative else None}


def cited_ids(*models) -> List[str]:
    ids = set()

    def rec(o):
        if isinstance(o, dict):
            for k, v in o.items():
                if k == "evidence_ids":
                    ids.update(v)
                else:
                    rec(v)
        elif isinstance(o, list):
            for v in o:
                rec(v)
    for m in models:
        if m is not None:
            rec(m.model_dump(mode="json"))
    return sorted(ids, key=lambda s: int(s[1:]) if s[1:].isdigit() else 0)


def context_numbers(startup: StartupInput, *models) -> List[float]:
    """Numbers legitimately quotable from the founder input and upstream text."""
    nums: List[float] = [startup.budget] if startup.budget else []
    for m in models:
        if m is not None:
            nums += V.all_numbers(m)
    return nums


def _fvars(startup: StartupInput, today: date) -> dict:
    return {"today": today.isoformat(), "founder_input_json": data_block(startup),
            "missing_fields_json": data_block(startup.missing_fields())}


# ----------------------------------------------------------------------------
# Steps
# ----------------------------------------------------------------------------
def step_validate_input(raw: dict) -> Tuple[StartupInput, List[str]]:
    from pydantic import ValidationError
    try:
        s = StartupInput(**raw)
    except ValidationError as e:
        raise InputError([err["msg"].removeprefix("Value error, ") for err in e.errors()]) from None
    except TypeError:
        raise InputError(["The input form is malformed."]) from None
    return s, V.injection_warnings(s)


def step_research(deps: Deps, startup: StartupInput) -> Tuple[List[EvidenceItem], List[str]]:
    warnings: List[str] = []
    try:
        plan, w = run_structured(deps.llm, "Research Planner", "agents/research_planner", _fvars(startup, deps.today),
                                 ResearchPlan, V.validate_research_plan, temperature=0.3, max_output_tokens=2048)
        warnings += w
    except AgentFailure as e:
        plan = fallback_plan(startup, deps.today)
        warnings.append(f"The research planner failed ({e.reason[:120]}); generic search queries were used instead.")
    evidence, w = gather_evidence(deps.search, plan, deps.today)
    return evidence, warnings + w


def step_market(deps: Deps, startup: StartupInput, evidence: List[EvidenceItem]) -> Tuple[MarketReport, List[str]]:
    vars_ = {**_fvars(startup, deps.today), "evidence_json": data_block(evidence_view(evidence)),
             "evidence_count": str(len(evidence))}
    return run_structured(deps.llm, "Market Researcher", "agents/market_researcher", vars_, MarketReport,
                          lambda r: V.validate_market(r, evidence, deps.today), temperature=0.2,
                          max_output_tokens=12000)


def _assumption_findings(a: FinancialAssumptions) -> List[V.Finding]:
    base, _ = drivers_from_assumptions(a)
    return [V.E(f"Driver out of range: {m}.") for m in (base.validate() if base else [])]


def step_financial(deps: Deps, startup: StartupInput, market: MarketReport,
                   evidence: List[EvidenceItem]) -> Tuple[FinancialReport, List[str]]:
    ev = data_block(evidence_view(evidence))
    a, w1 = run_structured(
        deps.llm, "Financial Analyst", "agents/financial_analyst",
        {**_fvars(startup, deps.today), "market_report_json": data_block(market), "evidence_json": ev},
        FinancialAssumptions,
        lambda x: V.validate_assumptions(x, startup, evidence) + _assumption_findings(x),
        temperature=0.2, max_output_tokens=8000)
    report = run_scenarios(a)                      # deterministic; never an LLM calculation
    extra = context_numbers(startup, market)
    n, w2 = run_structured(
        deps.llm, "Financial Analyst (review)", "agents/financial_reviewer",
        {"today": deps.today.isoformat(), "founder_input_json": data_block(startup),
         "assumptions_json": data_block(a), "computed_results_json": data_block(compact_results(report)),
         "plausibility_flags_json": data_block(report.plausibility_flags),
         "market_summary": untrusted(market.summary)},
        FinancialNarrative, lambda x: V.validate_narrative(x, report, extra),
        temperature=0.2, max_output_tokens=6000)
    return report.model_copy(update={"narrative": n}), w1 + w2


def step_product(deps: Deps, startup: StartupInput, market: MarketReport, fin: FinancialReport,
                 evidence: List[EvidenceItem], revision: Optional[Tuple[int, FeasibilityEvaluation, ProductStrategy]] = None
                 ) -> Tuple[ProductStrategy, List[str]]:
    block = ""
    if revision:
        n, evaluation, previous = revision
        todo = [i for i in evaluation.issues if i.status == "open" and i.owner == "product_strategist"]
        block = render("orchestrator/revision_prompt", include_globals=False, revision_number=str(n),
                       max_revisions=str(deps.max_revisions), issues_json=data_block(todo),
                       previous_strategy_json=data_block(previous)).user
    extra = context_numbers(startup, market)
    vars_ = {**_fvars(startup, deps.today), "market_report_json": data_block(market),
             "financial_report_json": data_block(finance_view(fin)),
             "evidence_json": data_block(evidence_view(evidence)), "revision_block": block}
    return run_structured(deps.llm, "Product Strategist", "agents/product_strategist", vars_, ProductStrategy,
                          lambda p: V.validate_product(p, evidence, revision is not None, fin, extra),
                          temperature=0.3, max_output_tokens=12000)


def step_evaluate(deps: Deps, startup: StartupInput, market: MarketReport, fin: FinancialReport,
                  product: ProductStrategy, revision_count: int,
                  previous: Optional[FeasibilityEvaluation]) -> Tuple[FeasibilityEvaluation, List[str]]:
    vars_ = {"today": deps.today.isoformat(), "revision_count": str(revision_count),
             "max_revisions": str(deps.max_revisions),
             "orchestration_rules": load("orchestrator/orchestration_rules").system,
             "founder_input_json": data_block(startup), "market_report_json": data_block(market),
             "financial_report_json": data_block(finance_view(fin)),
             "product_strategy_json": data_block(product),
             "previous_evaluation_json": data_block(previous) if previous else "null"}
    return run_structured(deps.llm, "Feasibility Evaluator", "agents/feasibility_evaluator", vars_,
                          FeasibilityEvaluation, lambda e: V.validate_evaluation(e, previous),
                          temperature=0.1, max_output_tokens=6000)


def step_pitch(deps: Deps, startup: StartupInput, market: MarketReport, fin: FinancialReport,
               product: ProductStrategy, evaluation: FeasibilityEvaluation,
               evidence: List[EvidenceItem]) -> Tuple[PitchOutput, List[str]]:
    verdict = evaluation.verdict
    mode = "investor_ready" if verdict == "APPROVED" else "conditional"
    ids = set(cited_ids(market, product, fin.assumptions))
    used = [e for e in evidence if e.id in ids]
    allowed = list(allowed_numbers(fin)) + context_numbers(startup, market, product, evaluation)
    vars_ = {"today": deps.today.isoformat(), "pitch_mode": mode, "verdict": verdict,
             "founder_input_json": data_block(startup), "market_report_json": data_block(market),
             "financial_report_json": data_block(finance_view(fin)),
             "product_strategy_json": data_block(product), "evaluation_json": data_block(evaluation),
             "evidence_json": data_block(evidence_view(used))}
    return run_structured(deps.llm, "Pitch Generator", "agents/pitch_generator", vars_, PitchOutput,
                          lambda p: V.validate_pitch(p, verdict, fin, startup, evidence, allowed),
                          temperature=0.4, max_output_tokens=16000)
