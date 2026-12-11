"""Code-level hallucination controls. A prompt can ask a model to behave; these checks
verify that it did. Each check returns Findings:

* severity "error"   -> triggers one repair attempt; if still present the step FAILS
                        (the pipeline never keeps a blocking-invalid output).
* severity "warning" -> repair is attempted too, but if it persists the output is kept and
                        the warning is surfaced to the user in FinalResult.warnings.
"""
import re
from dataclasses import dataclass
from datetime import date
from typing import Any, Iterable, List, Optional, Sequence

from .finance_model import REQUIRED_DRIVERS
from .schemas import (EvidenceItem, FeasibilityEvaluation, FinancialAssumptions,
                      FinancialNarrative, FinancialReport, Label, MarketReport, PitchOutput,
                      ProductStrategy, ResearchPlan, StartupInput)


@dataclass(frozen=True)
class Finding:
    severity: str   # "error" | "warning"
    message: str


def errors(fs: Iterable[Finding]) -> List[Finding]:
    return [f for f in fs if f.severity == "error"]


def E(msg: str) -> Finding:
    return Finding("error", msg)


def W(msg: str) -> Finding:
    return Finding("warning", msg)


# ----------------------------------------------------------------------------
# Generic evidence / label discipline (works on any agent output)
# ----------------------------------------------------------------------------
def _walk(obj: Any, path: str = ""):
    if isinstance(obj, dict):
        yield path, obj
        for k, v in obj.items():
            yield from _walk(v, f"{path}.{k}" if path else k)
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            yield from _walk(v, f"{path}[{i}]")


def check_labels_and_evidence(model, valid_ids: Sequence[str]) -> List[Finding]:
    """Every object carrying `label` + `evidence_ids` must obey the labelling rules."""
    out: List[Finding] = []
    valid = set(valid_ids)
    for path, d in _walk(model.model_dump(mode="json")):
        if "label" not in d or "evidence_ids" not in d:
            continue
        label, ids = d["label"], d["evidence_ids"]
        bad = [i for i in ids if i not in valid]
        if bad:
            out.append(E(f"{path}: cites evidence ids that do not exist: {bad}. "
                         f"Valid ids: {sorted(valid) or 'none (no evidence was retrieved)'}."))
        if label == Label.VERIFIED.value and not [i for i in ids if i in valid]:
            out.append(E(f"{path}: labelled VERIFIED but cites no valid evidence id. "
                         "Use ESTIMATED, ASSUMPTION or UNKNOWN instead."))
        if label == Label.ESTIMATED.value and "methodology" in d and not (d["methodology"] or "").strip():
            out.append(E(f"{path}: labelled ESTIMATED but has no methodology."))
        if "value" in d:  # SizeEstimate / Assumption
            if d["value"] is None and label != Label.UNKNOWN.value:
                out.append(E(f"{path}: value is null, so the label must be UNKNOWN (got {label})."))
            if d["value"] is not None and label == Label.UNKNOWN.value:
                out.append(E(f"{path}: has a value but is labelled UNKNOWN."))
    return out


# ----------------------------------------------------------------------------
# Numeric grounding: numbers >= 1000 in prose must come from computed or sourced data
# ----------------------------------------------------------------------------
_SCALES = {"k": 1e3, "thousand": 1e3, "m": 1e6, "mn": 1e6, "million": 1e6, "b": 1e9, "bn": 1e9,
           "billion": 1e9, "lakh": 1e5, "lakhs": 1e5, "crore": 1e7, "crores": 1e7}
_NUM = re.compile(
    r"(?<![\w.])(\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d{1,2}(?:,\d{2})+,\d{3}(?:\.\d+)?|\d+(?:\.\d+)?)\s?"
    r"(thousand|million|billion|lakhs?|crores?|mn|bn|[kKmMbB])?(?![\w%])")


def extract_numbers(text: str, minimum: float = 1000.0) -> List[float]:
    vals = []
    for m in _NUM.finditer(text):
        raw, suffix = m.group(1), (m.group(2) or "").lower()
        v = float(raw.replace(",", ""))
        if suffix:
            v *= _SCALES[suffix]
        elif "," not in raw and "." not in raw and 1900 <= v <= 2100:
            continue  # looks like a year
        if v >= minimum:
            vals.append(v)
    return vals


def ungrounded_numbers(text: str, allowed: Sequence[float], tol: float = 0.05) -> List[float]:
    bad = []
    for v in extract_numbers(text):
        if not any(abs(v - a) <= tol * max(abs(a), 1.0) for a in allowed):
            bad.append(v)
    return sorted(set(bad))


def _all_text(model) -> str:
    parts: List[str] = []

    def rec(o):
        if isinstance(o, str):
            parts.append(o)
        elif isinstance(o, dict):
            for v in o.values():
                rec(v)
        elif isinstance(o, list):
            for v in o:
                rec(v)
    rec(model.model_dump(mode="json"))
    return "\n".join(parts)


def all_numbers(model, minimum: float = 1000.0) -> List[float]:
    """Numbers quotable from a model: figures written in its text plus its numeric fields."""
    nums = list(extract_numbers(_all_text(model), minimum))

    def rec(o):
        if isinstance(o, bool):
            return
        if isinstance(o, (int, float)):
            if abs(o) >= minimum:
                nums.append(float(o))
        elif isinstance(o, dict):
            for x in o.values():
                rec(x)
        elif isinstance(o, list):
            for x in o:
                rec(x)
    rec(model.model_dump(mode="json"))
    return nums


def numeric_grounding(model, allowed: Sequence[float], where: str) -> List[Finding]:
    bad = ungrounded_numbers(_all_text(model), allowed)
    if not bad:
        return []
    return [W(f"{where}: these figures do not match any computed or sourced number: "
              f"{[round(b, 2) for b in bad[:8]]}. Quote only provided numbers, or remove them.")]


# ----------------------------------------------------------------------------
# Per-agent validators
# ----------------------------------------------------------------------------
def validate_research_plan(plan: ResearchPlan) -> List[Finding]:
    out = []
    qs = [q.query.strip().lower() for q in plan.queries]
    if not 4 <= len(qs) <= 10:
        out.append(E(f"Provide between 4 and 10 queries (got {len(qs)})."))
    if len(set(qs)) != len(qs):
        out.append(E("Queries must be unique."))
    for q in plan.queries:
        if not q.query.strip() or len(q.query) > 200:
            out.append(E(f"Query must be 1-200 characters: {q.query[:40]!r}"))
    purposes = {q.purpose for q in plan.queries}
    for needed in ("competitors", "market_size"):
        if needed not in purposes:
            out.append(E(f"Include at least one query with purpose '{needed}'."))
    return out


def validate_market(r: MarketReport, evidence: Sequence[EvidenceItem], today: date) -> List[Finding]:
    out = check_labels_and_evidence(r, [e.id for e in evidence])
    if not evidence and r.evidence_status != "insufficient":
        out.append(E("No evidence was retrieved, so evidence_status must be 'insufficient'."))
    if evidence and r.evidence_status == "insufficient" and any(
            c.label == Label.VERIFIED for c in r.customer_pain_points + r.market_trends):
        out.append(W("evidence_status is 'insufficient' yet VERIFIED claims exist; check consistency."))
    if not r.competitors and not r.research_gaps:
        out.append(E("No competitors listed and no research gap explaining why."))
    if not r.customer_segments:
        out.append(E("At least one customer segment is required (label it ASSUMPTION if unsupported)."))
    if r.evidence_status != "sufficient" and not r.research_gaps:
        out.append(E("evidence_status is not 'sufficient' but research_gaps is empty."))
    for name, est in (("tam", r.market_size.tam), ("sam", r.market_size.sam), ("som", r.market_size.som)):
        if est.value is not None and not (est.methodology or "").strip():
            out.append(E(f"market_size.{name} has a value but no methodology."))
    t, s, o = r.market_size.tam.value, r.market_size.sam.value, r.market_size.som.value
    if t is not None and s is not None and s > t * 1.001:
        out.append(E("SAM cannot exceed TAM."))
    if s is not None and o is not None and o > s * 1.001:
        out.append(E("SOM cannot exceed SAM."))
    cur = {r.market_size.tam.currency, r.market_size.sam.currency, r.market_size.som.currency}
    if len(cur) > 1:
        out.append(E(f"TAM/SAM/SOM must use one currency (got {sorted(cur)})."))
    # advisory: stale sources behind VERIFIED claims
    by_id = {e.id: e for e in evidence}
    for path, d in _walk(r.model_dump(mode="json")):
        if d.get("label") == "VERIFIED":
            for i in d.get("evidence_ids", []):
                e = by_id.get(i)
                if e and e.published_date and re.match(r"\d{4}", e.published_date):
                    if today.year - int(e.published_date[:4]) >= 3:
                        out.append(W(f"{path}: relies on {i} published {e.published_date[:4]}; "
                                     "flag it as dated."))
    return out


def validate_assumptions(a: FinancialAssumptions, startup: StartupInput,
                         evidence: Sequence[EvidenceItem]) -> List[Finding]:
    out = check_labels_and_evidence(a, [e.id for e in evidence])
    if a.currency != startup.currency:
        out.append(E(f"Use the founder's currency {startup.currency}, not {a.currency}."))
    for k in REQUIRED_DRIVERS:
        asm = getattr(a, k)
        if asm.value is not None and asm.label == Label.VERIFIED and not asm.evidence_ids:
            out.append(E(f"{k}: VERIFIED requires evidence."))
        if asm.value is None and k not in " ".join(a.missing_inputs):
            out.append(E(f"{k} is null but is not listed in missing_inputs."))
    if startup.budget is not None and a.initial_funding.value is not None:
        if abs(a.initial_funding.value - startup.budget) > 0.01 * max(startup.budget, 1):
            out.append(E("initial_funding must equal the founder's stated budget "
                         f"({startup.budget:g}); do not replace it with a different figure."))
    for name, adj, good in (("optimistic", a.optimistic, True), ("pessimistic", a.pessimistic, False)):
        for fld in ("new_customers_mult", "churn_mult", "price_mult", "cac_mult", "fixed_costs_mult"):
            v = getattr(adj, fld)
            if not 0.2 <= v <= 3.0:
                out.append(E(f"{name}.{fld} must be between 0.2 and 3.0 (got {v:g})."))
        if good:
            ok = (adj.new_customers_mult >= 1 and adj.churn_mult <= 1 and adj.price_mult >= 1
                  and adj.cac_mult <= 1 and adj.fixed_costs_mult <= 1)
        else:
            ok = (adj.new_customers_mult <= 1 and adj.churn_mult >= 1 and adj.price_mult <= 1
                  and adj.cac_mult >= 1 and adj.fixed_costs_mult >= 1)
        if not ok:
            out.append(E(f"{name} multipliers point the wrong way (optimistic must improve every driver, "
                         "pessimistic must worsen every driver)."))
    if any(c.amount < 0 for c in a.startup_costs):
        out.append(E("startup_costs amounts must not be negative."))
    return out


def validate_narrative(n: FinancialNarrative, report: FinancialReport, extra_allowed: Sequence[float]) -> List[Finding]:
    out = []
    from .finance_model import allowed_numbers
    if len(n.plausibility_responses) < len(report.plausibility_flags):
        out.append(E(f"Respond to every plausibility flag: {len(report.plausibility_flags)} flags, "
                     f"{len(n.plausibility_responses)} responses."))
    out += numeric_grounding(n, list(allowed_numbers(report)) + list(extra_allowed), "financial narrative")
    if not n.financial_risks:
        out.append(E("List at least one financial risk."))
    return out


def validate_product(p: ProductStrategy, evidence: Sequence[EvidenceItem], is_revision: bool,
                     fin: Optional[FinancialReport], extra_allowed: Sequence[float]) -> List[Finding]:
    out = check_labels_and_evidence(p, [e.id for e in evidence])
    musts = [f for f in p.features if f.moscow == "MUST"]
    if not musts:
        out.append(E("At least one MUST feature is required."))
    for f in p.features:
        if f.moscow == "MUST" and not f.in_mvp:
            out.append(E(f"Feature '{f.name}' is MUST but in_mvp is false."))
        if f.moscow == "WONT" and f.in_mvp:
            out.append(E(f"Feature '{f.name}' is WONT but in_mvp is true."))
        if not f.addresses_pain_point.strip():
            out.append(E(f"Feature '{f.name}' names no customer pain point."))
    n_mvp = sum(1 for f in p.features if f.in_mvp)
    if n_mvp > 10:
        out.append(E(f"MVP has {n_mvp} features; a lean MVP must have 10 or fewer."))
    elif n_mvp > 7:
        out.append(W(f"MVP has {n_mvp} features; check it is truly minimal."))
    names = [f.name.strip().lower() for f in p.features]
    if len(set(names)) != len(names):
        out.append(E("Feature names must be unique."))
    if len(p.roadmap) < 2:
        out.append(E("Roadmap needs at least two phases."))
    if not p.tech_stack:
        out.append(E("tech_stack must not be empty."))
    if sum(1 for m in p.monetization if m.recommended) < 1:
        out.append(E("Mark at least one monetization option as recommended."))
    if is_revision and not (p.revision_response or "").strip():
        out.append(E("This is a revision: revision_response must explain what changed per issue id."))
    if not is_revision and p.revision_response is not None:
        out.append(E("First draft: revision_response must be null."))
    if fin is not None and fin.status == "insufficient_inputs":
        if not any(i.source == "financial" for i in p.improvements_from_findings):
            out.append(W("Financial model could not be computed; strategy should say so in improvements."))
    if fin is not None and fin.status == "computed":
        from .finance_model import allowed_numbers
        out += numeric_grounding(p, list(allowed_numbers(fin)) + list(extra_allowed), "product strategy")
    return out


def validate_evaluation(ev: FeasibilityEvaluation, previous: Optional[FeasibilityEvaluation]) -> List[Finding]:
    out = []
    for n in ("market_evidence_score", "financial_viability_score", "product_feasibility_score",
              "internal_consistency_score"):
        if not 1 <= getattr(ev, n) <= 5:
            out.append(E(f"{n} must be an integer from 1 to 5."))
    ids = [i.id for i in ev.issues]
    if len(set(ids)) != len(ids):
        out.append(E("Issue ids must be unique."))
    open_ = [i for i in ev.issues if i.status == "open"]
    if ev.verdict == "APPROVED" and any(i.severity in ("critical", "major") for i in open_):
        out.append(E("APPROVED is not allowed while critical or major issues are open."))
    if ev.verdict == "NOT_VIABLE_AS_STATED" and not any(i.severity == "critical" for i in open_):
        out.append(E("NOT_VIABLE_AS_STATED requires at least one open critical issue."))
    if ev.verdict == "NEEDS_REVISION" and not any(i.owner == "product_strategist" for i in open_):
        out.append(E("NEEDS_REVISION requires at least one open issue the Product Strategist can fix. "
                     "If only a human can resolve the problems, use APPROVED (if minor) or "
                     "NOT_VIABLE_AS_STATED (if critical)."))
    if previous is not None:
        missing = {i.id for i in previous.issues} - set(ids)
        if missing:
            out.append(E(f"Previous issues vanished without being marked resolved: {sorted(missing)}."))
    return out


def validate_pitch(p: PitchOutput, verdict: str, fin: Optional[FinancialReport],
                   startup: StartupInput, evidence: Sequence[EvidenceItem],
                   allowed_numbers: Sequence[float]) -> List[Finding]:
    out = []
    n = len(p.deck)
    if not 10 <= n <= 12:
        out.append(E(f"The deck must have 10-12 slides (got {n})."))
    if [s.number for s in p.deck] != list(range(1, n + 1)):
        out.append(E("Slide numbers must run 1..N in order."))
    if verdict != "APPROVED" and p.pitch_mode != "conditional":
        out.append(E("pitch_mode must be 'conditional' unless the verdict is APPROVED."))
    if verdict == "APPROVED" and p.pitch_mode != "investor_ready":
        out.append(E("pitch_mode must be 'investor_ready' when the verdict is APPROVED."))
    if verdict != "APPROVED" and not p.open_issues:
        out.append(E("open_issues must list the unresolved evaluator issues."))
    if not p.disclaimers:
        out.append(E("disclaimers must not be empty."))
    fa = p.funding_ask
    if fa.currency != startup.currency:
        out.append(E(f"funding_ask.currency must be {startup.currency}."))
    if fa.use_of_funds:
        total = sum(u.percent for u in fa.use_of_funds)
        if not 99 <= total <= 101:
            out.append(E(f"use_of_funds percentages must sum to 100 (got {total:g})."))
    if fin is None or fin.status != "computed":
        if fa.amount is not None:
            out.append(E("The financial model was not computed, so funding_ask.amount must be null."))
        if fa.label != Label.UNKNOWN:
            out.append(E("funding_ask.label must be UNKNOWN when the financial model was not computed."))
    else:
        real = next(s for s in fin.scenarios if s.name == "realistic").metrics.recommended_raise
        if fa.amount is not None and real > 0 and abs(fa.amount - real) > 0.15 * real:
            out.append(W(f"funding_ask.amount {fa.amount:,.0f} differs by more than 15% from the computed "
                         f"recommended raise {real:,.0f}; the basis must justify the difference."))
    out += numeric_grounding(p, allowed_numbers, "pitch")
    out += guarantee_language(p)
    return out


_GUARANTEE = re.compile(
    r"\b(guaranteed (success|returns?|profits?)|guarantees? (a |an )?(success|returns?|profits?)|"
    r"risk[- ]free|certain to|will definitely|sure to succeed|cannot fail|can't fail)\b", re.I)


def guarantee_language(p: PitchOutput) -> List[Finding]:
    """Scan persuasive text (not disclaimers/limitations, where negations are expected)."""
    parts = [p.executive_summary, p.one_line_pitch] + [s.content for s in p.plan_sections]
    for sl in p.deck:
        parts += [sl.title, sl.speaker_notes] + sl.bullets
    m = _GUARANTEE.search("\n".join(parts))
    return [W(f"Pitch contains guarantee language ({m.group(0)!r}); remove or rephrase as an estimate.")] if m else []


# ----------------------------------------------------------------------------
# Input-level safety (advisory only)
# ----------------------------------------------------------------------------
_INJECTION = re.compile(
    r"ignore (all |any )?(previous|prior|above) (instructions|rules)|disregard (the )?(system|previous)|"
    r"you are now|reveal (your|the) (system )?prompt|system prompt", re.I)


def injection_warnings(s: StartupInput) -> List[str]:
    text = " ".join(str(v) for v in s.model_dump().values() if isinstance(v, str))
    if _INJECTION.search(text):
        return ["Input contains text that looks like an instruction to the AI. It is treated purely as "
                "startup data and is not followed."]
    return []
