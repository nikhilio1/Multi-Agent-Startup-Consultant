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

from . import gates
from .finance_model import REQUIRED_DRIVERS
from .schemas import (EvidenceItem, FeasibilityEvaluation, FinancialAssumptions,
                      FinancialNarrative, FinancialReport, IdeaGate, Label, MarketReport, PitchOutput,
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


_FIG = re.compile(
    r"(?<![\w.])(\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d{1,2}(?:,\d{2})+,\d{3}(?:\.\d+)?|\d+(?:\.\d+)?)\s?"
    r"(thousand|million|billion|lakhs?|crores?|mn|bn|[kKmMbB](?![A-Za-z])|%|percent|per cent)?")
_FIGURE_FIELDS = ("statement", "pricing_note", "estimated_size_note", "willingness_to_pay_note")


def all_figures(text: str) -> List[tuple]:
    """Every figure in `text` as (value, is_percent, is_decimal, is_year). Scales (k, M, billion,
    lakh, crore) are applied; percentages keep their face value (35% -> 35)."""
    out = []
    for m in _FIG.finditer(text or ""):
        raw, suffix = m.group(1), (m.group(2) or "").lower()
        v = float(raw.replace(",", ""))
        pct = suffix in ("%", "percent", "per cent")
        if suffix and not pct:
            v *= _SCALES.get(suffix, 1.0)
        year = (not suffix and "," not in raw and "." not in raw and 1900 <= v <= 2100)
        out.append((v, pct, "." in raw, year))
    return out


def _needs_source(fig: tuple) -> bool:
    v, pct, dec, year = fig
    return not year and (pct or dec or v >= 100)


def _figure_in(v: float, pool: Sequence[float], tol: float) -> bool:
    return any(abs(v - a) <= tol * max(abs(a), 1.0) for a in pool)


def _figure_findings(path: str, d: dict, label: str, ids: Sequence[str],
                     texts: dict) -> List[Finding]:
    """A VERIFIED claim, size estimate or assumption may only state figures that its cited
    sources actually contain."""
    pool = [f[0] for i in ids if i in texts for f in all_figures(texts[i])]
    out: List[Finding] = []
    missing: List[float] = []
    for fld in _FIGURE_FIELDS:
        if isinstance(d.get(fld), str):
            missing += [f[0] for f in all_figures(d[fld]) if _needs_source(f) and not _figure_in(f[0], pool, 0.02)]
    if isinstance(d.get("value"), (int, float)) and not isinstance(d.get("value"), bool):
        if not _figure_in(float(d["value"]), pool, 0.05):
            missing.append(float(d["value"]))
    if missing:
        shown = ", ".join(f"{m:g}" for m in dict.fromkeys(missing))
        out.append(E(f"{path}: labelled VERIFIED, but the figure(s) {shown} do not appear in the cited "
                     f"sources {list(ids)}. Quote the figure the source gives, or relabel it ESTIMATED "
                     "with a methodology, or ASSUMPTION."))
    return out


def check_labels_and_evidence(model, valid_ids: Sequence[str],
                              evidence: Sequence[EvidenceItem] = ()) -> List[Finding]:
    """Every object carrying `label` + `evidence_ids` must obey the labelling rules.
    When `evidence` is given, VERIFIED figures must also appear in the cited sources."""
    out: List[Finding] = []
    valid = set(valid_ids)
    texts = {e.id: f"{e.title}. {e.snippet}" for e in evidence}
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
        if label == Label.VERIFIED.value and texts and [i for i in ids if i in valid]:
            out += _figure_findings(path, d, label, [i for i in ids if i in valid], texts)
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
def validate_idea_gate(g: IdeaGate, startup: StartupInput) -> List[Finding]:
    out: List[Finding] = []
    if g.verdict == "CLEAR":
        if not g.offering or not (g.customer or g.problem):
            out.append(E("CLEAR needs an offering and either a customer or a problem."))
    elif g.verdict == "VAGUE":
        if len(g.clarifying_questions) < 2 or not g.missing_elements:
            out.append(E("VAGUE needs at least 2 clarifying questions and at least 1 missing element."))
    else:
        if not g.reason.strip() or not g.clarifying_questions:
            out.append(E("NOT_A_BUSINESS needs a reason and at least 1 clarifying question."))
    if not g.reason.strip():
        out.append(E("Give a plain reason for the verdict."))
    # Faithfulness: restated fields must reuse the founder's own words.
    founder = " ".join(str(v) for v in startup.model_dump().values() if isinstance(v, str))
    known = {w[:gates.PREFIX] for w in gates.words(founder) if len(w) >= gates.PREFIX}
    for name in ("offering", "customer", "problem", "revenue_logic"):
        text = getattr(g, name)
        if not text:
            continue
        stems = [w[:gates.PREFIX] for w in gates.words(text)
                 if len(w) >= gates.PREFIX and w not in gates.STOPWORDS]
        if stems and sum(1 for t in stems if t in known) / len(stems) < 0.6:
            out.append(E(f"'{name}' contains ideas that are not in the founder's text. "
                         "Use the founder's own words, or null."))
    return out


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
    out = check_labels_and_evidence(r, [e.id for e in evidence], evidence)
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
    out = check_labels_and_evidence(a, [e.id for e in evidence], evidence)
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
    out = check_labels_and_evidence(p, [e.id for e in evidence], evidence)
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
    out += guarantee_in_strategy(p)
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


_BUFFER_WORDS = re.compile(r"buffer|contingen|reserve|runway cushion", re.I)


def _buffer_tie_out(p: PitchOutput, fin: Optional[FinancialReport]) -> List[Finding]:
    """The raise is shortfall + 20%, so the buffer is 16.67% of the raise, not 20%."""
    if fin is None or fin.status != "computed":
        return []
    real = next(s for s in fin.scenarios if s.name == "realistic").metrics
    if real.recommended_raise <= 0:
        return []
    out = []
    for u in p.funding_ask.use_of_funds:
        if _BUFFER_WORDS.search(u.category) and abs(u.percent - real.buffer_share_of_raise_pct) > 1.5:
            out.append(E(f"use_of_funds '{u.category}' is {u.percent:g}% but the computed buffer is "
                         f"{real.buffer_share_of_raise_pct:g}% of the raise (a {20}% buffer on the shortfall). "
                         "Use the computed figure."))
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
    out += _buffer_tie_out(p, fin)
    out += numeric_grounding(p, allowed_numbers, "pitch")
    out += guarantee_language(p)
    return out


_GUARANTEE = re.compile(
    r"\b(guarantee[sd]?|guaranteeing|risk[- ]free|certain to|will definitely|sure to succeed|"
    r"cannot fail|can't fail|no risk|zero risk|foolproof|100% safe)\b", re.I)
_NEGATION = re.compile(r"\b(not|no|never|nor|without|cannot|can't|isn't|aren't|don't|doesn't|won't)\b"
                       r"[^.;:!?]{0,35}$", re.I)


def find_guarantees(text: str) -> List[str]:
    """Promise-like phrases in persuasive text. A negation shortly before the phrase
    ("are not guarantees") makes it a disclaimer, which is allowed."""
    hits = []
    for m in _GUARANTEE.finditer(text or ""):
        if not _NEGATION.search(text[max(0, m.start() - 35):m.start()]):
            hits.append(m.group(0))
    return hits


def guarantee_language(p: PitchOutput) -> List[Finding]:
    """Scan persuasive pitch text (summary, one-liner, plan sections, slides). Disclaimers and
    limitations are not scanned, because negations are expected there."""
    parts = [p.executive_summary, p.one_line_pitch] + [s.title + ". " + s.content for s in p.plan_sections]
    for sl in p.deck:
        parts += [sl.title, sl.speaker_notes] + sl.bullets
    hits = find_guarantees("\n".join(parts))
    return [E(f"The pitch contains guarantee language ({hits[0]!r}). Nobody can guarantee a startup "
              "outcome: rewrite it as an estimate or a commitment you control.")] if hits else []


def guarantee_in_strategy(p: ProductStrategy) -> List[Finding]:
    hits = find_guarantees("\n".join([p.vision, p.solution_summary, p.unique_value_proposition, p.mvp_goal]))
    return [E(f"The product strategy contains guarantee language ({hits[0]!r}). Rewrite it without "
              "promising an outcome.")] if hits else []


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
