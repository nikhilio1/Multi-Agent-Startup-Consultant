"""LangGraph orchestrator.

    validate_input -> idea_check -> research -> evidence_check -> market -> financial -> product -> evaluate
                                                                      |
              APPROVED / NOT_VIABLE_AS_STATED / revisions exhausted --+--> pitch -> finalize
              NEEDS_REVISION and revision_count < max --------------------> revise -> evaluate (loop)

* idea_check (free rules, then one small Gemini call) and evidence_check stop the run early with
  status "stopped" when the idea is not ready; no later agent is called.
* Any failure routes straight to `finalize` with status "failed"; completed outputs stay in
  the state so `run_pipeline(..., resume_state=state)` continues without repeating them.
* Nodes are idempotent: a node whose output already exists is skipped.
* Revision count is owned by code (state), never by an agent.
"""
import operator
import time
from typing import Annotated, Any, Callable, Dict, List, Optional, Tuple, TypedDict

from langgraph.graph import END, START, StateGraph

from . import agents as A
from .render import dedupe_items
from .schemas import (EvidenceItem, FeasibilityEvaluation, FinalResult, FinancialReport, IdeaGate,
                      MarketReport, PitchOutput, ProductStrategy, StartupInput)


class State(TypedDict, total=False):
    raw_input: dict
    startup: StartupInput
    evidence: List[EvidenceItem]
    research_done: bool
    market: MarketReport
    financial: FinancialReport
    product: ProductStrategy
    evaluation: FeasibilityEvaluation
    evaluated_at_revision: int
    revision_count: int
    pitch: PitchOutput
    idea_gate: IdeaGate
    status: str                       # "running" | "failed" | "stopped"
    failure: Optional[str]
    stop_reason: Optional[str]
    clarifying_questions: List[str]
    stopped_at: Optional[str]
    warnings: Annotated[List[str], operator.add]
    trace: Annotated[List[dict], operator.add]


def _guard(name: str, fn: Callable[[State], Dict[str, Any]]):
    def node(state: State) -> Dict[str, Any]:
        if state.get("status") in ("failed", "stopped"):
            return {}
        t0 = time.time()
        try:
            update = fn(state)
        except A.Stop as e:
            return {"status": "stopped", "stop_reason": e.reason, "clarifying_questions": e.questions,
                    "stopped_at": e.stage or name,
                    **({"idea_gate": e.gate} if e.gate else {}),
                    "trace": [{"step": name, "ok": True, "stopped": True,
                               "seconds": round(time.time() - t0, 2)}]}
        except A.InputError as e:
            return {"status": "failed", "failure": "Input rejected: " + "; ".join(e.messages),
                    "trace": [{"step": name, "ok": False, "seconds": round(time.time() - t0, 2)}]}
        except A.AgentFailure as e:
            return {"status": "failed", "failure": f"{e.agent} failed: {e.reason}",
                    "trace": [{"step": name, "ok": False, "seconds": round(time.time() - t0, 2)}]}
        except Exception as e:  # never let an unexpected error look like success
            return {"status": "failed", "failure": f"Unexpected error in {name} ({type(e).__name__}).",
                    "trace": [{"step": name, "ok": False, "seconds": round(time.time() - t0, 2)}]}
        update.setdefault("trace", [])
        update["trace"] = update["trace"] + [{"step": name, "ok": True, "seconds": round(time.time() - t0, 2)}]
        return update
    return node


def build_graph(deps: A.Deps):
    def n_validate(s: State):
        if "startup" in s:
            return {}
        startup, warns = A.step_validate_input(s["raw_input"])
        return {"startup": startup, "warnings": warns, "revision_count": 0}

    def n_idea_check(s: State):
        if "idea_gate" in s:
            return {}
        gate, w = A.step_idea_check(deps, s["startup"])
        return {"idea_gate": gate, "warnings": w}

    def n_evidence_check(s: State):
        A.step_evidence_check(deps, s["startup"], s["evidence"])
        return {}

    def n_research(s: State):
        if s.get("research_done"):
            return {}
        evidence, warns = A.step_research(deps, s["startup"])
        return {"evidence": evidence, "research_done": True, "warnings": warns}

    def n_market(s: State):
        if "market" in s:
            return {}
        m, w = A.step_market(deps, s["startup"], s["evidence"])
        return {"market": m, "warnings": w}

    def n_financial(s: State):
        if "financial" in s:
            return {}
        f, w = A.step_financial(deps, s["startup"], s["market"], s["evidence"])
        extra = ["The financial model could not be computed because inputs are unknown: "
                 + "; ".join(f.plausibility_flags)] if f.status == "insufficient_inputs" else []
        return {"financial": f, "warnings": w + extra}

    def n_product(s: State):
        if "product" in s:
            return {}
        p, w = A.step_product(deps, s["startup"], s["market"], s["financial"], s["evidence"])
        return {"product": p, "warnings": w}

    def n_evaluate(s: State):
        rc = s.get("revision_count", 0)
        if "evaluation" in s and s.get("evaluated_at_revision") == rc:
            return {}
        ev, w = A.step_evaluate(deps, s["startup"], s["market"], s["financial"], s["product"], rc,
                                s.get("evaluation"))
        return {"evaluation": ev, "evaluated_at_revision": rc, "warnings": w}

    def n_revise(s: State):
        rc = s.get("revision_count", 0)
        p, w = A.step_product(deps, s["startup"], s["market"], s["financial"], s["evidence"],
                              revision=(rc + 1, s["evaluation"], s["product"]))
        return {"product": p, "revision_count": rc + 1, "warnings": w}

    def n_pitch(s: State):
        if "pitch" in s:
            return {}
        extra = []
        ev = s["evaluation"]
        if ev.verdict == "NEEDS_REVISION":
            extra.append("Revision limit reached; remaining issues are disclosed in the pitch.")
        pitch, w = A.step_pitch(deps, s["startup"], s["market"], s["financial"], s["product"], ev, s["evidence"])
        return {"pitch": pitch, "warnings": w + extra}

    def n_finalize(s: State):
        return {}

    def after(next_node: str):
        return lambda s: "finalize" if s.get("status") == "failed" else next_node

    def after_eval(s: State) -> str:
        if s.get("status") in ("failed", "stopped"):
            return "finalize"
        v = s["evaluation"].verdict
        if v == "NEEDS_REVISION" and s.get("revision_count", 0) < deps.max_revisions:
            return "revise"
        return "pitch"

    g = StateGraph(State)
    for name, fn in [("validate_input", n_validate), ("idea_check", n_idea_check),
                     ("research", n_research), ("evidence_check", n_evidence_check), ("market", n_market),
                     ("financial", n_financial), ("product", n_product), ("evaluate", n_evaluate),
                     ("revise", n_revise), ("pitch", n_pitch)]:
        g.add_node(name, _guard(name, fn))
    g.add_node("finalize", n_finalize)
    g.add_edge(START, "validate_input")
    chain = ["validate_input", "idea_check", "research", "evidence_check", "market", "financial",
             "product", "evaluate"]
    for a, b in zip(chain, chain[1:]):
        g.add_conditional_edges(a, after(b), {b: b, "finalize": "finalize"})
    g.add_conditional_edges("evaluate", after_eval, {"revise": "revise", "pitch": "pitch", "finalize": "finalize"})
    g.add_conditional_edges("revise", after("evaluate"), {"evaluate": "evaluate", "finalize": "finalize"})
    g.add_conditional_edges("pitch", after("finalize"), {"finalize": "finalize"})
    g.add_edge("finalize", END)
    return g.compile()


# ----------------------------------------------------------------------------
# Public entry point
# ----------------------------------------------------------------------------
def build_final(state: State) -> FinalResult:
    failed = state.get("status") == "failed"
    stopped = state.get("status") == "stopped"
    ev = state.get("evaluation")
    fin = state.get("financial")
    warnings = list(dict.fromkeys(state.get("warnings", [])))   # de-duplicate, keep order
    if failed:
        status = "failed"
    elif stopped:
        status = "stopped"
    elif warnings or (ev and ev.verdict != "APPROVED") or (fin and fin.status != "computed") \
            or not state.get("evidence"):
        status = "completed_with_warnings"
    else:
        status = "completed"
    needs: List[str] = []
    if ev:
        needs += ev.human_decisions_required      # decisions first: they matter most
    for part in (state.get("market"), state.get("product"), fin.narrative if fin else None):
        needs += getattr(part, "human_verification_needed", []) or []
    return FinalResult(
        status=status, startup=state.get("startup"), evidence=state.get("evidence", []),
        market=state.get("market"), financial=fin, product=state.get("product"), evaluation=ev,
        pitch=state.get("pitch"), revision_count=state.get("revision_count", 0), warnings=warnings,
        human_verification_needed=dedupe_items(needs, limit=10),
        failure=(state.get("failure") or "The run stopped for an unknown reason.") if failed else None,
        stop_reason=(state.get("stop_reason") or "The idea was not ready for analysis.") if stopped else None,
        clarifying_questions=list(state.get("clarifying_questions") or []) if stopped else [],
        stopped_at=state.get("stopped_at") if stopped else None,
        idea_gate=state.get("idea_gate"))


def run_pipeline(raw_input: dict, deps: A.Deps, resume_state: Optional[State] = None,
                 on_step: Optional[Callable[[dict], None]] = None) -> Tuple[FinalResult, State]:
    """Run (or resume) the whole pipeline. Returns (FinalResult, state). Keep `state` to resume
    after a failure: completed steps are skipped."""
    graph = build_graph(deps)
    state: State = dict(resume_state) if resume_state else {"raw_input": raw_input, "warnings": [], "trace": []}
    state.update({"status": "running", "failure": None, "stop_reason": None, "clarifying_questions": [],
                  "stopped_at": None})
    seen = len(state.get("trace", []))
    last = state
    for last in graph.stream(state, config={"recursion_limit": 60}, stream_mode="values"):
        trace = last.get("trace", [])
        while on_step and seen < len(trace):
            on_step(trace[seen])
            seen += 1
    return build_final(last), last
