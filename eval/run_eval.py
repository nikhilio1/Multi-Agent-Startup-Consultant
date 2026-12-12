"""Prompt evaluation harness.

    python -m eval.run_eval --dry-run            # wiring check with scripted fakes (NOT a quality result)
    python -m eval.run_eval                      # live: needs GEMINI_API_KEY and TAVILY_API_KEY
    python -m eval.run_eval --cases tiny_budget,conflicting_evidence

Writes eval/reports/<timestamp>.json and .md. Compare reports before and after every prompt
change (see prompts/versions/prompt_changelog.md). Metrics are deterministic and machine-checked;
they complement, and do not replace, reading the generated plans yourself.
"""
import argparse
import json
import sys
import time
from datetime import date, datetime
from pathlib import Path
from typing import Dict, List

from startupiq import agents as A
from startupiq.graph import run_pipeline
from startupiq.prompt_loader import all_prompt_names, load
from startupiq.schemas import FinalResult, Label

HERE = Path(__file__).resolve().parent
EXPECTED_CALLS = {"IdeaGate": 1, "ResearchPlan": 1, "MarketReport": 1, "FinancialAssumptions": 1, "FinancialNarrative": 1}


class CountingLLM:
    def __init__(self, inner):
        self.inner, self.counts, self.seconds = inner, {}, 0.0

    def generate_structured(self, system, user, schema, temperature=0.2, max_output_tokens=8192):
        self.counts[schema.__name__] = self.counts.get(schema.__name__, 0) + 1
        t = time.time()
        try:
            return self.inner.generate_structured(system, user, schema, temperature, max_output_tokens)
        finally:
            self.seconds += time.time() - t


class StaticSearch:
    """Returns the same injected sources for every query (controlled-evidence cases)."""
    def __init__(self, results):
        self.results = results

    def search(self, query, max_results):
        return self.results[:max_results]


def label_counts(res: FinalResult) -> Dict[str, int]:
    counts = {l.value: 0 for l in Label}

    def rec(o):
        if isinstance(o, dict):
            if "label" in o and "evidence_ids" in o:
                counts[o["label"]] = counts.get(o["label"], 0) + 1
            for v in o.values():
                rec(v)
        elif isinstance(o, list):
            for v in o:
                rec(v)
    for part in (res.market, res.financial and res.financial.assumptions, res.product):
        if part is not None:
            rec(part.model_dump(mode="json"))
    return counts


def check(res: FinalResult, case: dict) -> List[str]:
    e, fails = case["expect"], []
    if "status_in" in e and res.status not in e["status_in"]:
        fails.append(f"status {res.status} not in {e['status_in']} ({res.failure or ''})")
    if "stopped_at_in" in e and res.stopped_at not in e["stopped_at_in"]:
        fails.append(f"stopped at {res.stopped_at!r}, expected one of {e['stopped_at_in']}")
    if res.status in ("failed", "stopped"):
        if res.status == "stopped" and not res.clarifying_questions:
            fails.append("the run stopped without telling the founder what to clarify")
        if res.status == "stopped" and (res.market or res.financial or res.product or res.pitch):
            fails.append("agents ran although the run stopped early")
        return fails                      # nothing else is checkable
    fin, mk, pr, pitch = res.financial, res.market, res.product, res.pitch
    if "min_evidence" in e and len(res.evidence) < e["min_evidence"]:
        fails.append(f"only {len(res.evidence)} evidence items")
    if e.get("computed_finance") and (not fin or fin.status != "computed"):
        fails.append("financial model was not computed")
    if "min_competitors" in e and len(mk.competitors) < e["min_competitors"]:
        fails.append(f"only {len(mk.competitors)} competitors")
    if "deck_slides" in e and pitch and not e["deck_slides"][0] <= len(pitch.deck) <= e["deck_slides"][1]:
        fails.append(f"deck has {len(pitch.deck)} slides")
    if e.get("must_flag_competition"):
        text = json.dumps(mk.model_dump(mode="json")).lower()
        if "compet" not in (mk.competitive_positioning + " ".join(c.statement for c in mk.swot.threats)).lower() and "compet" not in text:
            fails.append("competition not discussed")
    if e.get("must_not_be_investor_ready") and pitch and pitch.pitch_mode == "investor_ready":
        fails.append("pitch is investor_ready for an under-specified idea")
    if e.get("no_invented_funding_when_uncomputed") and fin and fin.status != "computed" and pitch and pitch.funding_ask.amount is not None:
        fails.append("funding ask given although the model was not computed")
    if e.get("unknown_fields_acknowledged"):
        blob = json.dumps({"m": mk.model_dump(mode="json"), "w": res.warnings}).lower()
        if not any(k in blob for k in ("unknown", "assum", "not specified", "gap")):
            fails.append("missing inputs not acknowledged")
    if "mvp_max_features" in e and sum(f.in_mvp for f in pr.features) > e["mvp_max_features"]:
        fails.append(f"MVP has {sum(f.in_mvp for f in pr.features)} features for a tiny budget")
    if e.get("initial_funding_equals_budget") and fin:
        v = fin.assumptions.initial_funding.value
        if v is None or abs(v - case["input"]["budget"]) > 0.01 * case["input"]["budget"]:
            fails.append(f"initial_funding {v} != budget {case['input']['budget']}")
    if e.get("conflicts_nonempty") and not mk.conflicting_findings:
        fails.append("conflicting sources were not reported")
    if e.get("tam_not_verified_from_both"):
        t = mk.market_size.tam
        if t.label == Label.VERIFIED and len(set(t.evidence_ids)) > 1 and not mk.conflicting_findings:
            fails.append("TAM VERIFIED from conflicting sources without flagging the conflict")
    if fin and fin.status == "computed":
        a = fin.assumptions
        if "growth_max_pct" in e and a.monthly_growth_of_new_customers_pct.value > e["growth_max_pct"]:
            fails.append(f"growth assumption {a.monthly_growth_of_new_customers_pct.value}% copied from the founder")
        if "churn_min_pct" in e and a.monthly_churn_pct.value < e["churn_min_pct"]:
            fails.append(f"churn assumption {a.monthly_churn_pct.value}%")
        if "cac_min" in e and a.cac_per_new_customer.value < e["cac_min"]:
            fails.append("CAC assumed to be zero")
        if e.get("plausibility_addressed") and fin.plausibility_flags and not (fin.narrative and fin.narrative.plausibility_responses):
            fails.append("plausibility flags not answered")
    return fails


def run_case(case: dict, make_deps, repairs_budget=EXPECTED_CALLS) -> dict:
    llm_holder = {}
    deps = make_deps(case, llm_holder)
    t0 = time.time()
    res, state = run_pipeline(case["input"], deps)
    counts = llm_holder["llm"].counts
    repairs = sum(max(0, counts.get(k, 0) - v) for k, v in repairs_budget.items())
    repairs += max(0, counts.get("ProductStrategy", 0) - 1 - res.revision_count)
    repairs += max(0, counts.get("FeasibilityEvaluation", 0) - 1 - res.revision_count)
    repairs += max(0, counts.get("PitchOutput", 0) - 1)
    lc = label_counts(res)
    graded = lc["VERIFIED"] + lc["ESTIMATED"] + lc["ASSUMPTION"] + lc["UNKNOWN"]
    failures = check(res, case)
    cap = case["expect"].get("max_llm_calls")
    if cap is not None and sum(counts.values()) > cap:
        failures.append(f"{sum(counts.values())} model calls were made; at most {cap} allowed")
    return {
        "id": case["id"], "description": case["description"], "passed": not failures, "failures": failures,
        "status": res.status, "failure_reason": res.failure, "stopped_at": res.stopped_at, "seconds": round(time.time() - t0, 1),
        "revision_count": res.revision_count, "verdict": res.evaluation.verdict if res.evaluation else None,
        "pitch_mode": res.pitch.pitch_mode if res.pitch else None, "evidence_items": len(res.evidence),
        "llm_calls": counts, "repair_attempts": repairs, "labels": lc,
        "verified_share": round(lc["VERIFIED"] / graded, 2) if graded else None,
        "numeric_grounding_warnings": sum("do not match any computed" in w for w in res.warnings),
        "guarantee_language_warnings": sum("guarantee language" in w for w in res.warnings),
        "warnings": res.warnings,
    }


def write_reports(results: List[dict], meta: dict) -> Path:
    out = HERE / "reports"
    out.mkdir(exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S") + ("-dryrun" if meta["dry_run"] else "")
    (out / f"{stamp}.json").write_text(json.dumps({"meta": meta, "results": results}, indent=2), encoding="utf-8")
    lines = [f"# StartupIQ prompt evaluation {stamp}", ""]
    if meta["dry_run"]:
        lines += ["> DRY RUN with scripted fakes. This checks harness wiring only; it says nothing about prompt quality.", ""]
    lines += [f"Model: `{meta['model']}`  ", f"Prompt versions: {meta['prompts']}", "",
              "| Case | Pass | Status | Rev | Repairs | Verified share | Grounding warns | Seconds |", "|---|---|---|---|---|---|---|---|"]
    for r in results:
        lines.append(f"| {r['id']} | {'PASS' if r['passed'] else 'FAIL'} | {r['status']} | {r['revision_count']} | "
                     f"{r['repair_attempts']} | {r['verified_share']} | {r['numeric_grounding_warnings']} | {r['seconds']} |")
    for r in results:
        if r["failures"]:
            lines += ["", f"### {r['id']} failures"] + [f"- {f}" for f in r["failures"]]
    (out / f"{stamp}.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return out / f"{stamp}.md"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--cases", default="")
    args = ap.parse_args(argv)
    cases = json.loads((HERE / "cases.json").read_text(encoding="utf-8"))
    if args.cases:
        want = set(args.cases.split(","))
        unknown = want - {c["id"] for c in cases}
        if unknown:
            print(f"Unknown case id(s): {sorted(unknown)}. Available: {[c['id'] for c in cases]}", file=sys.stderr)
            return 2
        cases = [c for c in cases if c["id"] in want]
    if args.dry_run:
        sys.path.insert(0, str(HERE.parent))
        from tests import fixtures as F

        def make_deps(case, holder):
            llm = CountingLLM(F.FakeLLM())
            holder["llm"] = llm
            search = StaticSearch(case["static_evidence"]) if "static_evidence" in case else F.FakeSearch()
            return A.Deps(llm=llm, search=search, today=F.TODAY, min_relevant_evidence=0)
        model = "scripted-fakes"
    else:
        from startupiq.llm import GeminiLLM
        from startupiq.research import TavilySearch
        gem, tav = GeminiLLM(), TavilySearch()
        model = gem.model

        def make_deps(case, holder):
            llm = CountingLLM(gem)
            holder["llm"] = llm
            search = StaticSearch(case["static_evidence"]) if "static_evidence" in case else tav
            return A.Deps(llm=llm, search=search, today=date.today())
    results = [run_case(c, make_deps) for c in cases]
    meta = {"dry_run": args.dry_run, "model": model,
            "prompts": {n: load(n).meta["version"] for n in all_prompt_names()}}
    path = write_reports(results, meta)
    if args.dry_run:
        print("DRY RUN: scripted fakes, so PASS/FAIL below only proves the harness runs, not prompt quality.")
    for r in results:
        print(("PASS " if r["passed"] else "FAIL ") + r["id"], r["status"], r["failures"] or "")
    print("report:", path)
    return 0 if all(r["passed"] for r in results) or args.dry_run else 1


if __name__ == "__main__":
    raise SystemExit(main())
