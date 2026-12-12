"""The evaluation harness is itself code that decides pass/fail, so it needs tests."""
import json
import shutil
from pathlib import Path

import pytest

from eval import run_eval as E
from startupiq import graph as G
from startupiq.schemas import Label, MarketReport, PitchOutput, ProductStrategy, StartupInput
from tests import fixtures as F

KNOWN_EXPECT_KEYS = {
    "status_in", "min_evidence", "computed_finance", "deck_slides", "min_competitors", "must_flag_competition",
    "must_not_be_investor_ready", "no_invented_funding_when_uncomputed", "unknown_fields_acknowledged",
    "mvp_max_features", "initial_funding_equals_budget", "conflicts_nonempty", "tam_not_verified_from_both",
    "growth_max_pct", "churn_min_pct", "cac_min", "plausibility_addressed", "stopped_at_in",
    "max_llm_calls"}
CASES = json.loads((Path(E.HERE) / "cases.json").read_text(encoding="utf-8"))
BY_ID = {c["id"]: c for c in CASES}


@pytest.fixture(scope="module")
def good():
    res, _ = G.run_pipeline(F.RAW, F.deps())
    assert res.status == "completed"
    return res


def case(**expect):
    return {"id": "t", "description": "d", "input": dict(F.RAW), "expect": expect}


# ------------------------------------------------------------------ cases.json
def test_cases_file_defines_the_six_required_scenarios():
    assert [c["id"] for c in CASES] == ["realistic", "competitive", "insufficient_info", "tiny_budget",
                                        "conflicting_evidence", "unrealistic_finance", "not_a_business",
                                        "bottle_to_filament"]


@pytest.mark.parametrize("c", CASES, ids=[c["id"] for c in CASES])
def test_every_case_is_well_formed(c):
    StartupInput(**c["input"])                                    # input must be valid
    assert set(c["expect"]) <= KNOWN_EXPECT_KEYS, set(c["expect"]) - KNOWN_EXPECT_KEYS
    assert c["description"] and c["expect"]["status_in"]
    for r in c.get("static_evidence", []):
        assert r["url"].startswith("https://") and r["title"] and r["content"]


def test_scenario_specific_designs():
    assert BY_ID["tiny_budget"]["input"]["budget"] <= 1000 and BY_ID["tiny_budget"]["input"]["team_size"] == 1
    assert set(BY_ID["insufficient_info"]["input"]) == {"idea"}
    assert len(BY_ID["conflicting_evidence"]["static_evidence"]) >= 2
    assert "viral" in BY_ID["unrealistic_finance"]["input"]["additional_context"]


# ------------------------------------------------------------------ helpers
def test_counting_llm_counts_by_schema_and_survives_exceptions():
    inner = F.FakeLLM()
    inner.handlers[MarketReport] = lambda *a: RuntimeError("boom")
    c = E.CountingLLM(inner)
    c.generate_structured("s", "u", PitchOutput)
    c.generate_structured("s", "u", PitchOutput)
    with pytest.raises(RuntimeError):
        c.generate_structured("s", "u", MarketReport)
    assert c.counts == {"PitchOutput": 2, "MarketReport": 1} and c.seconds >= 0


def test_static_search_ignores_the_query_and_honours_max_results():
    s = E.StaticSearch([{"i": 1}, {"i": 2}, {"i": 3}])
    assert s.search("anything", 2) == [{"i": 1}, {"i": 2}] and s.search("other", 10) == [{"i": 1}, {"i": 2}, {"i": 3}]


def test_label_counts_matches_independent_count(good):
    counts = E.label_counts(good)
    dumped = json.dumps([good.market.model_dump(mode="json"), good.financial.assumptions.model_dump(mode="json"),
                         good.product.model_dump(mode="json")])
    assert set(counts) == {l.value for l in Label} and sum(counts.values()) == dumped.count('"evidence_ids"') > 20
    assert counts["VERIFIED"] > 0 and counts["ASSUMPTION"] > 0


# ------------------------------------------------------------------ check(): each expectation can fail
def test_a_clean_result_passes_a_strict_case(good):
    c = case(status_in=["completed"], min_evidence=3, computed_finance=True, min_competitors=1, deck_slides=[10, 12],
             mvp_max_features=6, initial_funding_equals_budget=True, growth_max_pct=25, churn_min_pct=1, cac_min=0.01,
             plausibility_addressed=True, unknown_fields_acknowledged=True, must_flag_competition=True)
    assert E.check(good, c) == []


def test_status_expectation(good):
    assert "status completed not in" in E.check(good, case(status_in=["failed"]))[0]


def test_failed_results_short_circuit_after_the_status_check(good):
    failed = good.model_copy(update={"status": "failed", "failure": "boom", "market": None})
    out = E.check(failed, case(status_in=["completed"], min_competitors=9, conflicts_nonempty=True))
    assert len(out) == 1 and "boom" in out[0]
    assert E.check(failed, case(status_in=["failed"], min_competitors=9)) == []


def mutate(res, part, **kw):
    return res.model_copy(update={part: getattr(res, part).model_copy(update=kw)})


@pytest.mark.parametrize("res_fn,expect,needle", [
    (lambda r: r, {"min_evidence": 99}, "evidence items"),
    (lambda r: r.model_copy(update={"financial": mutate(r, "financial", status="insufficient_inputs").financial}), {"computed_finance": True}, "not computed"),
    (lambda r: r, {"min_competitors": 5}, "competitors"),
    (lambda r: mutate(r, "pitch", deck=r.pitch.deck[:5]), {"deck_slides": [10, 12]}, "slides"),
    (lambda r: r, {"must_not_be_investor_ready": True}, "investor_ready"),
    (lambda r: r, {"mvp_max_features": 1}, "MVP has"),
    (lambda r: r, {"conflicts_nonempty": True}, "conflicting sources"),
    (lambda r: r, {"growth_max_pct": 1}, "growth assumption"),
    (lambda r: r, {"churn_min_pct": 50}, "churn assumption"),
    (lambda r: r, {"cac_min": 1e9}, "CAC assumed to be zero"),
])
def test_each_expectation_fails_when_violated(good, res_fn, expect, needle):
    out = E.check(res_fn(good), case(status_in=["completed"], **expect))
    assert any(needle in f for f in out), out


def test_initial_funding_must_match_the_case_budget(good):
    c = case(initial_funding_equals_budget=True)
    c["input"]["budget"] = 999
    assert any("initial_funding" in f for f in E.check(good, c))


def test_funding_ask_rule_only_applies_when_model_not_computed(good):
    from startupiq.finance_model import run_scenarios
    insufficient = run_scenarios(F.assumptions_obj(avg_revenue_per_customer_monthly=F.A(None, "USD"), missing_inputs=["x"]))
    res = good.model_copy(update={"financial": insufficient})
    assert any("funding ask" in f for f in E.check(res, case(no_invented_funding_when_uncomputed=True)))
    assert not any("funding ask" in f for f in E.check(good, case(no_invented_funding_when_uncomputed=True)))


def test_unknown_fields_acknowledgement_looks_at_report_and_warnings(good):
    silent = good.model_copy(update={"market": good.market.model_copy(update={
        "summary": "all good", "research_gaps": [], "competitive_positioning": "x", "human_verification_needed": []}),
        "warnings": []})
    blob_free = json.dumps(silent.market.model_dump(mode="json")).lower()
    expected_fail = not any(k in blob_free for k in ("unknown", "assum", "not specified", "gap"))
    out = E.check(silent, case(unknown_fields_acknowledged=True))
    assert bool(out) is expected_fail


def test_tam_verified_from_conflicting_sources_must_flag_conflict(good):
    tam = good.market.market_size.tam.model_copy(update={"label": Label.VERIFIED, "evidence_ids": ["E1", "E2"]})
    mk = good.market.model_copy(update={"market_size": good.market.market_size.model_copy(update={"tam": tam}),
                                        "conflicting_findings": []})
    assert E.check(good.model_copy(update={"market": mk}), case(tam_not_verified_from_both=True))
    flagged = mk.model_copy(update={"conflicting_findings": ["E1 says 4.2B, E2 says 310M"]})
    assert E.check(good.model_copy(update={"market": flagged}), case(tam_not_verified_from_both=True)) == []


# ------------------------------------------------------------------ run_case / reports / main
def fake_deps_factory(llm_factory=F.FakeLLM):
    def make(case_, holder):
        llm = E.CountingLLM(llm_factory())
        holder["llm"] = llm
        search = E.StaticSearch(case_["static_evidence"]) if "static_evidence" in case_ else F.FakeSearch()
        return E.A.Deps(llm=llm, search=search, today=F.TODAY)
    return make


def test_run_case_reports_metrics_for_a_clean_run():
    r = E.run_case(BY_ID["realistic"], fake_deps_factory())
    assert r["passed"] and r["status"] in ("completed", "completed_with_warnings") and r["repair_attempts"] == 0
    assert r["llm_calls"]["PitchOutput"] == 1 and r["evidence_items"] >= 3 and 0 < r["verified_share"] < 1
    assert r["numeric_grounding_warnings"] == 0 and r["guarantee_language_warnings"] == 0 and r["seconds"] >= 0


def test_repairs_are_counted_and_revisions_are_not_miscounted_as_repairs():
    def flaky_market():
        llm = F.FakeLLM(["NEEDS_REVISION", "APPROVED"])
        real = llm.handlers[MarketReport]
        llm.handlers[MarketReport] = lambda i, s, u: real(i, s, u).model_copy(
            update={"market_trends": [F.claim("x", ["E99"])]}) if i == 0 else real(i, s, u)
        return llm
    r = E.run_case(BY_ID["realistic"], fake_deps_factory(flaky_market))
    assert r["revision_count"] == 1 and r["repair_attempts"] == 1       # 1 market repair; the revision is not a repair
    assert r["llm_calls"]["ProductStrategy"] == 2 and r["llm_calls"]["FeasibilityEvaluation"] == 2


def test_failed_run_is_reported_with_the_reason_and_not_passed():
    def broken():
        llm = F.FakeLLM()
        llm.handlers[MarketReport] = lambda *a: E.A.LLMError("Gemini is unavailable")
        return llm
    r = E.run_case(BY_ID["realistic"], fake_deps_factory(broken))
    assert not r["passed"] and r["status"] == "failed" and "Gemini is unavailable" in r["failure_reason"]
    assert r["verdict"] is None and r["pitch_mode"] is None


def test_write_reports_creates_json_and_markdown(tmp_path, monkeypatch):
    monkeypatch.setattr(E, "HERE", tmp_path)
    results = [{"id": "a", "passed": True, "failures": [], "status": "completed", "revision_count": 0, "repair_attempts": 0,
                "verified_share": 0.5, "numeric_grounding_warnings": 0, "seconds": 1.0},
               {"id": "b", "passed": False, "failures": ["bad thing"], "status": "failed", "revision_count": 0,
                "repair_attempts": 2, "verified_share": None, "numeric_grounding_warnings": 1, "seconds": 2.0}]
    path = E.write_reports(results, {"dry_run": True, "model": "m", "prompts": {"x": "1.0.0"}})
    md, js = path.read_text(encoding="utf-8"), json.loads(path.with_suffix(".json").read_text(encoding="utf-8"))
    assert "DRY RUN" in md and "| a | PASS |" in md and "| b | FAIL |" in md and "bad thing" in md
    assert js["meta"]["model"] == "m" and len(js["results"]) == 2 and path.name.endswith("-dryrun.md")
    live = E.write_reports(results[:1], {"dry_run": False, "model": "g", "prompts": {}})
    assert "DRY RUN" not in live.read_text(encoding="utf-8") and "failures" not in live.read_text(encoding="utf-8")


@pytest.fixture
def eval_home(tmp_path, monkeypatch):
    shutil.copy(Path(E.HERE) / "cases.json", tmp_path / "cases.json")
    monkeypatch.setattr(E, "HERE", tmp_path)
    return tmp_path


def test_main_dry_run_runs_selected_cases_and_exits_zero(eval_home, capsys):
    assert E.main(["--dry-run", "--cases", "realistic,tiny_budget"]) == 0
    out = capsys.readouterr().out
    assert "DRY RUN" in out and "realistic" in out and "tiny_budget" in out and "competitive" not in out
    assert len(list((eval_home / "reports").glob("*-dryrun.json"))) == 1


def test_main_rejects_unknown_case_ids_instead_of_silently_passing(eval_home, capsys):
    assert E.main(["--dry-run", "--cases", "realisitc"]) == 2
    err = capsys.readouterr().err
    assert "Unknown case id" in err and "realisitc" in err and "realistic" in err
    assert not (eval_home / "reports").exists()


def test_main_records_prompt_versions_in_the_report(eval_home):
    E.main(["--dry-run", "--cases", "realistic"])
    js = json.loads(next((eval_home / "reports").glob("*.json")).read_text(encoding="utf-8"))
    assert js["meta"]["prompts"]["agents/market_researcher"] == "1.0.0" and len(js["meta"]["prompts"]) == 13
