"""Five demo tests for the review. Run with:  python -m pytest tests/demo_review.py -v
Tests 1-3 are expected to PASS. Tests 4-5 are expected to FAIL on purpose: they assert the opposite
of what the app guarantees, so the failure message shows the guard doing its job."""
from startupiq import gates, validators as V
from startupiq.graph import run_pipeline
from startupiq.render import dedupe_items
from tests import fixtures as F


def test_1_superhero_idea_is_stopped_with_zero_api_calls():                      # PASS
    llm, search = F.FakeLLM(), F.FakeSearch()
    res, _ = run_pipeline({"idea": "Adam wants to become a superhero, help me with it"},
                          F.deps(llm=llm, search=search))
    assert res.status == "stopped" and llm.calls == [] and search.queries == []


def test_2_real_idea_passes_the_gate_and_completes():                           # PASS
    res, _ = run_pipeline(F.RAW, F.deps())
    assert res.status == "completed" and res.pitch is not None


def test_3_repeated_verify_items_are_collapsed():                               # PASS
    items = ["Validate willingness to pay $140/month", "Validate customer willingness to pay 140.0 USD per month",
             "Obtain binding vendor quotes ($25,000 budget)", "Obtain binding vendor quotes (25000.0 USD)"]
    assert len(dedupe_items(items)) == 2


def test_4_DEMO_FAIL_superhero_idea_is_accepted():                              # FAIL on purpose
    assert gates.rule_check("A man wants to be a superhero, help him be.").verdict == gates.OK


def test_5_DEMO_FAIL_we_guarantee_wording_is_allowed():                         # FAIL on purpose
    assert V.find_guarantees("We guarantee a 10x return on every order.") == []
