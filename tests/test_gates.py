"""The idea gate: bad input stops early and costs nothing; real ideas pass."""
import pytest

from startupiq import gates as Gt
from startupiq import research as R
from startupiq import validators as V
from startupiq.graph import run_pipeline
from startupiq.llm import LLMError
from startupiq.schemas import *  # noqa
from tests import fixtures as F

SUPERHERO = "Adam wants to become a superhero, help me with it"
SUPERHERO2 = "A man wants to be a superhero, help him be."
BOTTLES = ("A service that collects used PET plastic bottles from schools and recycles them into 3D "
           "printer filament sold to educational labs and makerspaces")


def run(idea, **kw):
    llm = kw.pop("llm", None) or F.FakeLLM()
    search = kw.pop("search", None) or F.FakeSearch()
    res, state = run_pipeline({"idea": idea}, F.deps(llm=llm, search=search, **kw))
    return res, state, llm, search


# ------------------------------------------------------------- permanent regression cases
@pytest.mark.parametrize("idea", [
    SUPERHERO, SUPERHERO2,
    "asdf qwer zxcv hjkl uiop asdf qwer zxcv",                            # random typing
    "money money money money money money money money",                    # repetition
    "knock knock who is there banana banana who is there",                # a joke
    "lorem ipsum dolor sit amet consectetur adipiscing elit",             # placeholder text
    "My dream is to become a wizard and rule the world someday soon",     # fiction
])
def test_non_business_input_stops_with_zero_model_or_search_calls(idea):
    res, state, llm, search = run(idea)
    assert res.status == "stopped" and res.stopped_at == "idea_check"
    assert llm.calls == [] and search.queries == []                       # nothing was spent
    assert res.stop_reason and res.clarifying_questions
    assert res.market is None and res.financial is None and res.pitch is None and res.evidence == []


def test_one_word_input_is_rejected_by_the_format_check():
    res, _, llm, _ = run("superhero")
    assert res.status == "failed" and "Input rejected" in res.failure and llm.calls == []


def test_the_bottle_to_filament_idea_passes_the_rules_and_completes():
    assert Gt.rule_check(BOTTLES).verdict == Gt.OK
    res, _, llm, _ = run(BOTTLES, search=_Relevant())
    assert res.status in ("completed", "completed_with_warnings") and res.pitch is not None


class _Relevant:
    """Search results that talk about the idea (bottles, filament, schools)."""
    queries: list = []

    def search(self, query, max_results):
        self.queries.append(query)
        return [{"url": f"https://example.org/bottles/{i}", "title": "Recycled PET filament for school labs",
                 "content": "Schools collect plastic bottles that are recycled into 3D printer filament "
                            "for educational labs and makerspaces. Market size USD 5 billion.", "score": 1}
                for i in range(max_results)]


# ------------------------------------------------------------- rule details
def test_rules_reject_with_a_reason_and_questions_that_name_what_is_missing():
    r = Gt.rule_check(SUPERHERO)
    assert r.verdict == Gt.REJECT and "personal goal" in r.reason
    assert any("sell" in q or "provide" in q for q in r.questions) and len(r.questions) >= 3


def test_a_personal_ambition_that_also_describes_a_business_is_not_rejected():
    ok = "I want to become a personal trainer and sell online fitness classes to office workers"
    assert Gt.rule_check(ok).verdict == Gt.OK


def test_vague_text_without_offering_or_audience_is_marked_vague_with_questions():
    r = Gt.rule_check("I would like to do something very nice for the world, with feelings and joy")
    assert r.verdict == Gt.VAGUE and len(r.questions) >= 2


def test_non_latin_text_is_passed_to_the_model_not_judged_by_english_rules():
    assert Gt.rule_check("भारत में किसानों को सीधे ग्राहकों से जोड़ने वाला मोबाइल ऐप बनाना").verdict == Gt.OK


def test_form_fields_count_as_business_evidence_for_the_rules():
    r = Gt.rule_check("A thing for people who like things and stuff and more stuff",
                      "online marketplace for crafts")
    assert r.verdict == Gt.OK


# ------------------------------------------------------------- the Gemini gate
def test_model_gate_can_stop_a_text_the_rules_let_through():
    llm = F.FakeLLM()
    llm.handlers[IdeaGate] = lambda *a: IdeaGate(
        verdict="NOT_A_BUSINESS", offering=None, customer=None, problem=None, revenue_logic=None,
        missing_elements=["offering", "customer"], clarifying_questions=["What will you sell?"],
        reason="This is a wish, not a business.")
    res, _, llm, search = run(F.IDEA, llm=llm)
    assert res.status == "stopped" and res.stop_reason == "This is a wish, not a business."
    assert res.idea_gate.verdict == "NOT_A_BUSINESS" and search.queries == [] and llm.n(IdeaGate) == 1


def test_model_gate_vague_verdict_asks_the_founders_questions():
    llm = F.FakeLLM()
    llm.handlers[IdeaGate] = lambda *a: IdeaGate(
        verdict="VAGUE", offering=None, customer=None, problem=None, revenue_logic=None,
        missing_elements=["offering"], clarifying_questions=["What is the product?", "Who is it for?"],
        reason="The offering is unclear.")
    res, *_ = run(F.IDEA, llm=llm)
    assert res.status == "stopped" and res.clarifying_questions == ["What is the product?", "Who is it for?"]


def test_gate_call_failure_is_a_resumable_failure_not_a_pass():
    llm = F.FakeLLM()
    llm.handlers[IdeaGate] = lambda *a: LLMError("quota")
    res, state, llm, search = run(F.IDEA, llm=llm)
    assert res.status == "failed" and "Idea Gatekeeper" in res.failure and search.queries == []


def test_validate_idea_gate_rules():
    s = StartupInput(idea=F.IDEA, target_customers="Independent restaurants")
    mk = lambda **o: IdeaGate(**{**dict(verdict="CLEAR", offering="subscription app connecting farmers with restaurants",
                                         customer="Independent restaurants", problem=None, revenue_logic=None,
                                         missing_elements=[], clarifying_questions=[], reason="ok"), **o})
    assert V.validate_idea_gate(mk(), s) == []
    assert V.errors(V.validate_idea_gate(mk(offering=None), s))
    assert V.errors(V.validate_idea_gate(mk(verdict="VAGUE"), s))
    assert V.errors(V.validate_idea_gate(mk(verdict="NOT_A_BUSINESS", reason=" "), s))
    invented = mk(offering="drone fleet delivering vaccines to hospitals using blockchain payments")
    assert any("not in the founder's text" in f.message for f in V.validate_idea_gate(invented, s))


# ------------------------------------------------------------- evidence gate
def test_unrelated_sources_stop_the_run_and_only_sources_are_returned():
    class Unrelated:
        def search(self, q, n):
            return [{"url": f"https://example.org/x/{i}", "title": "Weather report", "content": "Rain tomorrow in Oslo.",
                     "score": 1} for i in range(n)]
    res, _, llm, _ = run(F.IDEA, search=Unrelated())
    assert res.status == "stopped" and res.stopped_at == "evidence_check" and res.evidence
    assert all(e.relevance == 0 for e in res.evidence) and llm.n(MarketReport) == 0


def test_relevant_sources_pass_and_carry_a_relevance_score():
    res, *_ = run(F.IDEA)
    assert res.status == "completed" and all(e.relevance is not None and 0 <= e.relevance <= 1 for e in res.evidence)
    assert sum(1 for e in res.evidence if e.relevance) >= 2


def test_keywords_ignore_stopwords_and_short_words_and_use_stems():
    assert Gt.keywords("A subscription app that connects local farmers") == ["subs", "conn", "farm"]
    assert Gt.relevance_matches("Farm marketplaces and subscriptions", ["subs", "farm", "rest"]) == 2


def test_weak_sources_are_dropped():
    for url in ["https://www.youtube.com/watch?v=1", "https://youtu.be/abc", "https://contactout.com/x",
                "https://www.linkedin.com/in/someone", "https://uk.linkedin.com/in/someone",
                "https://example.org/contact", "https://example.org/people/jane", "https://x.com/user"]:
        assert R.is_weak_source(url), url
    for url in ["https://example.org/market-report", "https://www.linkedin.com/pulse/some-article",
                "https://box.com/research", "https://www.mckinsey.com/industries/x"]:
        assert not R.is_weak_source(url), url


def test_gather_skips_weak_sources():
    class S:
        def search(self, q, n):
            return [{"url": "https://www.youtube.com/watch?v=1", "title": "t", "content": "c", "score": 1},
                    {"url": "https://example.org/report", "title": "t", "content": "c", "score": 0.5}]
    items, _ = R.gather_evidence(S(), ResearchPlan(queries=[ResearchQuery(purpose="competitors", query="q")]), F.TODAY)
    assert [e.url for e in items] == ["https://example.org/report"]


def test_stopped_result_requires_a_reason():
    with pytest.raises(ValueError):
        FinalResult(status="stopped", startup=None, evidence=[], market=None, financial=None, product=None,
                    evaluation=None, pitch=None, revision_count=0, warnings=[], human_verification_needed=[],
                    failure=None)
