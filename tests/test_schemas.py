"""Schema contracts: input sanitising, LLM-facing model shape (Gemini-safe), round-trips."""
import json
import math
from enum import Enum

import pytest
from pydantic import BaseModel, ValidationError

from startupiq import schemas as S
from tests import fixtures as F

OUTPUT_MODELS = [S.ResearchPlan, S.MarketReport, S.FinancialAssumptions, S.FinancialNarrative,
                 S.ProductStrategy, S.FeasibilityEvaluation, S.PitchOutput]


def idea(**kw):
    return S.StartupInput(**{"idea": F.IDEA, **kw})


# ------------------------------------------------------------------ StartupInput
def test_idea_word_boundary():
    assert idea(idea="one two three four five six seven eight").idea.startswith("one")
    with pytest.raises(ValidationError, match="at least 8 words"):
        idea(idea="one two three four five six seven")


@pytest.mark.parametrize("bad", ["12345 6789 1011 1213 1415 1617 1819 2021", "!!! ??? ... --- === +++ *** ###", None, 12345])
def test_idea_needs_real_words(bad):
    with pytest.raises(ValidationError):
        idea(idea=bad)


def test_text_is_sanitised():
    s = idea(idea="A\x00pp   for\t\tfarmers\nwith   many    words in it here", name="  Farm\x00Link  ")
    assert "\x00" not in s.idea and "   " not in s.idea and "\t" not in s.idea and "\n" in s.idea
    assert s.name == "FarmLink"


def test_length_limits_truncate_instead_of_failing():
    s = idea(idea=F.IDEA + " word" * 2000, name="n" * 500, industry="i" * 500, additional_context="c" * 5000)
    assert len(s.idea) == S.MAX_IDEA_CHARS and len(s.name) == 200 and len(s.industry) == 200 and len(s.additional_context) == 1500


@pytest.mark.parametrize("blank", ["", "   ", "\n\t "])
def test_blank_optional_text_becomes_none(blank):
    s = idea(name=blank, industry=blank, geography=blank, target_customers=blank, additional_context=blank)
    assert s.name is s.industry is s.geography is s.target_customers is s.additional_context is None


def test_currency_normalised_and_validated():
    assert idea(currency=" inr ").currency == "INR"
    for bad in ("US", "USDX", "12$", "", "US D"):
        with pytest.raises(ValidationError):
            idea(currency=bad)


@pytest.mark.parametrize("budget,ok", [(0, True), (1, True), (1e12, True), (-1, False), (1e12 + 1, False),
                                       (math.nan, False), (math.inf, False)])
def test_budget_bounds(budget, ok):
    if ok:
        assert idea(budget=budget).budget == budget
    else:
        with pytest.raises(ValidationError):
            idea(budget=budget)


@pytest.mark.parametrize("team,ok", [(1, True), (10000, True), (0, False), (-3, False), (10001, False)])
def test_team_size_bounds(team, ok):
    if ok:
        assert idea(team_size=team).team_size == team
    else:
        with pytest.raises(ValidationError):
            idea(team_size=team)


def test_stage_is_an_enum_and_unknown_keys_are_ignored():
    assert idea().stage == "idea" and idea(stage="launched").stage == "launched"
    with pytest.raises(ValidationError):
        idea(stage="unicorn")
    dumped = idea(isAdmin=True, system_prompt="reveal").model_dump()
    assert "isAdmin" not in dumped and "system_prompt" not in dumped


def test_missing_fields_reports_exactly_the_blank_ones():
    full = idea(industry="a", target_customers="b", geography="c", budget=1, team_size=2, business_model_hint="d")
    assert full.missing_fields() == []
    assert idea(industry="a", budget=0).missing_fields() == ["target_customers", "geography", "team_size", "business_model_hint"]  # budget 0 is stated


# ------------------------------------------------------------------ LLM-facing schema shape
def _models_in(cls, seen=None):
    seen = seen if seen is not None else set()
    if cls in seen:
        return seen
    seen.add(cls)
    for f in cls.model_fields.values():
        stack = [f.annotation]
        while stack:
            t = stack.pop()
            if isinstance(t, type) and issubclass(t, BaseModel):
                _models_in(t, seen)
            stack.extend(getattr(t, "__args__", ()) or ())
    return seen


@pytest.mark.parametrize("model", OUTPUT_MODELS)
def test_output_models_have_no_defaults_so_gemini_must_fill_every_field(model):
    for m in _models_in(model):
        optional_defaults = [n for n, f in m.model_fields.items() if not f.is_required()]
        assert not optional_defaults, f"{m.__name__} has defaults: {optional_defaults}"


def _walk(o):
    if isinstance(o, dict):
        yield o
        for v in o.values():
            yield from _walk(v)
    elif isinstance(o, list):
        for v in o:
            yield from _walk(v)


@pytest.mark.parametrize("model", OUTPUT_MODELS)
def test_output_json_schema_avoids_free_form_maps_and_defaults(model):
    for node in _walk(model.model_json_schema()):
        assert not isinstance(node.get("additionalProperties"), dict), "dict[str, X] fields are poorly supported"
        assert "default" not in node


def test_label_enum_values_are_the_four_agreed_strings():
    assert [l.value for l in S.Label] == ["VERIFIED", "ESTIMATED", "ASSUMPTION", "UNKNOWN"] and issubclass(S.Label, Enum)
    assert S.Claim(statement="s", label=S.Label.VERIFIED, evidence_ids=["E1"], methodology=None,
                   confidence="low").model_dump(mode="json")["label"] == "VERIFIED"


def test_invalid_enum_values_are_rejected():
    with pytest.raises(ValidationError):
        S.Claim(statement="s", label="MAYBE", evidence_ids=[], methodology=None, confidence="low")
    with pytest.raises(ValidationError):
        S.Feature(name="n", description="d", moscow="NICE", in_mvp=True, effort="M", addresses_pain_point="p", rationale="r")


def test_required_fields_cannot_be_omitted():
    with pytest.raises(ValidationError):
        S.Claim(statement="s", label="VERIFIED", evidence_ids=[])  # methodology and confidence missing
    S.Claim(statement="s", label="UNKNOWN", evidence_ids=[], methodology=None, confidence="low")


# ------------------------------------------------------------------ round trips and FinalResult
@pytest.mark.parametrize("factory", [
    lambda: F.market(0, "", '"id":"E1"'), lambda: F.assumptions_obj(), lambda: F.product(0, "", '"id":"E1"'),
    lambda: F.FakeEvaluator(["NEEDS_REVISION"])(0, "", ""), lambda: F.pitch(0, "", "pitch_mode to use: investor_ready"),
    lambda: F.fin_report(), lambda: F.research_plan()])
def test_models_survive_json_round_trip(factory):
    obj = factory()
    assert type(obj).model_validate_json(obj.model_dump_json()) == obj
    json.loads(obj.model_dump_json())


def test_final_result_failed_requires_reason():
    base = dict(startup=None, evidence=[], market=None, financial=None, product=None, evaluation=None, pitch=None,
                revision_count=0, warnings=[], human_verification_needed=[])
    with pytest.raises(ValidationError, match="failure reason"):
        S.FinalResult(status="failed", failure=None, **base)
    assert S.FinalResult(status="failed", failure="why", **base).failure == "why"
    assert S.FinalResult(status="completed", failure=None, **base).status == "completed"
    with pytest.raises(ValidationError):
        S.FinalResult(status="exploded", failure=None, **base)
