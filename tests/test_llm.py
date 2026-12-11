"""GeminiLLM against a fake google-genai client: retries, error mapping, parsing, no leaks."""
from types import SimpleNamespace

import pytest
from google.genai import errors

from startupiq import llm as L
from startupiq.schemas import ResearchPlan

VALID = ('{"queries":[{"purpose":"competitors","query":"a b"},{"purpose":"market_size","query":"c d"},'
         '{"purpose":"pricing","query":"e f"},{"purpose":"trends","query":"g h"}]}')


class FakeModels:
    def __init__(self, script):
        self.script, self.calls = list(script), []

    def generate_content(self, model, contents, config):
        self.calls.append({"model": model, "contents": contents, "config": config})
        out = self.script.pop(0) if len(self.script) > 1 else self.script[0]
        if isinstance(out, BaseException):
            raise out
        return out


def make(monkeypatch, script, **kw):
    models = FakeModels(script)

    class FakeClient:
        def __init__(self, api_key, http_options):
            self.api_key, self.http_options, self.models = api_key, http_options, models

    monkeypatch.setattr("google.genai.Client", FakeClient)
    monkeypatch.setenv("GEMINI_API_KEY", "test-key")
    return L.GeminiLLM(**kw), models


def resp(text=VALID, parsed=None, finish="STOP"):
    return SimpleNamespace(text=text, parsed=parsed, candidates=[SimpleNamespace(finish_reason=finish)])


def gen(llm):
    return llm.generate_structured("SYS", "USER", ResearchPlan, temperature=0.3, max_output_tokens=123)


def test_api_key_resolution(monkeypatch):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
    with pytest.raises(L.LLMError, match="GEMINI_API_KEY"):
        L.GeminiLLM()
    monkeypatch.setenv("GOOGLE_API_KEY", "fallback")
    monkeypatch.setattr("google.genai.Client", lambda api_key, http_options: SimpleNamespace(api_key=api_key))
    assert L.GeminiLLM().client.api_key == "fallback"


def test_model_selection(monkeypatch):
    monkeypatch.delenv("GEMINI_MODEL", raising=False)
    assert make(monkeypatch, [resp()])[0].model == L.DEFAULT_MODEL
    monkeypatch.setenv("GEMINI_MODEL", "from-env")
    assert make(monkeypatch, [resp()])[0].model == "from-env"
    assert make(monkeypatch, [resp()], model="explicit")[0].model == "explicit"


def test_request_is_configured_for_structured_json(monkeypatch):
    llm, models = make(monkeypatch, [resp()])
    out = gen(llm)
    cfg = models.calls[0]["config"]
    assert isinstance(out, ResearchPlan) and len(out.queries) == 4
    assert cfg.system_instruction == "SYS" and cfg.response_mime_type == "application/json"
    assert cfg.response_schema is ResearchPlan and cfg.temperature == 0.3 and cfg.max_output_tokens == 123
    assert models.calls[0]["contents"] == "USER"


def test_parsed_object_is_preferred_over_text(monkeypatch):
    obj = ResearchPlan.model_validate_json(VALID)
    llm, _ = make(monkeypatch, [resp(text="ignored", parsed=obj)])
    assert gen(llm) is obj


def test_malformed_json_raises_repairable_parse_error(monkeypatch):
    llm, _ = make(monkeypatch, [resp(text='{"queries": [')])
    with pytest.raises(L.OutputParseError) as e:
        gen(llm)
    assert e.value.raw == '{"queries": [' and e.value.details and isinstance(e.value, L.LLMError)


def test_schema_mismatch_details_name_the_field(monkeypatch):
    bad = '{"queries":[{"purpose":"astrology","query":"x"}]}'
    llm, _ = make(monkeypatch, [resp(text=bad)])
    with pytest.raises(L.OutputParseError) as e:
        gen(llm)
    assert "queries.0.purpose" in e.value.details


def test_parse_error_summary_is_truncated():
    from pydantic import ValidationError
    with pytest.raises(ValidationError) as ve:
        ResearchPlan.model_validate({"queries": [{} for _ in range(10)]})
    s = L._short(ve.value)
    assert s.count(";") <= 8 and "and 12 more" in s


@pytest.mark.parametrize("text", ["", None])
def test_empty_answer_reports_finish_reason(monkeypatch, text):
    llm, _ = make(monkeypatch, [resp(text=text, finish="SAFETY")])
    with pytest.raises(L.LLMError, match="SAFETY"):
        gen(llm)


def test_rate_limit_retries_with_backoff_then_succeeds(monkeypatch, no_sleep):
    err = errors.ClientError(429, {"error": {"message": "quota"}}, None)
    llm, models = make(monkeypatch, [err, err, resp()])
    assert isinstance(gen(llm), ResearchPlan)
    assert len(models.calls) == 3 and no_sleep == [2, 4]


def test_rate_limit_exhausted_gives_friendly_error(monkeypatch, no_sleep):
    err = errors.ClientError(429, {"error": {"message": "quota"}}, None)
    llm, models = make(monkeypatch, [err], max_retries=2)
    with pytest.raises(L.LLMError, match="rate limit"):
        gen(llm)
    assert len(models.calls) == 3 and no_sleep == [2, 4]


@pytest.mark.parametrize("code,fragment", [(401, "API key"), (403, "API key"), (404, "GEMINI_MODEL"), (400, "HTTP 400")])
def test_permanent_client_errors_are_not_retried(monkeypatch, no_sleep, code, fragment):
    llm, models = make(monkeypatch, [errors.ClientError(code, {"error": {"message": "x"}}, None)])
    with pytest.raises(L.LLMError, match=fragment):
        gen(llm)
    assert len(models.calls) == 1 and no_sleep == []


def test_server_errors_retry_then_succeed_or_fail(monkeypatch, no_sleep):
    err = errors.ServerError(503, {"error": {"message": "busy"}}, None)
    llm, models = make(monkeypatch, [err, resp()])
    assert isinstance(gen(llm), ResearchPlan) and len(models.calls) == 2
    llm2, models2 = make(monkeypatch, [err], max_retries=1)
    with pytest.raises(L.LLMError, match="unavailable"):
        gen(llm2)
    assert len(models2.calls) == 2


def test_network_errors_retry_with_exponential_backoff(monkeypatch, no_sleep):
    llm, models = make(monkeypatch, [ConnectionError("dns")])
    with pytest.raises(L.LLMError, match="ConnectionError"):
        gen(llm)
    assert len(models.calls) == 4 and no_sleep == [2, 4, 8]


def test_provider_details_never_leak_into_user_messages(monkeypatch, no_sleep):
    secret = "internal-trace-ABC123 key=sk-secret"
    for exc in (errors.ClientError(400, {"error": {"message": secret}}, None),
                errors.ServerError(500, {"error": {"message": secret}}, None), RuntimeError(secret)):
        llm, _ = make(monkeypatch, [exc], max_retries=0)
        with pytest.raises(L.LLMError) as e:
            gen(llm)
        assert secret not in str(e.value) and "sk-secret" not in str(e.value)
