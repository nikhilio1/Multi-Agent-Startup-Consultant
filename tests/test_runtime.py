import pytest

from startupiq import llm as L
from startupiq import runtime as R
from startupiq.schemas import IdeaGate


class Clock:
    def __init__(self): self.t = 0.0
    def __call__(self): return self.t
    def sleep(self, s): self.t += s


class Inner:
    def __init__(self): self.n = 0
    def generate_structured(self, *a, **k): self.n += 1; return "ok"


def test_key_format_checks_never_echo_the_key():
    k = R.Keys("AIza" + "x" * 30, "tvly-" + "y" * 20)
    assert R.key_problems(k) == []
    bad = R.Keys("secret key with spaces", "nope")
    msgs = " ".join(R.key_problems(bad))
    assert "secret" not in msgs and len(R.key_problems(bad)) == 2
    assert R.key_problems(R.Keys("", "")) == ["Enter your Gemini API key.", "Enter your Tavily API key."]
    assert "AIza" + "x" * 30 not in repr(k)


def test_mask_key():
    assert R.mask_key("AIza1234567890abcdef") == "AIza…def" and R.mask_key("") == ""


def test_make_deps_rejects_bad_keys_without_network():
    with pytest.raises(L.LLMError):
        R.make_deps(R.Keys("", ""))


def test_daily_limit_raises_before_calling_the_model():
    g = L.GuardedLLM(Inner(), rpm=0, rpd=2)
    g.generate_structured("s", "u", IdeaGate); g.generate_structured("s", "u", IdeaGate)
    with pytest.raises(L.QuotaExceeded):
        g.generate_structured("s", "u", IdeaGate)
    assert g.inner.n == 2 and g.remaining_today == 0


def test_per_minute_limit_waits_then_continues():
    c = Clock()
    g = L.GuardedLLM(Inner(), rpm=2, rpd=0, clock=c, sleep=c.sleep)
    for _ in range(3):
        g.generate_structured("s", "u", IdeaGate)
    assert g.inner.n == 3 and c.t >= 60


def test_per_minute_limit_gives_up_if_wait_too_long():
    c = Clock()
    g = L.GuardedLLM(Inner(), rpm=1, rpd=0, max_wait_s=5, clock=c, sleep=c.sleep)
    g.generate_structured("s", "u", IdeaGate)
    with pytest.raises(L.QuotaExceeded):
        g.generate_structured("s", "u", IdeaGate)
