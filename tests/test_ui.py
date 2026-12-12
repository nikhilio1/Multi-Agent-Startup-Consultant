"""UI tests with Streamlit AppTest and the scripted fakes (no network, no keys)."""
import pytest
from pathlib import Path

from streamlit.testing.v1 import AppTest

from startupiq import runtime
from startupiq.ui import components as C
from tests import fixtures as F

GOOD_G, GOOD_T = "AIza" + "x" * 30, "tvly-" + "y" * 20


@pytest.fixture
def fake_runtime(monkeypatch):
    holder = {}

    def make(keys, model=None, rpm=10, rpd=250):
        holder["keys"], holder["model"] = keys, model
        return F.deps()
    monkeypatch.setattr(runtime, "make_deps", make)
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("TAVILY_API_KEY", raising=False)
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
    return holder


def app():
    at = AppTest.from_file(str(Path(__file__).resolve().parent.parent / "examples" / "streamlit_page.py"), default_timeout=30)
    at.run()
    return at


def fill(at, idea, keys=True):
    if keys:
        at.sidebar.text_input(key="gemini_key").set_value(GOOD_G)
        at.sidebar.text_input(key="tavily_key").set_value(GOOD_T)
    at.text_area[0].set_value(idea)
    [b for b in at.button if b.label == "Analyse my idea"][0].click()
    at.run()
    return at


def test_page_loads_with_key_slot_and_password_fields(fake_runtime):
    at = app()
    assert not at.exception
    keys = {t.key: t for t in at.sidebar.text_input}
    assert keys["gemini_key"].proto.type == 1 and keys["tavily_key"].proto.type == 1   # 1 = password


def test_running_without_keys_asks_for_them_and_calls_nothing(fake_runtime):
    at = app()
    fill(at, F.IDEA, keys=False)
    assert any("Enter your Gemini API key" in e.value for e in at.error) and "keys" not in fake_runtime


def test_user_keys_reach_the_runtime_and_never_appear_on_the_page(fake_runtime):
    at = fill(app(), F.IDEA)
    assert fake_runtime["keys"].gemini == GOOD_G and fake_runtime["keys"].tavily == GOOD_T
    page = " ".join(str(m.value) for m in at.markdown) + " ".join(str(e.value) for e in list(at.error) + list(at.warning))
    assert GOOD_G not in page and GOOD_T not in page


def test_good_idea_shows_tabs_and_one_executive_summary(fake_runtime):
    at = fill(app(), F.IDEA)
    assert not at.exception and len(at.tabs) == 7
    summaries = [h for h in at.subheader if h.value.strip().lower() == "executive summary"]
    assert summaries == []                       # the summary is shown once, as text, not repeated as a section


def test_superhero_idea_shows_stop_card_and_no_results(fake_runtime):
    at = fill(app(), "Adam wants to become a superhero, help me with it")
    assert not at.exception and not at.tabs
    page = " ".join(str(m.value) for m in at.markdown)
    assert "not ready to analyse" in page and "personal goal" in page and "Answer these" in page


def test_failed_run_offers_resume(fake_runtime, monkeypatch):
    def make(keys, model=None, rpm=10, rpd=250):
        return F.deps(search=F.FakeSearch(fail=True))
    monkeypatch.setattr(runtime, "make_deps", make)
    at = fill(app(), F.IDEA)
    assert any(b.label == "Resume from the failed step" for b in at.button)
    assert "The run stopped before it finished" in " ".join(str(m.value) for m in at.markdown)


# ------------------------------------------------------------------ components escape everything
def test_components_escape_model_text():
    evil = '<script>alert(1)</script>"><img src=x onerror=1>'
    html = C.stop_card(evil, [evil]) + C.fail_card(evil) + C.card(evil, "") + C.kpi(evil, evil)
    assert "<script>" not in html and "<img" not in html and "&lt;script&gt;" in html


def test_source_row_escapes_and_blocks_javascript_urls():
    from startupiq.schemas import EvidenceItem
    ev = EvidenceItem(id="E1", url="javascript:alert(1)", title="<b>x</b>", snippet="s")
    html = C.source_row(ev)
    assert 'href="#"' in html and "<b>x" not in html
