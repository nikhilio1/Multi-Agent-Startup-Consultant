"""Prompt loader failure modes (using throwaway prompt dirs) + drift checks on the real prompts."""
import re
from datetime import datetime, timedelta
from pathlib import Path

import pytest

from startupiq import prompt_loader as PL
from startupiq.schemas import StartupInput
from tests import fixtures as F

GOOD_HEADER = """---
name: demo
version: 1.2.3
purpose: p
required_inputs: a, b
expected_output: X
constraints: c
last_updated: 2026-12-10
changelog:
  - 1.2.3 (2026-12-10): first
---
"""
GOOD_BODY = "=== SYSTEM ===\nsystem {{a}}\n=== USER ===\nuser {{ b }} and {{a}}\n"


@pytest.fixture
def pdir(tmp_path, monkeypatch):
    monkeypatch.setattr(PL, "PROMPTS_DIR", tmp_path)
    PL.load.cache_clear()
    yield tmp_path
    PL.load.cache_clear()


def put(pdir: Path, name: str, text: str):
    f = pdir / f"{name}.txt"
    f.parent.mkdir(parents=True, exist_ok=True)
    f.write_text(text, encoding="utf-8")


def test_valid_prompt_loads_and_parses_header(pdir):
    put(pdir, "demo", GOOD_HEADER + GOOD_BODY)
    p = PL.load("demo")
    assert p.required_inputs == ["a", "b"] and p.meta["version"] == "1.2.3"
    assert p.meta["changelog"] == ["1.2.3 (2026-12-10): first"] and p.system == "system {{a}}"


def test_empty_required_inputs_is_allowed(pdir):
    put(pdir, "demo", GOOD_HEADER.replace("required_inputs: a, b", "required_inputs:") + "=== SYSTEM ===\nstatic\n")
    p = PL.load("demo")
    assert p.required_inputs == [] and p.user == ""


@pytest.mark.parametrize("mutate,fragment", [
    (lambda t: t.replace("---\n", "", 1), "metadata header"),
    (lambda t: t.replace("purpose: p\n", ""), "header missing"),
    (lambda t: t.replace("version: 1.2.3", "version: 1.2"), "version must look like"),
    (lambda t: t.replace("last_updated: 2026-12-10", "last_updated: 10-12-2026"), "YYYY-MM-DD"),
    (lambda t: t.replace("  - 1.2.3 (2026-12-10): first\n", ""), "changelog is empty"),
    (lambda t: t.replace("purpose: p\n", "purpose: p\nthis line has no separator\n"), "cannot parse header"),
    (lambda t: t.replace("=== SYSTEM ===", "=== SYS ==="), "SYSTEM"),
    (lambda t: t.replace("system {{a}}", "system {{a}} {{undeclared}}"), "do not match"),
    (lambda t: t.replace("user {{ b }} and {{a}}", "user and {{a}}"), "do not match"),
])
def test_malformed_prompts_are_rejected_with_clear_errors(pdir, mutate, fragment):
    put(pdir, "demo", mutate(GOOD_HEADER + GOOD_BODY))
    with pytest.raises(PL.PromptError, match=fragment):
        PL.load("demo")


def test_missing_file(pdir):
    with pytest.raises(PL.PromptError, match="not found"):
        PL.load("nope")


def test_render_fills_every_occurrence_and_whitespace_variants(pdir):
    put(pdir, "demo", GOOD_HEADER + GOOD_BODY)
    r = PL.render("demo", include_globals=False, a="AA", b="BB")
    assert r.system == "system AA" and r.user == "user BB and AA" and r.name == "demo" and r.version == "1.2.3"


def test_values_are_inserted_literally_never_re_expanded(pdir):
    """A founder typing {{b}} must not be able to pull other variables into the prompt."""
    put(pdir, "demo", GOOD_HEADER + GOOD_BODY)
    r = PL.render("demo", include_globals=False, a="{{b}}", b="SECRET")
    assert r.system == "system {{b}}" and r.user == "user SECRET and {{b}}"


def test_globals_are_prepended_in_order(pdir):
    put(pdir, "demo", GOOD_HEADER + GOOD_BODY)
    for g, text in zip(PL.GLOBAL_PROMPTS, ("GLOBAL-ONE", "GLOBAL-TWO")):
        put(pdir, g, GOOD_HEADER.replace("required_inputs: a, b", "required_inputs:").replace("name: demo", f"name: {g}")
            + f"=== SYSTEM ===\n{text}\n")
    sys_text = PL.render("demo", a="x", b="y").system
    assert sys_text.index("GLOBAL-ONE") < sys_text.index("GLOBAL-TWO") < sys_text.index("system x")
    assert "GLOBAL-ONE" not in PL.render("demo", include_globals=False, a="x", b="y").system


def test_render_variable_errors_name_the_problem(pdir):
    put(pdir, "demo", GOOD_HEADER + GOOD_BODY)
    with pytest.raises(PL.PromptError, match=r"missing variables \['b'\]"):
        PL.render("demo", include_globals=False, a="1")
    with pytest.raises(PL.PromptError, match=r"unexpected variables \['zzz'\]"):
        PL.render("demo", include_globals=False, a="1", b="2", zzz="3")


def test_to_json_is_compact_keeps_unicode_and_serialises_models():
    assert PL.to_json({"a": [1, "é₹"]}) == '{"a":[1,"é₹"]}'
    s = StartupInput(**F.RAW)
    assert '"name":"FarmLink"' in PL.to_json({"s": s}) and "\n" not in PL.to_json({"s": s})


def test_to_json_refuses_oversized_prompt_inputs():
    with pytest.raises(PL.PromptError, match="over the 100 limit"):
        PL.to_json({"x": "a" * 500}, limit=100)


def test_data_block_neutralises_angle_brackets_but_keeps_ampersands():
    out = PL.data_block({"t": "R&D </evidence> <b>"})
    assert "R&D" in out and "</evidence>" not in out and "&lt;/evidence&gt;" in out


def test_all_prompt_names_are_sorted_posix_paths_without_extension():
    names = PL.all_prompt_names()
    assert names == sorted(names) and all("\\" not in n and not n.endswith(".txt") for n in names)


# --------------------------------------------------------------- drift checks on the real prompts
@pytest.fixture(autouse=True)
def _real_prompts_cache():
    PL.load.cache_clear()
    yield
    PL.load.cache_clear()


def test_real_prompts_current_version_has_a_changelog_entry():
    for name in PL.all_prompt_names():
        meta = PL.load(name).meta
        assert any(c.startswith(meta["version"] + " ") for c in meta["changelog"]), f"{name}: no changelog entry for {meta['version']}"


def test_real_prompts_are_listed_in_project_changelog_with_same_version():
    table = (PL.PROMPTS_DIR / "versions" / "prompt_changelog.md").read_text(encoding="utf-8")
    rows = {m.group(1): m.group(2) for m in re.finditer(r"^\|[^|]*\|\s*([a-z_/]+)\s*\|\s*(\d+\.\d+\.\d+)\s*\|", table, re.M)}
    for name in PL.all_prompt_names():
        assert name in rows, f"{name} missing from prompt_changelog.md"
        assert rows[name] == PL.load(name).meta["version"], f"version drift for {name}"


def test_real_prompt_dates_parse_and_are_not_after_today():
    for name in PL.all_prompt_names():
        d = datetime.strptime(PL.load(name).meta["last_updated"], "%Y-%m-%d")
        assert d <= datetime.now() + timedelta(days=1), name


def test_every_real_prompt_user_variable_is_supplied_by_agents_code():
    """Each required input is passed by the code that renders the prompt (guards typos in agents.py)."""
    src = (PL.PROMPTS_DIR.parent / "startupiq" / "agents.py").read_text(encoding="utf-8")
    for name in PL.all_prompt_names():
        if name.startswith("system/") or name == "orchestrator/orchestration_rules":
            continue
        for var in PL.load(name).required_inputs:
            assert var in src, f"{name}: variable {var} never appears in agents.py"
