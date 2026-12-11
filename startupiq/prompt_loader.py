"""Loads versioned prompt files from prompts/ and renders them safely.

File format (see prompts/versions/prompt_changelog.md):

    ---
    name: market_researcher
    version: 1.0.0
    purpose: one line
    required_inputs: a, b, c
    expected_output: MarketReport
    constraints: one line
    last_updated: 2026-12-10
    changelog:
      - 1.0.0 (2026-12-10): Initial version
    ---
    === SYSTEM ===
    ... static instructions (role, rules, output format, validation, error handling) ...
    === USER ===
    ... per-run context and task, with {{placeholders}} ...

The SYSTEM part is kept static so Gemini can cache it as a stable prefix; everything that
changes per run belongs in the USER part.
"""
import json
import re
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, List

PROMPTS_DIR = Path(__file__).resolve().parent.parent / "prompts"
PLACEHOLDER = re.compile(r"\{\{\s*([a-zA-Z_][a-zA-Z0-9_]*)\s*\}\}")
REQUIRED_META = ["name", "version", "purpose", "required_inputs", "expected_output",
                 "constraints", "last_updated", "changelog"]
GLOBAL_PROMPTS = ["system/global_instructions", "system/output_standards"]


class PromptError(Exception):
    pass


@dataclass(frozen=True)
class PromptFile:
    path: str
    meta: Dict[str, Any]
    system: str
    user: str

    @property
    def required_inputs(self) -> List[str]:
        return self.meta["required_inputs"]


@dataclass(frozen=True)
class RenderedPrompt:
    name: str
    version: str
    system: str
    user: str


def _parse_header(raw: str, where: str):
    m = re.match(r"\A---\n(.*?)\n---\n(.*)\Z", raw, re.S)
    if not m:
        raise PromptError(f"{where}: missing '---' metadata header")
    meta: Dict[str, Any] = {}
    key = None
    for line in m.group(1).splitlines():
        if line.startswith("  - ") and key == "changelog":
            meta["changelog"].append(line[4:].strip())
        elif ":" in line and not line.startswith(" "):
            key, _, val = line.partition(":")
            key, val = key.strip(), val.strip()
            meta[key] = [] if key == "changelog" else val
        elif line.strip():
            raise PromptError(f"{where}: cannot parse header line {line!r}")
    missing = [k for k in REQUIRED_META if k not in meta]
    if missing:
        raise PromptError(f"{where}: header missing {missing}")
    meta["required_inputs"] = [s.strip() for s in meta["required_inputs"].split(",") if s.strip()]
    if not meta["changelog"]:
        raise PromptError(f"{where}: changelog is empty")
    if not re.fullmatch(r"\d+\.\d+\.\d+", meta["version"]):
        raise PromptError(f"{where}: version must look like 1.2.3")
    if not re.fullmatch(r"\d{4}-\d{2}-\d{2}", meta["last_updated"]):
        raise PromptError(f"{where}: last_updated must be YYYY-MM-DD")
    return meta, m.group(2)


def _split_sections(body: str, where: str):
    if "=== SYSTEM ===" not in body:
        raise PromptError(f"{where}: missing '=== SYSTEM ===' marker")
    after = body.split("=== SYSTEM ===", 1)[1]
    if "=== USER ===" in after:
        system, user = after.split("=== USER ===", 1)
    else:
        system, user = after, ""
    return system.strip(), user.strip()


@lru_cache(maxsize=None)
def load(name: str) -> PromptFile:
    path = PROMPTS_DIR / f"{name}.txt"
    if not path.exists():
        raise PromptError(f"Prompt file not found: {path}")
    meta, body = _parse_header(path.read_text(encoding="utf-8"), name)
    system, user = _split_sections(body, name)
    used = set(PLACEHOLDER.findall(system + "\n" + user))
    declared = set(meta["required_inputs"])
    if used != declared:
        raise PromptError(f"{name}: placeholders {sorted(used)} do not match required_inputs "
                          f"{sorted(declared)}")
    return PromptFile(name, meta, system, user)


def all_prompt_names() -> List[str]:
    return sorted(str(p.relative_to(PROMPTS_DIR).with_suffix("")).replace("\\", "/")
                  for p in PROMPTS_DIR.rglob("*.txt"))


def untrusted(text: Any) -> str:
    """Neutralise angle brackets so user text cannot close or forge our <...> data tags."""
    return str(text).replace("<", "&lt;").replace(">", "&gt;")


def data_block(obj: Any, limit: int = 60000) -> str:
    """JSON for a prompt data section, with angle brackets neutralised."""
    return untrusted(to_json(obj, limit))


def to_json(obj: Any, limit: int = 60000) -> str:
    """Compact JSON for prompt injection. Accepts pydantic models, lists of them, or plain data."""
    def conv(o):
        if hasattr(o, "model_dump"):
            return o.model_dump(mode="json")
        if isinstance(o, (list, tuple)):
            return [conv(x) for x in o]
        if isinstance(o, dict):
            return {k: conv(v) for k, v in o.items()}
        return o
    text = json.dumps(conv(obj), ensure_ascii=False, separators=(",", ":"))
    if len(text) > limit:
        raise PromptError(f"Prompt input is {len(text)} chars, over the {limit} limit; "
                          "reduce evidence or upstream output before rendering.")
    return text


def render(name: str, include_globals: bool = True, **variables: Any) -> RenderedPrompt:
    """Render a prompt. Raises PromptError on missing or unexpected variables, so a typo can
    never ship an unfilled '{{placeholder}}' to the model."""
    p = load(name)
    declared = set(p.required_inputs)
    given = set(variables)
    if declared - given:
        raise PromptError(f"{name}: missing variables {sorted(declared - given)}")
    if given - declared:
        raise PromptError(f"{name}: unexpected variables {sorted(given - declared)}")
    values = {k: str(v) for k, v in variables.items()}

    def fill(text: str) -> str:
        return PLACEHOLDER.sub(lambda m: values[m.group(1)], text)

    system_parts = [load(g).system for g in GLOBAL_PROMPTS] if include_globals else []
    system_parts.append(fill(p.system))
    return RenderedPrompt(name, p.meta["version"], "\n\n".join(system_parts), fill(p.user))
