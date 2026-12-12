# StartupIQ prompt system

Versioned prompts, schemas, validators, and a LangGraph orchestrator for the four-agent startup consultant (Gemini + Tavily + Pydantic + Streamlit).

## Where things go
| Path | What it is |
|---|---|
| `prompts/system/` | Rules prepended to every agent (`global_instructions`, `output_standards`) |
| `prompts/agents/` | One file per agent: `research_planner`, `market_researcher`, `financial_analyst`, `financial_reviewer`, `product_strategist`, `feasibility_evaluator`, `pitch_generator` |
| `prompts/orchestrator/` | `orchestration_rules`, `revision_prompt` (feedback to Product Strategist), `validation_prompt` (repair loop) |
| `prompts/versions/prompt_changelog.md` | Project-wide change log |
| `startupiq/schemas.py` | Pydantic output model for every agent (the prompts name these fields) |
| `startupiq/prompt_loader.py` | Loads/renders prompts; rejects missing or extra variables; escapes untrusted text |
| `startupiq/validators.py` | Code checks that catch hallucinations (see below) |
| `startupiq/finance_model.py` | Deterministic financial engine (the LLM never does arithmetic) |
| `startupiq/research.py`, `llm.py` | Tavily and Gemini wrappers |
| `startupiq/agents.py`, `graph.py` | Agent steps with repair loop; LangGraph pipeline |
| `eval/` | Six scenario cases + harness |
| `examples/streamlit_page.py` | Minimal UI calling `run_pipeline` |

## Run it
```
pip install -r requirements.txt
cp .env.example .env        # fill in keys, then export them
pytest                       # 402 tests, no keys needed (~3 s)
python -m eval.run_eval --dry-run          # harness wiring only
python -m eval.run_eval                    # LIVE evaluation (needs keys)
streamlit run examples/streamlit_page.py
```
Call it from your own code:
```python
from datetime import date
from startupiq.agents import Deps
from startupiq.graph import run_pipeline
from startupiq.llm import GeminiLLM
from startupiq.research import TavilySearch
result, state = run_pipeline({"idea": "..."}, Deps(GeminiLLM(), TavilySearch(), date.today()))
# if result.status == "failed": run_pipeline(raw, deps, resume_state=state) skips finished steps
```

## How hallucinations are controlled (beyond the prompt wording)
1. **Evidence ids, not URLs.** Agents cite `E1..En`; code attaches the URL and date. Any id not in the pack is a blocking error.
2. **Label rules enforced in code.** VERIFIED needs evidence; ESTIMATED needs a methodology; a null value must be UNKNOWN; SAM <= TAM; one currency.
3. **Python does the maths.** The Financial Analyst only proposes labelled drivers; `finance_model.py` computes three scenarios; a second pass only interprets. Unknown drivers yield "insufficient_inputs", never made-up results.
4. **Numeric grounding.** Figures of 1,000+ in the narrative, product or pitch must match a computed or sourced number (5% tolerance).
5. **Repair loop.** One retry with the exact findings and a rule forbidding invented evidence; then the step fails. Failed steps are never replaced with invented content.
6. **Revision cap = 2**, counted in state by code. Feedback goes to the Product Strategist only. Unresolved issues are disclosed in a "conditional" pitch.

## Limits you should know
- **Nothing here has run against live Gemini or Tavily.** Tests use scripted fakes. Run `python -m eval.run_eval`, read the report, and tune the prompts from real results.
- `GEMINI_MODEL` defaults to `gemini-2.5-flash`; confirm the current model name in Google's docs.
- Numeric grounding ignores figures under 1,000 and percentages; relevance of search results is judged by the model, not scored.

## Tests
`pytest` runs everything offline using scripted fakes (`tests/fixtures.py`): a fake Gemini that returns valid agent output and a fake Tavily. Install `requirements-dev.txt` for coverage (`pytest --cov=startupiq --cov=eval --cov-report=term-missing`, currently 99%).

| File | What it protects |
|---|---|
| `test_prompts.py` | Prompt structure (A-J sections), metadata, placeholders, prompt-to-schema field drift, injection escaping |
| `test_loader_edge.py` | Malformed prompt files, literal variable insertion, changelog/version drift guards |
| `test_schemas.py` | Input sanitising and bounds, Gemini-safe output schemas (no defaults, no free-form maps), JSON round trips |
| `test_finance_properties.py` | Accounting identities, monotonicity and "the recommended raise really prevents running out of cash" on seeded random inputs, plausibility-flag boundaries |
| `test_finance_and_validators.py`, `test_validators_branches.py` | Every validator rule (evidence ids, labels, number grounding incl. Indian digit grouping, MoSCoW, verdict rules, pitch rules, guarantee language) |
| `test_agents_runner.py` | Validate -> repair -> fail logic, resume-safe step functions, prompt contents per agent |
| `test_llm.py`, `test_research.py` | Gemini retries/error mapping with no provider detail leaks; Tavily wrapper, URL hygiene, dedupe, failure tolerance |
| `test_graph.py`, `test_graph_more.py` | Pipeline order, revision cap, resume after a failure at every step, final-status logic, isolation |
| `test_eval_harness.py` | The six scenario definitions and the pass/fail logic of `eval/run_eval.py` |

Tests were also checked by deliberately breaking the code (revision cap, resume guards, label checks, tax/churn/CAC/raise formulas) and confirming a test fails each time.

## What changed in this version
- **Idea gate.** Input is checked in three cheap stages before any agent runs: format, free rules (`startupiq/gates.py`), then one small Gemini call (`agents/idea_gatekeeper`). Personal goals, fiction, jokes and random text stop with zero API calls ("Adam wants to become a superhero" now stops immediately). Vague ideas stop with questions to answer.
- **Evidence gate.** After the web search, the run stops if fewer than 2 sources match the idea, and shows only the sources found. Video, social and people-lookup pages are dropped.
- **Your own API keys.** Enter the Gemini and Tavily keys in the sidebar. They stay in the browser session only: never written to disk or logs, and sent only to Google and Tavily. Environment variables are a fallback. A call limit (per minute and per day) protects your quota.
- **Stricter checks.** Any "guarantee" wording is an error; VERIFIED figures must appear in the cited source; the buffer share in use of funds must equal the computed 16.67%; the "please verify" list is de-duplicated and capped at 10.
- **Currency.** Choose "Auto (from geography)" to get INR for India with lakh/crore formatting.
- **New UI.** `startupiq/ui/` (theme, components, app). Launch command is unchanged:
  `python -m streamlit run examples/streamlit_page.py`. Install plotly: `pip install -r requirements.txt`.
