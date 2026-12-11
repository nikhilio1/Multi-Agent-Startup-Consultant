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
pytest                       # 85 tests, no keys needed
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
