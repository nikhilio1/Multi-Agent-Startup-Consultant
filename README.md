# StartupIQ

A multi-agent AI consultant that turns a startup idea into market research, financial projections, a product strategy, and pitch material.

> **Status:** 🚧 Under active development. See the [roadmap](#roadmap) for what works today.

## What it does

You describe a startup idea (industry, location, target audience, budget). A set of specialised agents then analyse it step by step:

| Agent | Job |
|---|---|
| Market Researcher | Industry, competitors, customer segments, TAM/SAM/SOM, SWOT (with source URLs) |
| Financial Analyst | Costs, revenue, break-even, cash flow, runway, three scenarios |
| Product Strategist | Vision, MVP scope, MoSCoW priorities, roadmap, monetisation |
| Pitch Generator | Business plan and investor pitch built from the other agents' outputs |

A LangGraph orchestrator runs them in order, passes shared state between them, and loops back to the Product Strategist (max 2 revisions) if a feasibility check finds problems.

**Design principle:** the LLM never does the maths. Financial figures come from plain Python functions, and the LLM only explains them. Every claim is tagged `VERIFIED`, `ESTIMATED`, `ASSUMPTION`, or `UNKNOWN`.

## Tech stack

Python 3.11 · Streamlit · LangGraph · Google Gemini · Tavily · Pydantic · SQLite + SQLAlchemy · Plotly · ReportLab · python-pptx · Pytest

## Getting started

```bash
git clone https://github.com/YOUR_USERNAME/StartupIQ.git
cd StartupIQ

python3.11 -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate

pip install -r requirements.txt
cp .env.example .env             # then add your keys
streamlit run app.py
```

Your `.env` needs:

```env
GEMINI_API_KEY=
GEMINI_MODEL=
TAVILY_API_KEY=
DATABASE_URL=sqlite:///startupiq.db
```

Never commit `.env`. It is already in `.gitignore`.

## Project layout

```text
agents/        one module per agent
orchestrator/  LangGraph state, nodes, and workflow
models/        Pydantic schemas for agent outputs
tools/         web search, financial calculator, market sizing
services/      Gemini, PDF, and PPTX services
database/      SQLAlchemy models and repository
ui/            Streamlit pages
prompts/       agent and orchestrator prompts
tests/         pytest suite
exports/       generated PDF / PPTX files (git-ignored)
```

## Roadmap

- [ ] Pydantic schemas for all agent outputs
- [ ] Financial calculator + unit tests
- [ ] Market Researcher with Tavily search
- [ ] Financial Analyst agent
- [ ] Product Strategist agent
- [ ] LangGraph orchestration with revision loop
- [ ] Pitch Generator
- [ ] Streamlit UI
- [ ] PDF and PPTX export
- [ ] Project history in SQLite

*Tick these off as you build them.*

## Testing

```bash
pytest -v
```

## Limitations

Outputs are decision-support, not predictions of startup success. Projections depend on the inputs and assumptions you give, and important claims should be verified by a human.

## License

To be decided.