# StartupIQ prompt changelog

Rules
- Every prompt file carries its own header (name, version, purpose, required inputs, expected output, constraints, last updated, changelog). This file is the project-wide index.
- Semantic versions: MAJOR = output schema changed (also change `startupiq/schemas.py`), MINOR = behaviour or rules changed, PATCH = wording only.
- After any change: run `pytest`, then `python -m eval.run_eval` against Gemini and compare the report with the previous one before merging.

| Date | Prompt | Version | Change |
|---|---|---|---|
| 2026-12-10 | system/global_instructions | 1.0.0 | Initial: evidence rules, labels, untrusted-data rule, terminology |
| 2026-12-10 | system/output_standards | 1.0.0 | Initial: strict JSON conventions, null/UNKNOWN rules |
| 2026-12-10 | agents/research_planner | 1.0.0 | Added (not in original brief): plans targeted Tavily queries before research |
| 2026-12-12 | agents/idea_gatekeeper | 1.0.0 | Added: one cheap check before any research; CLEAR / VAGUE / NOT_A_BUSINESS, never stretches personal goals or fiction into a business |
| 2026-12-10 | agents/market_researcher | 1.0.0 | Initial: evidence-id citation, TAM/SAM/SOM methodology, SWOT |
| 2026-12-10 | agents/financial_analyst | 1.0.0 | Initial: assumptions only; Python computes results |
| 2026-12-10 | agents/financial_reviewer | 1.0.0 | Added: interprets computed results; quotes only provided numbers |
| 2026-12-10 | agents/product_strategist | 1.0.0 | Initial: MoSCoW, lean MVP, budget-aware, handles revisions |
| 2026-12-10 | agents/feasibility_evaluator | 1.0.0 | Initial: rubric, verdict rules, stable issue ids |
| 2026-12-12 | agents/pitch_generator | 1.1.0 | Buffer share tied to computed value; customer counts only from computed fields; no guarantee wording |
| 2026-12-10 | orchestrator/orchestration_rules | 1.0.0 | Initial: pipeline, revision and failure policy |
| 2026-12-10 | orchestrator/revision_prompt | 1.0.0 | Initial: feedback to Product Strategist only |
| 2026-12-10 | orchestrator/validation_prompt | 1.0.0 | Initial: repair loop that forbids inventing evidence |

## Known limitations to revisit after real runs
- Prompts are untested against live Gemini output until `eval/run_eval.py` has been run with real keys.
- Numeric grounding only checks figures of 1,000 or more; smaller figures and percentages in prose are not machine-checked.
- Evidence relevance is judged by the model; no relevance scoring of Tavily results yet.
