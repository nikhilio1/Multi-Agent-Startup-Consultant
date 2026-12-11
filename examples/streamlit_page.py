"""Minimal Streamlit front end for StartupIQ.  Run from the project root:
    streamlit run examples/streamlit_page.py
Needs GEMINI_API_KEY and TAVILY_API_KEY in the environment (or a .env you export)."""
import sys
from datetime import date
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import streamlit as st

from startupiq.agents import Deps
from startupiq.graph import run_pipeline
from startupiq.llm import GeminiLLM, LLMError
from startupiq.research import TavilySearch

LABELS = {"validate_input": "Checking your input", "research": "Researching the web", "market": "Market Researcher",
          "financial": "Financial Analyst", "product": "Product Strategist", "evaluate": "Feasibility review",
          "pitch": "Pitch Generator"}

st.set_page_config(page_title="StartupIQ", page_icon="🚀", layout="wide")
st.title("🚀 StartupIQ: multi-agent startup consultant")

with st.form("brief"):
    idea = st.text_area("Describe your startup idea *", height=120)
    c1, c2, c3 = st.columns(3)
    name, industry, customers = c1.text_input("Name"), c2.text_input("Industry"), c3.text_input("Target customers")
    d1, d2, d3, d4 = st.columns(4)
    geography = d1.text_input("Geography")
    budget = d2.number_input("Your budget (0 = none stated)", min_value=0.0, value=0.0, step=1000.0)
    currency = d3.text_input("Currency (ISO)", value="USD", max_chars=3)
    team = d4.number_input("Team size (0 = unknown)", min_value=0, value=0, step=1)
    go = st.form_submit_button("Generate plan", type="primary")


def make_deps() -> Deps:
    return Deps(llm=GeminiLLM(), search=TavilySearch(), today=date.today())


def execute(raw, resume=None):
    try:
        deps = make_deps()
    except (LLMError, RuntimeError) as e:
        st.error(str(e))
        return
    with st.status("Your team is working...", expanded=True) as box:
        result, state = run_pipeline(raw, deps, resume_state=resume,
                                     on_step=lambda t: box.write(("✅ " if t["ok"] else "❌ ") + LABELS[t["step"]]))
        box.update(label="Finished" if result.status != "failed" else "Stopped", state="complete" if result.status != "failed" else "error")
    st.session_state.update(result=result, state=state, raw=raw)


if go:
    raw = {"idea": idea, "name": name or None, "industry": industry or None, "target_customers": customers or None,
           "geography": geography or None, "budget": budget or None, "currency": currency or "USD",
           "team_size": int(team) or None}
    execute(raw)

res = st.session_state.get("result")
if res:
    if res.status == "failed":
        st.error(res.failure)
        if st.button("Resume from the failed step"):
            execute(st.session_state["raw"], resume=st.session_state["state"])
            st.rerun()
    for w in res.warnings:
        st.warning(w)
    if res.pitch:
        st.header("Executive summary")
        st.write(res.pitch.executive_summary.replace("$", r"\$"))
        for sec in res.pitch.plan_sections:
            with st.expander(sec.title):
                st.write(sec.content.replace("$", r"\$"))
        st.header("Pitch deck")
        for s in res.pitch.deck:
            with st.expander(f"{s.number}. {s.title}"):
                st.markdown("\n".join(f"- {b}" for b in s.bullets).replace("$", r"\$"))
                st.caption(s.speaker_notes)
    if res.human_verification_needed:
        st.header("Please verify before acting")
        st.markdown("\n".join(f"- {x}" for x in res.human_verification_needed))
    if res.evidence:
        with st.expander("Sources"):
            for e in res.evidence:
                st.markdown(f"**{e.id}** [{e.title}]({e.url}) {e.published_date or ''}")
