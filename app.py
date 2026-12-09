"""Multi-Agent Startup Consultant: Streamlit UI.  Run with: streamlit run app.py"""
import os
import time

import pandas as pd
import streamlit as st

from agents import (
    AGENTS, DEFAULT_MODEL, MAX_IDEA_CHARS, AnthropicClient, Brief, DemoClient, FinInputs, LLMError,
    build_plan_markdown, money, project, run_agent, summarize, summary_text, validate_brief, validate_fin,
)

MAX_RUNS_PER_SESSION = 20
COOLDOWN_SECONDS = 5

st.set_page_config(page_title="Startup Consultant AI", page_icon="🚀", layout="wide")


def esc(md: str) -> str:
    """Streamlit treats $...$ as LaTeX; escape so money amounts render correctly."""
    return md.replace("$", r"\$")


def init_state():
    for k, v in {"results": {}, "error": None, "snapshot": None, "api_runs": 0, "last_run": 0.0}.items():
        st.session_state.setdefault(k, v)


def env_key() -> str:
    key = os.environ.get("ANTHROPIC_API_KEY", "")
    if key:
        return key
    try:
        return str(st.secrets.get("ANTHROPIC_API_KEY", ""))
    except Exception:
        return ""


def make_client(snap: dict, api_key: str):
    return DemoClient() if snap["demo"] else AnthropicClient(api_key, snap["model"])


def run_pipeline(snap: dict, api_key: str):
    """Run every agent that has no result yet. Stops at the first failure and keeps finished work."""
    st.session_state.error = None
    try:
        client = make_client(snap, api_key)
    except LLMError as e:
        st.session_state.error = str(e)
        return
    brief, fin = snap["brief"], snap["fin"]
    fin_text = summary_text(fin, summarize(fin, project(fin)))
    with st.status("Your consulting team is working...", expanded=True) as status:
        for agent in AGENTS:
            if agent.key in st.session_state.results:
                continue
            st.write(f"{agent.icon} {agent.title} is working...")
            try:
                text = run_agent(client, agent, brief, st.session_state.results, fin_text)
            except LLMError as e:
                st.session_state.error = f"{agent.title} failed: {e}"
                status.update(label="Stopped: see the error below", state="error")
                return
            except Exception:
                st.session_state.error = f"{agent.title} hit an unexpected error. Use 'Resume' to retry."
                status.update(label="Stopped: see the error below", state="error")
                return
            st.session_state.results[agent.key] = text
        status.update(label="All four agents finished", state="complete", expanded=False)


init_state()

# ---------------------------------------------------------------- sidebar
with st.sidebar:
    st.header("⚙️ Settings")
    mode = st.radio("Mode", ["Claude API", "Demo (no API key)"], help="Demo mode returns placeholder text for testing the UI.")
    demo = mode.startswith("Demo")
    key_input = st.text_input("Anthropic API key", type="password", disabled=demo,
                              help="Used only in memory for this session. Or set ANTHROPIC_API_KEY.")
    api_key = key_input.strip() or env_key()
    model = st.text_input("Model", value=DEFAULT_MODEL, disabled=demo).strip() or DEFAULT_MODEL
    st.caption("Pipeline: Market → Finance → Product → Pitch. Each agent reads the work before it.")
    if st.button("🗑️ Clear results", width="stretch"):
        st.session_state.results, st.session_state.error, st.session_state.snapshot = {}, None, None
        st.rerun()

st.title("🚀 Multi-Agent Startup Consultant")
st.caption("Four AI specialists turn your idea into a business plan. All figures are estimates, not advice.")

# ---------------------------------------------------------------- input form
with st.form("brief"):
    name = st.text_input("Startup name (optional)", max_chars=80)
    idea = st.text_area("Describe your startup idea *", height=140, max_chars=MAX_IDEA_CHARS,
                        placeholder="What problem do you solve, for whom, and how?")
    c1, c2, c3 = st.columns(3)
    industry = c1.text_input("Industry (optional)", max_chars=200)
    customers = c2.text_input("Target customers (optional)", max_chars=200)
    geography = c3.text_input("Geography (optional)", max_chars=200)

    with st.expander("💵 Financial assumptions (editable; the projection is computed by code)"):
        f1, f2, f3, f4 = st.columns(4)
        currency = f1.selectbox("Currency", ["$", "₹", "€", "£"])
        price = f2.number_input("Price per customer / month", 0.01, 1e7, 29.0, 1.0)
        new_cust = f3.number_input("New customers in month 1", 0.0, 1e5, 20.0, 1.0)
        growth = f4.number_input("Monthly growth of new customers %", -50.0, 50.0, 8.0, 0.5)
        g1, g2, g3, g4 = st.columns(4)
        churn = g1.number_input("Monthly churn %", 0.0, 100.0, 5.0, 0.5)
        cogs = g2.number_input("COGS % of revenue", 0.0, 100.0, 20.0, 1.0)
        fixed = g3.number_input("Fixed costs / month", 0.0, 1e9, 3000.0, 100.0)
        cash0 = g4.number_input("Starting cash", 0.0, 1e10, 25000.0, 1000.0)

    submitted = st.form_submit_button("Generate business plan", type="primary", width="stretch")

if submitted:
    brief = Brief.build(idea, name, industry, customers, geography)
    fin = FinInputs(currency, price, new_cust, growth, churn, cogs, fixed, cash0)
    errs = validate_brief(brief) + validate_fin(fin)
    if not demo and not api_key:
        errs.append("Enter your Anthropic API key in the sidebar (or choose Demo mode).")
    if not demo and st.session_state.api_runs >= MAX_RUNS_PER_SESSION:
        errs.append("Session run limit reached. Reload the page to start a new session.")
    wait = COOLDOWN_SECONDS - (time.time() - st.session_state.last_run)
    if not demo and wait > 0:
        errs.append(f"Please wait {wait:.0f}s before running again.")
    if errs:
        for e in errs:
            st.error(e)
    else:
        st.session_state.results = {}
        st.session_state.snapshot = {"brief": brief, "fin": fin, "demo": demo, "model": model}
        if not demo:
            st.session_state.api_runs += 1
            st.session_state.last_run = time.time()
        run_pipeline(st.session_state.snapshot, api_key)

snap = st.session_state.snapshot
results = st.session_state.results

if st.session_state.error:
    st.error(st.session_state.error)
    if snap and st.button("🔁 Resume from the failed step"):
        if not snap["demo"] and not api_key:
            st.error("Enter your API key in the sidebar first.")
        else:
            run_pipeline(snap, api_key)
            st.rerun()

# ---------------------------------------------------------------- results
if snap and results:
    fin, brief = snap["fin"], snap["brief"]
    rows = project(fin)
    stats = summarize(fin, rows)
    df = pd.DataFrame(rows)
    tabs = st.tabs(["📄 Full plan"] + [f"{a.icon} {a.title}" for a in AGENTS])

    with tabs[0]:
        plan = build_plan_markdown(brief, results, fin, rows, stats, demo=snap["demo"])
        done = len(results)
        if done < len(AGENTS):
            st.warning(f"Incomplete: {done} of {len(AGENTS)} sections finished.")
        st.download_button("⬇️ Download plan (.md)", plan, file_name="business_plan.md", mime="text/markdown")
        st.markdown(esc(plan))

    for tab, agent in zip(tabs[1:], AGENTS):
        with tab:
            if agent.key == "finance":
                m1, m2, m3, m4 = st.columns(4)
                m1.metric("Year 1 revenue", money(stats["year1_revenue"], fin.currency))
                m2.metric("Break-even month", stats["break_even_month"] or "> 24")
                m3.metric("Lowest cash", money(stats["min_cash"], fin.currency))
                m4.metric("Suggested raise", money(stats["suggested_raise"], fin.currency))
                st.line_chart(df.set_index("Month")[["Revenue", "Net profit", "Cash balance"]])
                with st.expander("Monthly projection table"):
                    st.dataframe(df, width="stretch", hide_index=True)
                    st.download_button("⬇️ Download CSV", df.to_csv(index=False), "projection.csv", "text/csv")
            if agent.key in results:
                st.markdown(esc(results[agent.key]))
            else:
                st.info("Not generated yet.")
elif not st.session_state.error:
    st.info("Fill in your idea above and click **Generate business plan**.")
