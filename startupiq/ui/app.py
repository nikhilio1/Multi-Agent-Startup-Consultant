"""StartupIQ Streamlit app. Launch with:  python -m streamlit run examples/streamlit_page.py"""
import streamlit as st

from .. import runtime
from ..graph import run_pipeline
from ..llm import DEFAULT_MODEL, LLMError
from ..render import suggest_currency
from . import components as C
from .theme import CSS

STEP_TEXT = {"validate_input": "Checking your input", "idea_check": "Checking the idea is a business",
             "research": "Searching the web", "evidence_check": "Checking the sources match",
             "market": "Market Researcher", "financial": "Financial Analyst", "product": "Product Strategist",
             "evaluate": "Feasibility review", "revise": "Revising the product plan", "pitch": "Pitch Generator"}
CURRENCIES = ["Auto (from geography)", "USD", "INR", "EUR", "GBP", "CAD", "AUD", "SGD", "AED", "JPY"]


def md(text: str) -> None:
    st.markdown((text or "").replace("$", r"\$"))


# ----------------------------------------------------------------------------- sidebar
def sidebar() -> runtime.Keys:
    sb = st.sidebar
    sb.markdown("### Your API keys")
    sb.caption("Used only for this browser session. They are not saved to disk and are sent only to "
               "Google (Gemini) and Tavily.")
    env = runtime.keys_from_env()
    g = sb.text_input("Gemini API key", type="password", key="gemini_key", placeholder="AIza…",
                      help="Create one in Google AI Studio.")
    t = sb.text_input("Tavily API key", type="password", key="tavily_key", placeholder="tvly-…",
                      help="Create one in your Tavily dashboard.")
    keys = runtime.Keys(g.strip() or env.gemini, t.strip() or env.tavily)
    if (not g and env.gemini) or (not t and env.tavily):
        sb.caption("Using a key from the environment where the field is empty.")
    problems = runtime.key_problems(keys) if (g or t) else []
    for p in problems:
        sb.warning(p)

    models = st.session_state.get("models", [])
    c1, c2 = sb.columns(2)
    if c1.button("Check key", disabled=not keys.gemini, use_container_width=True):
        found, err = runtime.list_models(keys.gemini)
        st.session_state["models"] = found
        (sb.error(err) if err else sb.success(f"Key accepted. {len(found)} models available."))
        models = found
    if c2.button("Test Tavily", disabled=not keys.tavily, use_container_width=True,
                 help="Runs one search and uses 1 Tavily credit."):
        err = runtime.test_tavily(keys.tavily)
        (sb.error(err) if err else sb.success("Tavily key works."))
    if models:
        default = DEFAULT_MODEL if DEFAULT_MODEL in models else models[0]
        sb.selectbox("Gemini model", models, index=models.index(default), key="model")
    else:
        sb.text_input("Gemini model", value=DEFAULT_MODEL, key="model")
    with sb.expander("Call limits"):
        st.number_input("Calls per minute (0 = off)", 0, 1000, 10, key="rpm")
        st.number_input("Calls per day (0 = off)", 0, 100000, 250, key="rpd")
    return keys


# ----------------------------------------------------------------------------- running
def execute(raw: dict, keys: runtime.Keys, resume=None) -> None:
    try:
        deps = runtime.make_deps(keys, st.session_state.get("model") or None,
                                 int(st.session_state.get("rpm", 10)), int(st.session_state.get("rpd", 250)))
    except (LLMError, RuntimeError) as e:
        st.error(str(e))
        return
    with st.status("Your team is working…", expanded=True) as box:
        def on_step(t):
            if t.get("stopped"):
                box.write("Stopped: " + STEP_TEXT.get(t["step"], t["step"]))
            else:
                box.write(("Done: " if t["ok"] else "Problem in: ") + STEP_TEXT.get(t["step"], t["step"]))
        result, state = run_pipeline(raw, deps, resume_state=resume, on_step=on_step)
        box.update(label={"stopped": "Stopped early", "failed": "Needs attention"}.get(result.status, "Finished"),
                   state="error" if result.status == "failed" else "complete")
    st.session_state.update(result=result, state=state, raw=raw)


# ----------------------------------------------------------------------------- results
def show_financials(res) -> None:
    import plotly.graph_objects as go
    fin = res.financial
    cur = fin.currency
    if fin.status != "computed":
        st.info("The financial model could not be computed because key inputs are unknown. "
                + " ".join(fin.plausibility_flags))
        return
    real = next(s for s in fin.scenarios if s.name == "realistic").metrics
    st.markdown(C.kpis([(C.money(real.recommended_raise, cur), "Suggested raise (realistic)"),
                        (C.money(real.revenue_12m, cur), "Revenue, first 12 months"),
                        (f"{real.customers_12m:,.0f}", "Customers at month 12"),
                        ("Never" if real.cash_out_month is None else f"Month {real.cash_out_month}",
                         "Cash runs out")]), unsafe_allow_html=True)
    fig = go.Figure()
    colors = {"optimistic": "#1B8A5A", "realistic": "#3D4DDB", "pessimistic": "#C2410C"}
    for s in fin.scenarios:
        fig.add_scatter(x=[r.month for r in s.monthly], y=[r.cash_balance for r in s.monthly], name=s.name.capitalize(),
                        line=dict(color=colors[s.name], width=3 if s.name == "realistic" else 2))
    fig.add_hline(y=0, line_dash="dot", line_color="#5F6B80")
    fig.update_layout(title="Cash balance by month", xaxis_title="Month", yaxis_title=f"Cash ({cur})",
                      margin=dict(l=10, r=10, t=50, b=10), height=360, paper_bgcolor="rgba(0,0,0,0)",
                      plot_bgcolor="rgba(0,0,0,0)", legend=dict(orientation="h", y=-0.2))
    st.plotly_chart(fig, use_container_width=True)
    if fin.narrative:
        md(fin.narrative.overall_assessment)
        md(fin.narrative.funding_guidance)
    with st.expander("Assumptions behind these numbers"):
        a = fin.assumptions
        for k in ("avg_revenue_per_customer_monthly", "new_customers_month1", "monthly_growth_of_new_customers_pct",
                  "monthly_churn_pct", "variable_cost_pct_of_revenue", "cac_per_new_customer",
                  "fixed_costs_monthly", "initial_funding", "tax_rate_pct"):
            x = getattr(a, k)
            st.markdown(f"{C.badge(x.label)} **{k.replace('_', ' ').capitalize()}**: "
                        f"{'unknown' if x.value is None else x.value} {C.e(x.unit)}", unsafe_allow_html=True)
        st.caption(" ".join(fin.simplifications))


def show_pitch(res) -> None:
    import plotly.graph_objects as go
    p = res.pitch
    md(p.executive_summary)
    st.caption("Funding ask: " + (C.money(p.funding_ask.amount, p.funding_ask.currency)
                                  if p.funding_ask.amount is not None else "not computed"))
    uf = p.funding_ask.use_of_funds
    if uf:
        fig = go.Figure(go.Pie(labels=[u.category for u in uf], values=[u.percent for u in uf], hole=.55))
        fig.update_layout(title="Use of funds", height=300, margin=dict(l=10, r=10, t=50, b=10),
                          paper_bgcolor="rgba(0,0,0,0)")
        st.plotly_chart(fig, use_container_width=True)
    n = st.slider("Slide", 1, len(p.deck), 1, key="slide_no") if len(p.deck) > 1 else 1
    s = p.deck[n - 1]
    st.markdown(C.slide(s), unsafe_allow_html=True)
    st.caption("Speaker notes: " + s.speaker_notes)


def show_result(res, keys) -> None:
    if res.status == "stopped":
        st.markdown(C.stop_card(res.stop_reason, res.clarifying_questions), unsafe_allow_html=True)
        if res.evidence:
            st.markdown("#### Sources the search found")
            st.markdown("".join(C.source_row(x) for x in res.evidence), unsafe_allow_html=True)
        return
    if res.status == "failed":
        st.markdown(C.fail_card(res.failure), unsafe_allow_html=True)
        if st.button("Resume from the failed step", type="primary"):
            execute(st.session_state["raw"], keys, resume=st.session_state["state"])
            st.rerun()
    st.markdown(C.stepper(st.session_state.get("state", {}).get("trace", [])), unsafe_allow_html=True)
    if res.evaluation:
        ev = res.evaluation
        label = {"APPROVED": "Ready to present", "NEEDS_REVISION": "Needs more work",
                 "NOT_VIABLE_AS_STATED": "Not viable as stated"}[ev.verdict]
        st.markdown(C.kpis([(label, "Reviewer verdict"), (f"{ev.market_evidence_score}/5", "Market evidence"),
                            (f"{ev.financial_viability_score}/5", "Financial viability"),
                            (f"{ev.product_feasibility_score}/5", "Product feasibility")]), unsafe_allow_html=True)
    tabs = st.tabs(["Business plan", "Market", "Financials", "Product", "Review", "Pitch deck", "Sources and checks"])
    with tabs[0]:
        if res.pitch:
            md(res.pitch.executive_summary)
            for sec in res.pitch.plan_sections:
                if sec.title.strip().lower() == "executive summary":
                    continue                                  # already shown once above
                st.subheader(sec.title)
                md(sec.content)
        else:
            st.info("The plan is not ready yet. Resume the run to finish it.")
    with tabs[1]:
        if res.market:
            m = res.market
            md(m.summary)
            ms = m.market_size
            st.markdown(C.kpis([(C.money(x.value, x.currency), f"{n} ({x.label.value.lower()})")
                                for n, x in (("Total market", ms.tam), ("Reachable market", ms.sam),
                                             ("Realistic share", ms.som))]), unsafe_allow_html=True)
            st.markdown("#### Customer pain points")
            st.markdown(C.claim_list(m.customer_pain_points), unsafe_allow_html=True)
            st.markdown("#### Competitors")
            for c in m.competitors:
                st.markdown(C.card(c.name, f"{C.badge(c.label)} <p>{C.e(c.description)}</p>"), unsafe_allow_html=True)
    with tabs[2]:
        if res.financial:
            show_financials(res)
    with tabs[3]:
        if res.product:
            md(res.product.vision)
            st.markdown(C.moscow(res.product.features), unsafe_allow_html=True)
            st.markdown("#### Roadmap")
            for ph in res.product.roadmap:
                st.markdown(C.card(f"{ph.name} ({ph.timeframe})", "<ul>" + "".join(
                    f"<li>{C.e(g)}</li>" for g in ph.goals) + "</ul>"), unsafe_allow_html=True)
    with tabs[4]:
        if res.evaluation:
            md(res.evaluation.rationale)
            for i in res.evaluation.issues:
                st.markdown(C.card(f"{i.severity.capitalize()}: {i.description}",
                                   f"<p>{C.e(i.required_action)} ({C.e(i.status)})</p>"), unsafe_allow_html=True)
    with tabs[5]:
        if res.pitch:
            show_pitch(res)
    with tabs[6]:
        for w in res.warnings:
            st.warning(w)
        if res.human_verification_needed:
            st.markdown("#### Check these before you act")
            md("\n".join(f"- {x}" for x in res.human_verification_needed))
        if res.evidence:
            st.markdown("#### Sources")
            st.markdown("".join(C.source_row(x) for x in res.evidence), unsafe_allow_html=True)


# ----------------------------------------------------------------------------- page
def main() -> None:
    st.set_page_config(page_title="StartupIQ", page_icon="\U0001F4A1", layout="wide")
    st.markdown(CSS, unsafe_allow_html=True)
    keys = sidebar()
    st.markdown(C.hero(), unsafe_allow_html=True)
    with st.form("brief"):
        idea = st.text_area("Describe your startup idea", height=120,
                            placeholder="What will you sell, to whom, and why would they pay?")
        c1, c2, c3 = st.columns(3)
        name, industry, customers = c1.text_input("Name (optional)"), c2.text_input("Industry (optional)"), \
            c3.text_input("Target customers (optional)")
        d1, d2, d3, d4 = st.columns(4)
        geography = d1.text_input("Geography", placeholder="for example India")
        currency_choice = d2.selectbox("Currency", CURRENCIES)
        budget = d3.number_input("Your budget (0 = not stated)", min_value=0.0, value=0.0, step=1000.0)
        team = d4.number_input("Team size (0 = unknown)", min_value=0, value=0, step=1)
        go_ = st.form_submit_button("Analyse my idea", type="primary")
    if go_:
        problems = runtime.key_problems(keys)
        if problems:
            st.error(problems[0] + " Add your keys in the sidebar.")
        else:
            cur = suggest_currency(geography) if currency_choice.startswith("Auto") else currency_choice
            execute({"idea": idea, "name": name or None, "industry": industry or None,
                     "target_customers": customers or None, "geography": geography or None,
                     "budget": budget or None, "currency": cur, "team_size": int(team) or None}, keys)
    res = st.session_state.get("result")
    if res:
        show_result(res, keys)
