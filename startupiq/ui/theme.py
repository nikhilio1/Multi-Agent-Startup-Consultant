"""Design tokens and CSS. Palette: ink, cool paper, signal indigo, and one colour per evidence label."""
INK, PAPER, CARD, INDIGO = "#172033", "#F4F6FA", "#FFFFFF", "#3D4DDB"
LABEL_COLORS = {"VERIFIED": ("#1B8A5A", "#E3F4EB"), "ESTIMATED": ("#9A6A0B", "#FBF0D9"),
                "ASSUMPTION": ("#5E4FA2", "#ECE9F7"), "UNKNOWN": ("#5F6B80", "#E9ECF2")}

CSS = f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Bricolage+Grotesque:opsz,wght@12..96,500;12..96,700&family=Source+Sans+3:wght@400;600&display=swap');
:root {{ --ink:{INK}; --paper:{PAPER}; --card:{CARD}; --indigo:{INDIGO}; --muted:#5F6B80; --line:#DDE2EC; }}
html, body, .stApp {{ background: var(--paper); color: var(--ink); font-family: 'Source Sans 3', system-ui, sans-serif; }}
.stApp p, .stApp li {{ line-height: 1.6; max-width: 76ch; }}
h1, h2, h3, .siq-display {{ font-family: 'Bricolage Grotesque', system-ui, sans-serif; letter-spacing: -0.01em; color: var(--ink); }}
section[data-testid="stSidebar"] {{ background: #101828; }}
section[data-testid="stSidebar"] * {{ color: #E6EAF2; }}
section[data-testid="stSidebar"] input {{ color: #172033 !important; }}
.block-container {{ padding-top: 2rem; max-width: 1180px; }}

.siq-hero {{ display:grid; grid-template-columns: 1.15fr 1fr; gap: 2.5rem; align-items: center; padding: 1.5rem 0 2rem; }}
.siq-hero h1 {{ font-size: clamp(2rem, 4.2vw, 3.2rem); line-height: 1.05; margin: 0 0 .8rem; font-weight: 700; }}
.siq-hero p {{ font-size: 1.1rem; color: var(--muted); margin: 0; }}
.siq-ledger {{ background: var(--card); border: 1px solid var(--line); border-radius: 14px; padding: 1.1rem 1.2rem;
  box-shadow: 0 18px 40px -24px rgba(23,32,51,.35); }}
.siq-ledger-row {{ display:flex; gap:.75rem; align-items:flex-start; padding:.65rem 0; border-bottom:1px solid var(--line); }}
.siq-ledger-row:last-child {{ border-bottom:0; }}
.siq-ledger-row span.t {{ font-size:.95rem; line-height:1.4; }}

.siq-badge {{ display:inline-block; font-size:.72rem; font-weight:600; padding:.15rem .55rem; border-radius:999px; white-space:nowrap; }}
.siq-card {{ background: var(--card); border:1px solid var(--line); border-radius:12px; padding:1.1rem 1.25rem; margin-bottom:.9rem; }}
.siq-card h4 {{ margin:0 0 .35rem; font-size:1.02rem; font-family:'Bricolage Grotesque',sans-serif; }}
.siq-card.stop {{ border-left:5px solid #B7791F; background:#FFFBF1; }}
.siq-card.fail {{ border-left:5px solid #C2410C; background:#FFF6F1; }}
.siq-kpis {{ display:grid; grid-template-columns: repeat(auto-fit, minmax(170px, 1fr)); gap:.8rem; margin:.5rem 0 1.2rem; }}
.siq-kpi {{ background:var(--card); border:1px solid var(--line); border-radius:12px; padding:.8rem 1rem; }}
.siq-kpi b {{ display:block; font-family:'Bricolage Grotesque',sans-serif; font-size:1.55rem; }}
.siq-kpi small {{ color:var(--muted); }}
.siq-steps {{ display:flex; flex-wrap:wrap; gap:.4rem; margin:.4rem 0 1rem; }}
.siq-step {{ font-size:.82rem; padding:.25rem .7rem; border-radius:999px; background:#E9ECF2; color:var(--muted); }}
.siq-step.done {{ background:#E3F4EB; color:#1B8A5A; }} .siq-step.bad {{ background:#FDE8DF; color:#C2410C; }}
.siq-moscow {{ display:grid; grid-template-columns: repeat(auto-fit, minmax(210px,1fr)); gap:.8rem; }}
.siq-slide {{ background:var(--ink); color:#F4F6FA; border-radius:14px; padding:1.6rem 1.8rem; min-height:230px; }}
.siq-slide h3 {{ color:#fff; margin-top:0; }} .siq-slide li {{ color:#DCE2EE; }}
.stTabs [data-baseweb="tab"] {{ font-weight:600; }}
.stButton > button[kind="primary"] {{ background: var(--indigo); border:0; border-radius:10px; font-weight:600; padding:.55rem 1.4rem; }}
:focus-visible {{ outline: 3px solid #8A94F0 !important; outline-offset: 2px; }}
@media (max-width: 800px) {{ .siq-hero {{ grid-template-columns: 1fr; }} }}
@media (prefers-reduced-motion: no-preference) {{ .siq-ledger {{ animation: siq-in .6s ease-out both; }}
  @keyframes siq-in {{ from {{ opacity:0; transform: translateY(8px); }} to {{ opacity:1; transform:none; }} }} }}
</style>
"""
