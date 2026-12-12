"""Pure HTML builders. Every piece of model or user text goes through html.escape."""
from html import escape as _e
from typing import Iterable, List, Optional, Sequence

from ..render import fmt_money
from .theme import LABEL_COLORS

e = lambda x: _e(str(x if x is not None else ""), quote=True)

STEP_NAMES = [("validate_input", "Check input"), ("idea_check", "Check idea"), ("research", "Search web"),
              ("evidence_check", "Check sources"), ("market", "Market"), ("financial", "Financials"),
              ("product", "Product"), ("evaluate", "Review"), ("pitch", "Pitch")]


def badge(label: str) -> str:
    key = str(getattr(label, "value", label)).upper()
    fg, bg = LABEL_COLORS.get(key, LABEL_COLORS["UNKNOWN"])
    return f'<span class="siq-badge" style="color:{fg};background:{bg}">{e(key.capitalize())}</span>'


def hero() -> str:
    rows = [("VERIFIED", "Restaurants report inconsistent produce quality. Source E3."),
            ("ESTIMATED", "About 1 in 5 urban outlets could buy: market size × 20%."),
            ("ASSUMPTION", "Customers will pay a monthly fee. Test this first."),
            ("UNKNOWN", "Cost of cold-chain delivery. No source found.")]
    ledger = "".join(f'<div class="siq-ledger-row">{badge(l)}<span class="t">{e(t)}</span></div>' for l, t in rows)
    return ('<div class="siq-hero"><div><h1>Find out if your startup idea holds up before you build it</h1>'
            '<p>Four specialist agents research the market, model the money, shape the product and write the pitch. '
            'Every claim is tagged with how well it is backed.</p></div>'
            f'<div class="siq-ledger" aria-label="Example of labelled claims">{ledger}</div></div>')


def stepper(trace: Sequence[dict], failed_step: Optional[str] = None) -> str:
    done = {t["step"] for t in trace if t.get("ok")}
    items = []
    for key, name in STEP_NAMES:
        cls = "done" if key in done else ("bad" if key == failed_step else "")
        items.append(f'<span class="siq-step {cls}">{e(name)}</span>')
    return f'<div class="siq-steps" role="list">{"".join(items)}</div>'


def kpi(value: str, label: str) -> str:
    return f'<div class="siq-kpi"><b>{e(value)}</b><small>{e(label)}</small></div>'


def kpis(pairs: Iterable[tuple]) -> str:
    return f'<div class="siq-kpis">{"".join(kpi(v, l) for v, l in pairs)}</div>'


def card(title: str, body_html: str, kind: str = "") -> str:
    return f'<div class="siq-card {e(kind)}"><h4>{e(title)}</h4>{body_html}</div>'


def stop_card(reason: str, questions: List[str]) -> str:
    qs = "".join(f"<li>{e(q)}</li>" for q in questions)
    body = f"<p>{e(reason)}</p>" + (f"<p><b>Answer these, then run again:</b></p><ul>{qs}</ul>" if qs else "")
    return card("This idea is not ready to analyse yet", body, "stop")


def fail_card(reason: str) -> str:
    return card("The run stopped before it finished", f"<p>{e(reason)}</p><p>Completed steps are kept. "
                "Fix the cause, then choose Resume.</p>", "fail")


def claim_list(claims: Sequence) -> str:
    out = "".join(f'<div class="siq-ledger-row">{badge(c.label)}<span class="t">{e(c.statement)}'
                  f'{" " + e(", ".join(c.evidence_ids)) if c.evidence_ids else ""}</span></div>' for c in claims)
    return f'<div class="siq-card">{out}</div>' if out else ""


def moscow(features: Sequence) -> str:
    cols = []
    for tag, title in (("MUST", "Must have"), ("SHOULD", "Should have"), ("COULD", "Could have"), ("WONT", "Not now")):
        items = "".join(f"<li><b>{e(f.name)}</b>{' (MVP)' if f.in_mvp else ''}<br><small>{e(f.description)}</small></li>"
                        for f in features if f.moscow == tag)
        cols.append(card(title, f"<ul>{items or '<li>None</li>'}</ul>"))
    return f'<div class="siq-moscow">{"".join(cols)}</div>'


def slide(s) -> str:
    bullets = "".join(f"<li>{e(b)}</li>" for b in s.bullets)
    return f'<div class="siq-slide"><h3>{e(s.number)}. {e(s.title)}</h3><ul>{bullets}</ul></div>'


def source_row(ev) -> str:
    rel = f" • match {int(round((ev.relevance or 0) * 100))}%" if ev.relevance is not None else ""
    url = ev.url if ev.url.startswith(("http://", "https://")) else "#"
    return (f'<div class="siq-ledger-row"><b>{e(ev.id)}</b><span class="t"><a href="{e(url)}" target="_blank" '
            f'rel="noopener noreferrer">{e(ev.title)}</a><br><small>{e(ev.published_date or "undated")}{e(rel)}</small></span></div>')


def money(v, cur):  # re-export for the app
    return fmt_money(v, cur)
