"""Presentation helpers with no Streamlit dependency (so they are easy to test)."""
import re
from typing import List, Optional, Sequence

_STOP = set("a an and the to of for in on at by with is are be that this it as or from your their local".split())
_NUM = re.compile(r"\d[\d,]*\.?\d*")


def _stems(text: str) -> set:
    nums = {n.replace(",", "").rstrip(".").rstrip("0").rstrip(".") for n in _NUM.findall(text)}
    words = {w[:4] for w in re.findall(r"[a-z]+", _NUM.sub(" ", text.lower())) if w not in _STOP and len(w) > 2}
    return words | {"#" + n for n in nums if n}


def dedupe_items(items: Sequence[str], limit: Optional[int] = None, threshold: float = 0.6) -> List[str]:
    """Drop near-duplicates (overlap coefficient of word stems and numbers), keeping the first seen."""
    kept: List[str] = []
    kept_stems: List[set] = []
    for it in items:
        t = (it or "").strip()
        if not t:
            continue
        st = _stems(t)
        dup = any(st and k and len(st & k) / min(len(st), len(k)) >= threshold for k in kept_stems)
        if not dup:
            kept.append(t)
            kept_stems.append(st)
        if limit and len(kept) >= limit:
            break
    return kept


CURRENCY_BY_PLACE = {"india": "INR", "uk": "GBP", "united kingdom": "GBP", "england": "GBP",
                     "europe": "EUR", "germany": "EUR", "france": "EUR", "spain": "EUR", "italy": "EUR",
                     "canada": "CAD", "australia": "AUD", "japan": "JPY", "singapore": "SGD",
                     "uae": "AED", "dubai": "AED", "nigeria": "NGN", "kenya": "KES",
                     "brazil": "BRL", "mexico": "MXN", "us": "USD", "usa": "USD", "united states": "USD"}
SYMBOL = {"USD": "$", "INR": "\u20b9", "GBP": "\u00a3", "EUR": "\u20ac", "JPY": "\u00a5"}


def suggest_currency(geography: Optional[str]) -> str:
    g = (geography or "").lower()
    for key, cur in CURRENCY_BY_PLACE.items():
        if re.search(rf"\b{re.escape(key)}\b", g):
            return cur
    return "USD"


def _group_indian(n: int) -> str:
    s = str(n)
    if len(s) <= 3:
        return s
    head, tail = s[:-3], s[-3:]
    parts = []
    while len(head) > 2:
        parts.insert(0, head[-2:])
        head = head[:-2]
    if head:
        parts.insert(0, head)
    return ",".join(parts + [tail])


def fmt_money(value: Optional[float], currency: str = "USD") -> str:
    if value is None:
        return "Unknown"
    sign = "-" if value < 0 else ""
    v = abs(value)
    sym = SYMBOL.get(currency, currency + " ")
    if currency == "INR":
        if v >= 1e7:
            return f"{sign}{sym}{v / 1e7:.2f} crore"
        if v >= 1e5:
            return f"{sign}{sym}{v / 1e5:.2f} lakh"
        return f"{sign}{sym}{_group_indian(int(round(v)))}"
    if v >= 1e9:
        return f"{sign}{sym}{v / 1e9:.2f}B"
    if v >= 1e6:
        return f"{sign}{sym}{v / 1e6:.2f}M"
    if v >= 1e4:
        return f"{sign}{sym}{v / 1e3:.1f}K"
    return f"{sign}{sym}{v:,.0f}"
