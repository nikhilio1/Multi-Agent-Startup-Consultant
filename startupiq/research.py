"""Web research: Tavily results -> deduplicated EvidenceItems with stable ids (E1, E2, ...).

Agents cite ids only. Code resolves ids to URL/date, so a model can never emit a fake source.
"""
import os
import re
from datetime import date
from typing import List, Optional, Protocol, Tuple
from urllib.parse import urlsplit, urlunsplit

from .schemas import EvidenceItem, ResearchPlan, ResearchQuery, StartupInput

MAX_PER_QUERY = 5
MAX_TOTAL = 24
SNIPPET_CHARS = 500


class Search(Protocol):
    def search(self, query: str, max_results: int) -> List[dict]: ...


class TavilySearch:
    def __init__(self, api_key: Optional[str] = None, search_depth: str = "basic"):
        from tavily import TavilyClient
        key = api_key or os.environ.get("TAVILY_API_KEY")
        if not key:
            raise RuntimeError("No Tavily API key. Set TAVILY_API_KEY.")
        self.client = TavilyClient(api_key=key)
        self.depth = search_depth

    def search(self, query: str, max_results: int) -> List[dict]:
        resp = self.client.search(query=query, search_depth=self.depth, max_results=max_results,
                                  topic="general", include_answer=False, timeout=30)
        return list(resp.get("results", []))


def normalize_url(url: str) -> Optional[str]:
    try:
        parts = urlsplit(url.strip())
    except ValueError:
        return None
    if parts.scheme not in ("http", "https") or not parts.netloc:
        return None
    query = "&".join(q for q in parts.query.split("&") if q and not q.lower().startswith("utm_"))
    return urlunsplit((parts.scheme, parts.netloc.lower(), parts.path.rstrip("/") or "/", query, ""))


def _clean(text: str, limit: int) -> str:
    return re.sub(r"\s+", " ", text or "").strip()[:limit]


def gather_evidence(search: Search, plan: ResearchPlan, today: date,
                    max_total: int = MAX_TOTAL) -> Tuple[List[EvidenceItem], List[str]]:
    """Run every planned query. A failing query is skipped with a warning; it never aborts the run."""
    items: List[EvidenceItem] = []
    seen = set()
    warnings: List[str] = []
    failed = 0
    for q in plan.queries:
        if len(items) >= max_total:
            break
        try:
            results = search.search(q.query, MAX_PER_QUERY)
        except Exception as e:
            failed += 1
            warnings.append(f"Web search failed for '{q.query[:60]}' ({type(e).__name__}).")
            continue
        for r in sorted(results, key=lambda x: -float(x.get("score") or 0)):
            url = normalize_url(str(r.get("url", "")))
            snippet = _clean(str(r.get("content", "")), SNIPPET_CHARS)
            if not url or url in seen or not snippet:
                continue
            seen.add(url)
            items.append(EvidenceItem(
                id=f"E{len(items) + 1}", url=url, title=_clean(str(r.get("title", "")), 160) or url,
                published_date=(str(r["published_date"])[:10] if r.get("published_date") else None),
                snippet=snippet, query_purpose=q.purpose, retrieved_at=today.isoformat()))
            if len(items) >= max_total:
                break
    if failed and failed == len(plan.queries):
        warnings.append("All web searches failed; the report will have no external evidence.")
    elif not items:
        warnings.append("Web research returned no usable results; the report will have no external evidence.")
    return items, warnings


def fallback_plan(startup: StartupInput, today: date) -> ResearchPlan:
    """Deterministic queries used if the Research Planner fails. Never empty."""
    topic = (startup.industry or " ".join(startup.idea.split()[:12])).strip()
    where = f" {startup.geography}" if startup.geography else ""
    who = f" {startup.target_customers}" if startup.target_customers else ""
    y = today.year
    qs = [
        ("competitors", f"{topic}{where} competitors alternatives"),
        ("market_size", f"{topic}{where} market size {y}"),
        ("customer_pain_points", f"{topic}{who} customer problems challenges"),
        ("pricing", f"{topic}{where} pricing plans cost"),
        ("trends", f"{topic}{where} market trends {y}"),
    ]
    return ResearchPlan(queries=[ResearchQuery(purpose=p, query=q[:200]) for p, q in qs])
