"""Evidence gathering: URL hygiene, dedup, ids, failure tolerance, fallback queries, Tavily wrapper."""
from datetime import date

import pytest

from startupiq import research as R
from startupiq import validators as V
from startupiq.schemas import ResearchPlan, ResearchQuery, StartupInput
from tests import fixtures as F

TODAY = date(2026, 12, 10)


def plan(*queries):
    return ResearchPlan(queries=[ResearchQuery(purpose="other", query=q) for q in queries])


class Scripted:
    def __init__(self, by_query=None, default=None, fail_on=()):
        self.by_query, self.default, self.fail_on, self.calls = by_query or {}, default or [], set(fail_on), []

    def search(self, query, max_results):
        self.calls.append((query, max_results))
        if query in self.fail_on:
            raise TimeoutError("slow")
        return self.by_query.get(query, self.default)


def hit(url="https://a.org/x", content="text", **kw):
    return {"url": url, "title": "T", "content": content, **kw}


@pytest.mark.parametrize("raw,expected", [
    ("https://Example.COM/Path/#frag", "https://example.com/Path"),
    ("https://a.org/x/?utm_source=n&utm_medium=m&id=7", "https://a.org/x?id=7"),
    ("https://a.org", "https://a.org/"),
    ("http://a.org/p/", "http://a.org/p"),
    ("  https://a.org/p  ", "https://a.org/p"),
])
def test_normalize_url(raw, expected):
    assert R.normalize_url(raw) == expected


@pytest.mark.parametrize("raw", ["", "ftp://a.org/x", "javascript:alert(1)", "/relative/path", "https://", "not a url", "file:///etc/passwd"])
def test_normalize_url_rejects_unsafe_or_invalid(raw):
    assert R.normalize_url(raw) is None


def test_ids_are_sequential_and_dedupe_across_queries():
    s = Scripted({"q1": [hit("https://a.org/1"), hit("https://a.org/2")],
                  "q2": [hit("https://A.org/1/?utm_x=1"), hit("https://a.org/3")]})
    items, warns = R.gather_evidence(s, plan("q1", "q2"), TODAY)
    assert [i.id for i in items] == ["E1", "E2", "E3"] and [i.url for i in items] == [
        "https://a.org/1", "https://a.org/2", "https://a.org/3"] and warns == []


def test_unusable_results_are_skipped_without_gaps_in_ids():
    s = Scripted(default=[hit("ftp://bad"), hit("https://a.org/ok1", content="  "), hit("", content="x"),
                          {"title": "no url", "content": "c"}, hit("https://a.org/good")])
    items, _ = R.gather_evidence(s, plan("q"), TODAY)
    assert [(i.id, i.url) for i in items] == [("E1", "https://a.org/good")]


def test_results_sorted_by_score_within_a_query():
    s = Scripted(default=[hit("https://a.org/low", score=0.1), hit("https://a.org/high", score=0.9),
                          hit("https://a.org/none")])
    items, _ = R.gather_evidence(s, plan("q"), TODAY)
    assert [i.url.rsplit("/", 1)[1] for i in items] == ["high", "low", "none"]


def test_snippet_title_and_date_cleaning():
    long = "word  \n\t " * 400
    s = Scripted(default=[hit(content=long, title="T" * 500, published_date="2025-06-01T10:00:00Z"),
                          hit("https://a.org/2", content="c", title="", published_date=None)])
    a, b = R.gather_evidence(s, plan("q"), TODAY)[0]
    assert len(a.snippet) <= R.SNIPPET_CHARS and "\n" not in a.snippet and "  " not in a.snippet
    assert len(a.title) == 160 and a.published_date == "2025-06-01"
    assert b.title == b.url and b.published_date is None and a.retrieved_at == "2026-12-10"


def test_requests_five_results_per_query():
    s = Scripted(default=[hit()])
    R.gather_evidence(s, plan("q1", "q2"), TODAY)
    assert s.calls == [("q1", R.MAX_PER_QUERY), ("q2", R.MAX_PER_QUERY)]


def test_cap_stops_collecting_and_querying():
    qs = [f"q{i}" for i in range(10)]
    s = Scripted({q: [hit(f"https://a.org/{q}/{i}") for i in range(5)] for q in qs})
    items, _ = R.gather_evidence(s, plan(*qs), TODAY, max_total=7)
    assert len(items) == 7 and len(s.calls) < 10


def test_one_failed_query_warns_but_does_not_abort():
    s = Scripted({"q2": [hit()]}, fail_on=["q1"])
    items, warns = R.gather_evidence(s, plan("q1", "q2"), TODAY)
    assert len(items) == 1 and len(warns) == 1 and "q1" in warns[0] and "TimeoutError" in warns[0]


def test_total_outage_and_empty_results_have_distinct_warnings():
    _, w1 = R.gather_evidence(Scripted(fail_on=["q1", "q2"]), plan("q1", "q2"), TODAY)
    assert any("All web searches failed" in w for w in w1)
    items, w2 = R.gather_evidence(Scripted(default=[]), plan("q1"), TODAY)
    assert items == [] and w2 == ["Web research returned no usable results; the report will have no external evidence."]


def test_fallback_plan_is_valid_and_uses_known_fields():
    s = StartupInput(idea=F.IDEA, industry="Agritech", geography="Kenya", target_customers="smallholder farmers")
    p = R.fallback_plan(s, TODAY)
    assert V.errors(V.validate_research_plan(p)) == [] and len(p.queries) == 5
    joined = " ".join(q.query for q in p.queries)
    assert "Agritech" in joined and "Kenya" in joined and "smallholder farmers" in joined and "2026" in joined


def test_fallback_plan_without_optional_fields_uses_idea_words_and_respects_limits():
    p = R.fallback_plan(StartupInput(idea=F.IDEA), TODAY)
    assert "subscription app that connects" in p.queries[0].query.lower() or "A subscription app" in p.queries[0].query
    huge = StartupInput(idea=F.IDEA, industry="x" * 200, geography="y" * 200, target_customers="z" * 200)
    assert all(len(q.query) <= 200 for q in R.fallback_plan(huge, TODAY).queries)


class FakeTavilyClient:
    last = None

    def __init__(self, api_key):
        self.api_key, self.kwargs, self.response = api_key, None, {"results": [{"url": "https://a.org"}]}
        FakeTavilyClient.last = self

    def search(self, **kwargs):
        self.kwargs = kwargs
        return self.response


def test_tavily_wrapper_passes_safe_defaults(monkeypatch):
    monkeypatch.setattr("tavily.TavilyClient", FakeTavilyClient)
    out = R.TavilySearch(api_key="k").search("my query", 5)
    kw = FakeTavilyClient.last.kwargs
    assert out == [{"url": "https://a.org"}] and FakeTavilyClient.last.api_key == "k"
    assert kw["query"] == "my query" and kw["max_results"] == 5 and kw["include_answer"] is False
    assert kw["search_depth"] == "basic" and kw["timeout"] == 30


def test_tavily_wrapper_handles_missing_results_key_and_missing_api_key(monkeypatch):
    monkeypatch.setattr("tavily.TavilyClient", FakeTavilyClient)
    t = R.TavilySearch(api_key="k", search_depth="advanced")
    FakeTavilyClient.last.response = {}
    assert t.search("q", 3) == [] and FakeTavilyClient.last.kwargs["search_depth"] == "advanced"
    monkeypatch.delenv("TAVILY_API_KEY", raising=False)
    with pytest.raises(RuntimeError, match="TAVILY_API_KEY"):
        R.TavilySearch()
