"""Cheap, deterministic screening that runs before any model call.

`rule_check` rejects input that is obviously not a business idea (random typing, jokes,
personal goals, fiction) so that no API quota is spent on it. It is deliberately
conservative: it only rejects when it is confident, and passes anything ambiguous on to
the Gemini idea check. It never calls a network service.

`keywords` and `relevance_matches` support the evidence check: they measure how many of
the idea's key terms appear in a retrieved source.
"""
import re
from dataclasses import dataclass, field
from typing import Iterable, List, Set

OK, VAGUE, REJECT = "ok", "vague", "reject"

# Words are compared by their first four letters so "farmers" matches "farm".
PREFIX = 4

STOPWORDS: Set[str] = set("""
a about after all also an and any are as at be been being but by can could do does each
every for from get give had has have help how i if in into is it its just like make
makes may more most need needs new no not of on one only or other our out over own
should so some such than that the their them then there these they this those through
to too up us use used uses using very want wants was we were what when where which who
will with would you your idea startup start business company based new simple app
platform service services help helps helping local
""".split())

# Word prefixes that signal commerce: something is sold, to someone, for a reason.
BUSINESS_PREFIXES: Set[str] = set("""
sell sold sale sale subs plat serv mark cust clie busi comp pric reve user buye shop
stor prod deli supp tool soft mobi onli fran rent leas lend loan clin scho hosp coac
trai cons agen vend reta whol reci pack manu tech ride book paym fees fee orde
invo bill fund tutor lear teac cour clas ship logi stud cafe rest farm food heal
fitn gym insu repa clea laun trav tour rent hire gigs jobs recr staf nurs
""".split())

# Verbs that describe offering something to others.
OFFER_PREFIXES: Set[str] = set("""
sell sold offe prov crea buil coll conn deli matc reci tran rent lend supp host
mana ship make mak brew bake grow sort pick repa clea teac trai coac test
""".split())

AUDIENCE_PREFIXES: Set[str] = set("""
stud scho rest farm owne pati hosp fami pare kids chil shop clie cust user peop
teac comp bank clin offi team hous home cafe stor bran labs make seni elde
""".split())

FILLER = re.compile(
    r"\b(lorem ipsum|asdf|qwer(ty)?|zxcv|hjkl|test(ing)? (test|123)|just (a )?test(ing)?|"
    r"blah blah|foo ?bar|random text|idk|no idea|nothing|whatever|etc etc|"
    r"lol|lmao|haha+|ha ha|hehe+|knock knock|joke|prank)\b", re.I)

PERSONAL_GOAL = re.compile(
    r"\b(wants?|wanna|wish(es)?|dreams?|hopes?|trying|tries|aims?|plans?)\s+(to\s+)?"
    r"(be|become|being|turn into|grow into|get|getting)\s+(a|an|the)?\s*\w+|"
    r"\bhelp\s+(him|her|me|them|us|my\s+\w+)\s+(to\s+)?(be|become)\b", re.I)

FICTION = re.compile(
    r"\b(super\s?hero(es)?|super\s?power(s)?|super\s?villain|time\s?travel(l?er)?|"
    r"wizards?|magic spells?|vampires?|zombies?|dragons?|rule the world|take over the world|"
    r"become immortal|live forever|invisible cloak|teleport(ation)? (myself|him|her))\b", re.I)

KEYBOARD_ROWS = ("qwert", "werty", "asdfg", "sdfgh", "zxcvb", "xcvbn", "hjkl", "uiop", "poiu", "lkjh")

_WORD = re.compile(r"[^\W\d_]+", re.UNICODE)


@dataclass
class GateResult:
    verdict: str                      # "ok" | "vague" | "reject"
    reason: str = ""
    questions: List[str] = field(default_factory=list)
    signals: dict = field(default_factory=dict)


def words(text: str) -> List[str]:
    return [w.lower() for w in _WORD.findall(text or "")]


def _is_latin(text: str) -> bool:
    letters = [c for c in text if c.isalpha()]
    if not letters:
        return False
    latin = sum(1 for c in letters if c.isascii() or "À" <= c <= "ɏ")
    return latin / len(letters) >= 0.8


def _has_prefix(ws: Iterable[str], prefixes: Set[str]) -> bool:
    return any(w[:PREFIX] in prefixes for w in ws if len(w) >= 3 and w[:PREFIX] in prefixes)


def _gibberish_share(ws: List[str]) -> float:
    if not ws:
        return 1.0
    bad = 0
    for w in ws:
        if len(w) >= 4 and not re.search(r"[aeiouyáéíóúàèìòùäëïöü]", w):
            bad += 1
        elif any(k in w for k in KEYBOARD_ROWS):
            bad += 1
        elif len(w) >= 5 and re.search(r"(.)\1{3,}", w):
            bad += 1
    return bad / len(ws)


def clarifying_questions(missing: List[str]) -> List[str]:
    q = {
        "offering": "What will you sell or provide? Describe the product or service in one sentence.",
        "customer": "Who will pay for it or use it? Name the type of customer.",
        "problem": "What problem does this solve for that customer today?",
        "revenue": "How will it earn money (for example subscription, per-order fee, or one-time sale)?",
    }
    return [q[m] for m in missing if m in q]


def rule_check(idea: str, context: str = "") -> GateResult:
    """Screen the idea text. `context` is the other form fields (industry, customers, ...)
    and counts only as evidence of a business, never against the idea."""
    ws = words(idea)
    all_ws = ws + words(context)
    sig = {
        "business": _has_prefix(all_ws, BUSINESS_PREFIXES),
        "offer": _has_prefix(all_ws, OFFER_PREFIXES),
        "audience": _has_prefix(all_ws, AUDIENCE_PREFIXES),
    }
    base = ["offering", "customer", "problem", "revenue"]

    if not ws:
        return GateResult(REJECT, "The text has no readable words.", clarifying_questions(base), sig)

    if len(ws) >= 6 and len(set(ws)) / len(ws) < 0.4:
        return GateResult(REJECT, "The text repeats the same words, so it does not describe a business.",
                          clarifying_questions(base), sig)
    if _is_latin(idea) and _gibberish_share(ws) >= 0.4:
        return GateResult(REJECT, "The text looks like random typing, not a description of a business.",
                          clarifying_questions(base), sig)

    if FILLER.search(idea) and not (sig["business"] and sig["offer"]):
        return GateResult(REJECT, "The text looks like a placeholder or a joke, not a business idea.",
                          clarifying_questions(base), sig)

    personal = bool(PERSONAL_GOAL.search(idea)) or bool(FICTION.search(idea))
    if personal and not (sig["business"] and (sig["offer"] or sig["audience"])):
        return GateResult(
            REJECT,
            "This describes a personal goal or a fictional scenario. A startup idea needs "
            "something to sell and someone to sell it to.", clarifying_questions(base), sig)

    if _is_latin(idea) and not (sig["business"] or sig["offer"]):
        missing = ["offering"] + ([] if sig["audience"] else ["customer"]) + ["problem", "revenue"]
        return GateResult(
            VAGUE, "The text does not say what would be sold or who it is for.",
            clarifying_questions(missing), sig)

    return GateResult(OK, "", [], sig)


# ----------------------------------------------------------------------------
# Keywords and evidence relevance
# ----------------------------------------------------------------------------
def keywords(*texts: str, limit: int = 12) -> List[str]:
    """Distinct four-letter stems of the meaningful words, in order of first appearance."""
    seen: List[str] = []
    for t in texts:
        for w in words(t or ""):
            if len(w) < PREFIX or w in STOPWORDS:
                continue
            stem = w[:PREFIX]
            if stem not in seen:
                seen.append(stem)
            if len(seen) >= limit:
                return seen
    return seen


def relevance_matches(text: str, kws: List[str]) -> int:
    """How many of the idea's keyword stems appear in `text`."""
    stems = {w[:PREFIX] for w in words(text) if len(w) >= PREFIX}
    return sum(1 for k in kws if k in stems)


def needed_matches(kws: List[str], minimum: int = 2) -> int:
    return min(minimum, max(1, len(kws)))
