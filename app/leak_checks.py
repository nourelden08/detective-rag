"""Deterministic text checks shared by the data pipeline and (later) the game's leak_guard node.

    split_sentences(paragraph)      story paragraph -> sentences (keeps quotes together)
    solution_leaks(text, suspects)  True if a suspect (or "I") is the doer of a violent act
    overlap(small, big)             share of `small`'s content words found in `big`
    ungrounded(fact, story_stems)   cheap lexical grounding test against the source story

All rules are regex/lexical on purpose: fast, explainable, and testable without an LLM.
"""
from __future__ import annotations

import re

# An active violent act ("Ana ... used them to subdue Mack"). The verb is skipped when it is
#   passive or a noun   "Mack was killed", "before the murder", "in shock about Mack's murder"
#   negated             "I didn't kill him", "that doesn't mean I killed him"
#   motive/means talk   "had a motive to kill X", "the knife used to kill X"
# but "Ana used them to subdue Mack" still counts (an object sits between "used" and "to").
VIOLENT = re.compile(r"\b(kill\w*|murder\w*|stabb?\w*|strangl\w*|poison\w*|shot|shoot\w*|subdu\w*|attack\w*|"
                     r"struck|strike\w*|bludgeon\w*|smash\w*|bash\w*|hit)\b", re.I)
PASSIVE = re.compile(r"(\b(was|were|been|being|get|got|the|a|an|of|his|her|their|my|your)|\w['’]s)\s+$", re.I)
NEGATION = re.compile(r"(\bnot|\bnever|n't)\s+(\w+\s+){0,2}$", re.I)
INFINITIVE = re.compile(r"(\b(motive|means|opportunity|reason|chance|wanted|wants|want|threatened|planned|plans|"
                        r"intended|tried|desire)\s+(\w+\s+){0,2}to|\bused\s+to)\s+$", re.I)

STOP = set("the a an and or but of to in on at for with from by that this was were is are be been had has have "
           "his her him she he they them their it its as not did does do about after before when while who "
           "which what would could also into than then there knows know motive means opportunity hidden "
           "often series leading recently get rid seen frequently suspect victim".split())

# Sentence end: . ! ? or … optionally followed by a closing quote, then a capital or opening quote.
# (Two fixed-width look-behinds, because Python's re does not allow variable-width ones.)
_SENT_END = re.compile(r"(?<=[.!?…])\s+(?=[\"“‘']?[A-Z])|(?<=[.!?…][\"”’'])\s+(?=[\"“‘']?[A-Z])")


def split_sentences(paragraph: str, min_words: int = 6) -> list[str]:
    """Split a paragraph into sentences; fragments shorter than `min_words` are glued to the previous one
    (dialogue like '"Yeah," he said.' is not useful on its own)."""
    out: list[str] = []
    for s in _SENT_END.split(paragraph.strip()):
        s = s.strip()
        if not s:
            continue
        if out and len(s.split()) < min_words:
            out[-1] += " " + s
        else:
            out.append(s)
    if len(out) > 1 and len(out[0].split()) < min_words:  # a short first fragment joins the next one
        out[1] = out[0] + " " + out[1]
        out.pop(0)
    return out


def content_words(text: str) -> set[str]:
    return {w for w in re.findall(r"[a-z]+", text.lower()) if len(w) > 2 and w not in STOP}


def overlap(small: str, big: str) -> float:
    """Share of `small`'s content words that also appear in `big`."""
    a = content_words(small)
    return len(a & content_words(big)) / len(a) if a else 0.0


def stems(text: str) -> set[str]:
    # crude 4-letter prefix stemming, so "jealous" matches "jealousy" and "arguments" matches "arguing"
    return {w[:4] for w in content_words(text)}


def ungrounded(fact: str, story_stems: set[str], threshold: float = 0.5) -> bool:
    """Most content words of a fact must occur in the story (catches invented details)."""
    s = stems(fact)
    return len(s) >= 3 and len(s & story_stems) / len(s) < threshold


def solution_leaks(text: str, suspects: list[str]) -> bool:
    """True if a sentence has a suspect (or 'I') as the doer of a violent act."""
    doers = [n.split()[0] for n in suspects] + ["I"]
    for sentence in re.split(r"(?<=[.!?])\s+", text):
        if not any(re.search(rf"\b{re.escape(d)}\b", sentence) for d in doers):
            continue
        for m in VIOLENT.finditer(sentence):
            before = sentence[: m.start()]
            if PASSIVE.search(before) or NEGATION.search(before) or INFINITIVE.search(before):
                continue
            return True
    return False
