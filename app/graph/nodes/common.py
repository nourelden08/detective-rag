"""Helpers shared by the nodes."""
from __future__ import annotations

import functools
import re
import time
from typing import Callable

from langchain_core.documents import Document


def traced(node_name: str) -> Callable:
    """Decorator: every node returns {"trace": [{"node": ..., ...}]}; this adds the node name and its latency
    in ms. The UI shows the trace live, and the evaluation uses the latencies per route."""
    def wrap(fn: Callable) -> Callable:
        @functools.wraps(fn)
        def inner(state: dict) -> dict:
            t0 = time.perf_counter()
            out = fn(state) or {}
            step = {"node": node_name, **(out.get("trace") or [{}])[0],
                    "ms": round((time.perf_counter() - t0) * 1000)}
            out["trace"] = [step]
            return out
        return inner
    return wrap


def doc_to_dict(doc: Document) -> dict:
    return {"id": doc.id, "text": doc.page_content, "metadata": dict(doc.metadata)}


SOURCE_LABEL = {"police_report": "police report", "briefing": "case briefing", "evidence": "evidence",
                "investigation_note": "investigation note", "timeline": "timeline"}


def format_docs(docs: list[dict]) -> str:
    """Same idea as format_docs in the course notebook: one numbered line per chunk, with a source tag
    (Lecture 8, prompt augmentation). Without the tag the model did not recognise the police report."""
    return "\n".join(f"[{i + 1}] ({SOURCE_LABEL.get(d['metadata'].get('doc_type'), 'note')}) {d['text']}"
                     for i, d in enumerate(docs)) or "(nothing)"


def bullet(docs: list[dict]) -> str:
    return "\n".join(f"- {d['text']}" for d in docs) or "- (nothing)"


def mentions(text: str, suspects: list[str]) -> list[str]:
    """Suspects named in a text: whole-word, case-insensitive match on the first name
    (so the victim "Mack" does not match the suspect "Mackenzie")."""
    return [s for s in suspects if re.search(rf"\b{re.escape(s.split()[0])}\b", text, re.I)]


def match_name(value: str | None, suspects: list[str]) -> str | None:
    """Map a model's or a user's free-text answer to an exact suspect name, or None."""
    if not value:
        return None
    named = mentions(value, suspects)
    return named[0] if len(named) == 1 else None
