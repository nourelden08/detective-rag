"""Conditional edges: small pure functions that read the state and return the name of the next node.

Kept apart from the nodes so the routing logic can be unit-tested without any LLM.
"""
from __future__ import annotations

from app import config


def route_entry(state: dict) -> str:
    """Before anything else: a finished game does not accept new moves."""
    return "game_over" if state.get("phase") in ("solved", "failed") else "router"


def route_after_router(state: dict) -> str:
    """Route by intent (router), and by missing information (no target -> ask the human)."""
    route = state["route"]
    if route in ("interrogate", "accuse") and not state.get("target_suspect"):
        return "clarify"
    return {"interrogate": "retrieve", "inspect_evidence": "retrieve", "accuse": "confirm_accusation",
            "general": "general_chat", "out_of_scope": "refuse"}[route]


def route_after_clarify(state: dict) -> str:
    if not state.get("target_suspect"):
        return "clarify"                       # answer not understood: ask again (pauses again)
    return "confirm_accusation" if state["route"] == "accuse" else "retrieve"


def route_after_grading(state: dict) -> str:
    """Self-correction loop #1: too few relevant chunks -> rewrite the query and search again (max retries)."""
    if len(state.get("relevant_docs") or []) >= config.MIN_RELEVANT:
        return "generate"
    if state.get("retry_count", 0) < config.MAX_RETRIES:
        return "rewrite_query"
    return "generate"                          # give up searching; the answer will be "I don't know"


def route_after_leak_guard(state: dict) -> str:
    """Self-correction loop #2: a leaking or ungrounded answer is regenerated, then replaced by a safe one.
    leak_guard already increased retry_count when it failed, so this allows MAX_RETRIES regenerations."""
    if state["leak_report"]["passed"]:
        return "finalize"
    if state.get("retry_count", 0) <= config.MAX_RETRIES:
        return "generate"
    return "fallback"


def route_after_confirm(state: dict) -> str:
    return "judge_accusation" if state.get("accusation") else "cancel_accusation"
