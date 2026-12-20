"""Assemble the LangGraph: StateGraph + nodes + (conditional) edges + a checkpointer.

The checkpointer saves the state after every node, keyed by thread_id (= one game). That is what makes
interrupt() work: the graph stops, the state is saved, and Command(resume=...) continues from the same
node later, even after a server restart (SqliteSaver writes to data/checkpoints.sqlite).
"""
from __future__ import annotations

import sqlite3

from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph

from app import config
from app.graph import edges
from app.graph.nodes import (cancel_accusation, clarify, confirm_accusation, fallback, finalize, game_over,
                             general_chat, generate, grade_docs, judge_accusation, leak_guard, refuse,
                             retrieve, rewrite_query, router)
from app.graph.state import GameState


def build_graph(checkpointer=None):
    g = StateGraph(GameState)

    for name, fn in [("router", router), ("clarify", clarify), ("retrieve", retrieve),
                     ("grade_docs", grade_docs), ("rewrite_query", rewrite_query), ("generate", generate),
                     ("leak_guard", leak_guard), ("fallback", fallback), ("finalize", finalize),
                     ("confirm_accusation", confirm_accusation), ("judge_accusation", judge_accusation),
                     ("cancel_accusation", cancel_accusation), ("general_chat", general_chat),
                     ("refuse", refuse), ("game_over", game_over)]:
        g.add_node(name, fn)

    g.add_conditional_edges(START, edges.route_entry, ["router", "game_over"])
    g.add_conditional_edges("router", edges.route_after_router,
                            ["clarify", "retrieve", "confirm_accusation", "general_chat", "refuse"])
    g.add_conditional_edges("clarify", edges.route_after_clarify,
                            ["clarify", "retrieve", "confirm_accusation"])
    g.add_edge("retrieve", "grade_docs")
    g.add_conditional_edges("grade_docs", edges.route_after_grading, ["generate", "rewrite_query"])
    g.add_edge("rewrite_query", "retrieve")
    g.add_edge("generate", "leak_guard")
    g.add_conditional_edges("leak_guard", edges.route_after_leak_guard, ["finalize", "generate", "fallback"])
    g.add_edge("fallback", "finalize")
    g.add_conditional_edges("confirm_accusation", edges.route_after_confirm,
                            ["judge_accusation", "cancel_accusation"])
    for last in ["finalize", "judge_accusation", "cancel_accusation", "general_chat", "refuse", "game_over"]:
        g.add_edge(last, END)

    return g.compile(checkpointer=checkpointer or InMemorySaver())


def sqlite_checkpointer():
    """Persistent checkpointer: paused games survive a server restart."""
    from langgraph.checkpoint.sqlite import SqliteSaver

    config.CHECKPOINT_DB.parent.mkdir(parents=True, exist_ok=True)
    return SqliteSaver(sqlite3.connect(str(config.CHECKPOINT_DB), check_same_thread=False))
