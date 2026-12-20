"""The shared, typed state that flows through the LangGraph (Lecture 10: "a central, typed state object
... tracking a user query, retrieved documents, grader verdicts, retry counts, and the final response").

Fields with a reducer (Annotated[..., reducer]) are APPENDED to; all other fields are overwritten by
the node that returns them. Per-turn fields are reset by the router at the start of every turn.
"""
from __future__ import annotations

import operator
from typing import Annotated, Literal, Optional, TypedDict

from langchain_core.messages import AnyMessage
from langgraph.graph.message import add_messages

Route = Literal["interrogate", "inspect_evidence", "accuse", "general", "out_of_scope"]


class GameState(TypedDict, total=False):
    # --- whole game (kept across turns by the checkpointer) ---
    case_id: str
    suspects: list[str]
    victim: str
    messages: Annotated[list[AnyMessage], add_messages]   # chat history shown in the UI
    evidence_found: Annotated[list[str], operator.add]    # clues (evidence texts) the player has seen
    interviews: dict[str, list[dict]]   # per-suspect Q&A memory: a suspect never hears the other's answers
    phase: Literal["investigating", "solved", "failed"]

    # --- one turn ---
    question: str                       # the player's latest input
    route: Route                        # router decision
    target_suspect: Optional[str]       # who is being questioned / accused
    complexity: Literal["simple", "contradiction_check"]
    query: str                          # search query (rewritten by the self-correction loop)
    retrieved_docs: list[dict]          # {"id", "text", "metadata"} of the retrieved chunks
    relevant_docs: list[dict]           # the chunks the grader kept
    retry_count: int                    # shared by rewrite_query and regenerate (max config.MAX_RETRIES)
    draft_answer: str
    leak_report: dict                   # leak_guard verdict: {"passed", "problems", "groundedness"}
    accusation: Optional[str]
    verdict: Optional[dict]             # result of judge_accusation
    trace: Annotated[list[dict], operator.add]   # every node logs one step here (shown live in the UI)
