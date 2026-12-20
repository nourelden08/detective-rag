"""confirm_accusation (human-in-the-loop) and judge_accusation (the only code that reads the solution)."""
from __future__ import annotations

import json

from langchain_core.messages import AIMessage
from langgraph.types import interrupt

from app import config
from app.graph.nodes.common import traced


def _solution(case_id: str) -> dict:
    for line in config.SOLUTIONS_FILE.read_text(encoding="utf-8").splitlines():
        if line.strip():
            row = json.loads(line)
            if row["case_id"] == case_id:
                return row
    raise KeyError(case_id)


@traced("confirm_accusation")
def confirm_accusation(state: dict) -> dict:
    """HITL: a final accusation cannot be undone, so the graph pauses and the player must confirm."""
    target = state["target_suspect"]
    answer = interrupt({"type": "confirm",
                        "message": f"Final accusation: {target} killed {state['victim']}. "
                                   f"This cannot be undone. Are you sure?",
                        "options": ["yes", "no"]})
    confirmed = str(answer).strip().lower() in {"yes", "y", "true", "confirm"}
    return {"accusation": target if confirmed else None,
            "trace": [{"target": target, "confirmed": confirmed}]}


@traced("judge_accusation")
def judge_accusation(state: dict) -> dict:
    culprit = _solution(state["case_id"])["culprit"]
    correct = state["accusation"] == culprit
    text = (f"Case closed! {culprit} was the killer. Well done, detective." if correct else
            f"Wrong. {state['accusation']} was innocent; the killer was {culprit}. The case is lost.")
    return {"verdict": {"accused": state["accusation"], "culprit": culprit, "correct": correct},
            "phase": "solved" if correct else "failed",
            "messages": [AIMessage(content=text, name="game_master")],
            "trace": [{"correct": correct}]}


@traced("cancel_accusation")
def cancel_accusation(state: dict) -> dict:
    return {"messages": [AIMessage(content="Accusation withdrawn. Keep investigating.", name="game_master")],
            "trace": [{}]}
