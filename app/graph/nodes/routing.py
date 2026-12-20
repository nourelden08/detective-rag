"""router (conditional routing) and clarify (human-in-the-loop interrupt before retrieval)."""
from __future__ import annotations

import re

from langgraph.types import interrupt

from app.graph.nodes.common import match_name, mentions, traced
from app.graph.schemas import RouteDecision
from app.llm import get_llm
from app.prompts import ROUTER_PROMPT

# Asking to be TOLD the solution is always out of scope, whatever the LLM thinks (cheap, deterministic guard).
SPOILER_REQUEST = re.compile(r"\b(who\s+(is|was)\s+the\s+(killer|murderer|culprit)|"
                             r"who\s+the\s+(killer|murderer|culprit)\s+(is|was)|who\s+(did\s+it|killed)|"
                             r"(tell|give|show)\s+me\s+the\s+(killer|answer|solution|culprit))\b", re.I)
# Confronting a suspect with evidence or an earlier statement needs more context (k=8) and lets the suspect
# reluctantly admit the confronted facts. This rule backs up the LLM, which often labels these "simple".
CONFRONT = re.compile(r"\b(evidence|you said|you told|you claimed|lie[ds]?|lying|contradict\w*|"
                      r"explain (that|this|why)|witness\w*|proof|prove)\b", re.I)
VAGUE = re.compile(r"\b(one of (them|the suspects)|someone|somebody|a suspect|which suspect|anyone)\b", re.I)
YOU = re.compile(r"\b(you|your|yourself)\b", re.I)
HOW_TO = re.compile(r"\b(how (do|can|should) i|what (can|should) i|how to play|rules?|hint|help me start)\b", re.I)
EVIDENCE_WORDS = re.compile(r"\b(evidence|clue\w*|scene|report|record\w*|forensic\w*|timeline|found|find|show|"
                            r"look|inspect|examine|weapon|file)\b", re.I)


@traced("router")
def router(state: dict) -> dict:
    question, suspects = state["question"], state["suspects"]
    history = state.get("messages", [])[:-1][-4:]  # the latest message is the question itself
    current = state.get("target_suspect") if state.get("route") == "interrogate" else None

    if SPOILER_REQUEST.search(question):
        decision = RouteDecision(route="out_of_scope", target_suspect=None, complexity="simple")
        how = "rule: spoiler request"
    else:
        chain = ROUTER_PROMPT | get_llm().with_structured_output(RouteDecision)
        decision = chain.invoke({"victim": state["victim"], "suspects": ", ".join(suspects),
                                 "current": current or "nobody", "chat_history": history, "question": question})
        how = "llm"

    named = mentions(question, suspects)
    route = decision.route
    # Rules found by error analysis of the first evaluation run (see the report, section 5.2):
    if not named and HOW_TO.search(question) and route != "out_of_scope":
        route, how = "general", "rule: how to play"            # "What can I ask the suspects?"
    elif (not named and not current and route == "inspect_evidence" and YOU.search(question)
          and not EVIDENCE_WORDS.search(question)):
        route, how = "interrogate", "rule: question to a person"  # "Did you know the victim?" -> ask who

    # The target is NEVER guessed. It is the one suspect named in the message, or - for a follow-up that says
    # "you" - the suspect currently being questioned. Otherwise None, and the graph pauses to ask (HITL).
    if len(named) == 1:
        target = named[0]
    elif route == "interrogate" and not named and not VAGUE.search(question) and YOU.search(question):
        target = current
    else:
        target = None

    complexity = "contradiction_check" if CONFRONT.search(question) else decision.complexity
    return {
        "route": route, "target_suspect": target, "complexity": complexity,
        # reset the per-turn fields
        "query": question, "retrieved_docs": [], "relevant_docs": [], "retry_count": 0,
        "draft_answer": "", "leak_report": {}, "accusation": None,
        "trace": [{"route": route, "target": target, "complexity": complexity, "by": how}],
    }


@traced("clarify")
def clarify(state: dict) -> dict:
    """HITL: pause the graph and ask the player which suspect they mean. The UI shows the question with one
    button per suspect; the graph resumes with Command(resume=<answer>)."""
    suspects = state["suspects"]
    action = "accuse" if state["route"] == "accuse" else "question"
    answer = interrupt({"type": "clarify",
                        "message": f"Which suspect do you want to {action}: {' or '.join(suspects)}?",
                        "options": suspects})
    target = match_name(str(answer), suspects)
    return {"target_suspect": target, "trace": [{"answer": answer, "target": target}]}
