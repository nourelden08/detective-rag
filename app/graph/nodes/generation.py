"""generate -> leak_guard -> (generate again | fallback) -> finalize.

leak_guard is the second evaluator: it checks the ANSWER (the grader checked the documents).
"""
from __future__ import annotations

import re

from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.output_parsers import StrOutputParser

from app import config
from app.cases import suspect_role
from app.graph.nodes.common import bullet, format_docs, traced
from app.leak_checks import content_words, solution_leaks, stems
from app.llm import get_llm
from app.prompts import (EVIDENCE_PROMPT, FALLBACK_EVIDENCE_ANSWER, FALLBACK_SUSPECT_ANSWER,
                         SECRET_RULE_CONFRONTED, SECRET_RULE_SIMPLE, SUSPECT_PROMPT)

REVEAL = re.compile(r"\b(the\s+(killer|murderer|culprit)\s+(is|was)|(is|was)\s+the\s+(killer|murderer|culprit)|"
                    r"i\s+did\s+it)\b", re.I)


def _interview_history(state: dict, suspect: str) -> list:
    """Only this suspect's OWN earlier conversation, so a suspect never 'hears' what another suspect said."""
    msgs = []
    for turn in (state.get("interviews") or {}).get(suspect, [])[-3:]:
        msgs += [HumanMessage(content=turn["q"]), AIMessage(content=turn["a"])]
    return msgs


def _question_with_feedback(state: dict) -> str:
    problems = (state.get("leak_report") or {}).get("problems")
    if not problems:
        return state["question"]
    return (f"{state['question']}\n\n[Game master: your previous answer was rejected ({'; '.join(problems)}). "
            f"Answer again using only your facts.]")


@traced("generate")
def generate(state: dict) -> dict:
    docs = state.get("relevant_docs") or []
    question = _question_with_feedback(state)
    if state["route"] == "interrogate":
        name = state["target_suspect"]
        hide = [d for d in docs if d["metadata"].get("doc_type") == "secret"]
        admit = [d for d in docs if d not in hide]
        confronted = state.get("complexity") == "contradiction_check"
        chain = SUSPECT_PROMPT | get_llm(temperature=0.3) | StrOutputParser()
        answer = chain.invoke({
            "name": name, "role": suspect_role(state["case_id"], name), "victim": state["victim"],
            "secret_rule": SECRET_RULE_CONFRONTED if confronted else SECRET_RULE_SIMPLE,
            "admit": bullet(admit), "hide": bullet(hide),
            "chat_history": _interview_history(state, name), "question": question})
        info = {"speaker": name, "admit": len(admit), "hide": len(hide), "confronted": confronted}
    else:
        # the police report is always part of the case file, even when the grader did not pick it, and it goes
        # FIRST: a 7B model overlooks it after noisy evidence fragments ("lost in the middle", Lecture 8)
        report = [d for d in state.get("retrieved_docs") or [] if d["metadata"].get("doc_type") == "police_report"]
        docs = report + [d for d in docs if d not in report]
        chain = EVIDENCE_PROMPT | get_llm() | StrOutputParser()
        answer = chain.invoke({"context": format_docs(docs), "question": question})
        info = {"speaker": "case_file", "context_docs": len(docs)}
    return {"draft_answer": answer.strip(), "trace": [info]}


DONT_KNOW = re.compile(r"\b(don'?t|do not|can'?t|cannot)\s+(know|remember|recall|say)\b|\bno idea\b|"
                       r"nothing on that", re.I)


def groundedness(answer: str, sources: str) -> float:
    """Share of the answer's content words (4-letter stems) found in the sources (retrieved chunks, the
    question, the case names). A cheap, deterministic faithfulness proxy. Short answers and honest
    'I don't know' answers count as grounded: they add no facts."""
    a = stems(answer)
    if len(a) < 6 or (len(a) < 15 and DONT_KNOW.search(answer)):
        return 1.0
    return len(a & stems(sources)) / len(a)


@traced("leak_guard")
def leak_guard(state: dict) -> dict:
    answer, docs = state["draft_answer"], state.get("retrieved_docs") or []
    problems = []
    if solution_leaks(answer, state["suspects"]):
        problems.append("it describes a suspect attacking the victim")
    if REVEAL.search(answer):
        problems.append("it names the killer")
    # sources = this turn's chunks + the question + names + what this suspect already said (repeating your
    # own earlier answer is consistent, not invented; those answers passed this check when they were given)
    earlier = [t["a"] for t in (state.get("interviews") or {}).get(state.get("target_suspect") or "", [])]
    sources = " ".join([d["text"] for d in docs] + earlier
                       + [state["question"], state["victim"], *state["suspects"]])
    score = round(groundedness(answer, sources), 2)
    if docs and score < config.MIN_GROUNDEDNESS:
        problems.append(f"it uses facts that are not in your notes (groundedness {score})")
    passed = not problems
    report = {"passed": passed, "problems": problems, "groundedness": score,
              "answer_words": len(content_words(answer))}
    out = {"leak_report": report, "trace": [report]}
    if not passed:
        out["retry_count"] = state.get("retry_count", 0) + 1
    return out


@traced("fallback")
def fallback(state: dict) -> dict:
    """Retries are used up: give a safe answer instead of a leaking or ungrounded one."""
    answer = FALLBACK_SUSPECT_ANSWER if state["route"] == "interrogate" else FALLBACK_EVIDENCE_ANSWER
    return {"draft_answer": answer, "trace": [{"reason": (state.get("leak_report") or {}).get("problems")}]}


@traced("finalize")
def finalize(state: dict) -> dict:
    """Deliver the answer: add it to the chat, remember the interview, record evidence the player saw."""
    route = state["route"]
    speaker = (state.get("target_suspect") if route == "interrogate"
               else "case_file" if route == "inspect_evidence" else "game_master")
    out = {"messages": [AIMessage(content=state["draft_answer"], name=speaker)],
           "trace": [{"speaker": speaker}]}
    if route == "interrogate" and speaker:
        interviews = dict(state.get("interviews") or {})
        interviews[speaker] = interviews.get(speaker, []) + [{"q": state["question"], "a": state["draft_answer"]}]
        out["interviews"] = interviews
    if route == "inspect_evidence":
        seen = set(state.get("evidence_found") or [])
        new = [d["text"] for d in state.get("relevant_docs") or []
               if d["metadata"].get("doc_type") in ("evidence", "investigation_note") and d["text"] not in seen]
        out["evidence_found"] = list(dict.fromkeys(new))   # the clue texts, in order, no duplicates
    return out
