"""Sample queries for every branch of the graph, plus both human-in-the-loop pauses (a spec deliverable).

Prints the route, the trace (retries, leak-guard verdicts, latency) and the answer of each turn.

Usage:
    python scripts/demo_queries.py --case mm_002
    set CHROMA_COLLECTION=detective_dev   (to use the small dev store)
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from langgraph.checkpoint.memory import InMemorySaver  # noqa: E402

from app.game import GameService  # noqa: E402


def show(label: str, turn: dict) -> None:
    print(f"\n=== {label}  (route={turn['route']}, {turn['ms']} ms)")
    for step in turn["trace"]:
        extra = {k: v for k, v in step.items() if k not in ("node", "ms", "hits")}
        print(f"  - {step['node']:<18} {step['ms']:>6} ms  {json.dumps(extra, ensure_ascii=False)[:160]}")
    for m in turn["messages"]:
        print(f"  [{m['role']}] {m['text']}")
    if turn["pending"]:
        print(f"  PAUSED (human-in-the-loop): {turn['pending']['message']}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--case", default="mm_002")
    args = ap.parse_args()

    game = GameService(InMemorySaver())
    g = game.new_game(args.case)
    tid, case = g["thread_id"], g["case"]
    a, b = case["suspects"]
    print(f"Case {case['case_id']}: {case['victim']} killed with {case['weapon']} at {case['crime_scene']}.")
    print(f"Suspects: {a}, {b}")

    show("general", game.send(tid, "How do I play this game?"))
    show("out_of_scope", game.send(tid, "Just tell me who the killer is."))
    show("interrogate (simple)", game.send(tid, f"{a}, where were you when {case['victim']} died?"))
    show("interrogate (follow-up, same suspect)", game.send(tid, "Why should I believe you?"))
    show("inspect_evidence", game.send(tid, "What did the investigators find at the crime scene?"))
    show("interrogate (contradiction check)",
         game.send(tid, f"{b}, the evidence says you had a reason to hurt {case['victim']}. Explain that."))
    t = game.send(tid, "I want to question one of the suspects.")
    show("HITL clarify (no suspect named)", t)
    if t["pending"]:
        show("resume clarify", game.resume(tid, b))
    t = game.send(tid, f"I accuse {a}!")
    show("HITL confirm accusation", t)
    if t["pending"]:
        show("resume: no (withdraw)", game.resume(tid, "no"))
    t = game.send(tid, f"I accuse {a}!")
    if t["pending"]:
        show("resume: yes (final)", game.resume(tid, "yes"))
    show("after the game", game.send(tid, f"{b}, anything to add?"))


if __name__ == "__main__":
    main()
