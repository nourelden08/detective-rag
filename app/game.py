"""Game service: the only thing the web server talks to. One game = one LangGraph thread (thread_id).

new_game()  -> creates the thread with the public case info
send()      -> runs one player turn through the graph
resume()    -> answers a human-in-the-loop pause (Command(resume=...))
Every call returns a "turn" dict: new messages, the trace of this turn, and the pending pause (if any).
"""
from __future__ import annotations

import time
import uuid

from langchain_core.messages import AIMessage, HumanMessage
from langgraph.types import Command

from app.cases import get_case
from app.graph.builder import build_graph, sqlite_checkpointer


class GameService:
    def __init__(self, checkpointer=None):
        self.graph = build_graph(checkpointer if checkpointer is not None else sqlite_checkpointer())

    @staticmethod
    def _cfg(thread_id: str) -> dict:
        return {"configurable": {"thread_id": thread_id}}

    def new_game(self, case_id: str) -> dict:
        case = get_case(case_id)
        thread_id = f"{case_id}-{uuid.uuid4().hex[:8]}"
        init = {"case_id": case_id, "suspects": case["suspects"], "victim": case["victim"],
                "phase": "investigating", "interviews": {}, "evidence_found": [], "trace": [],
                "messages": [AIMessage(content=case["police_report"], name="police_report")]}
        # store the initial state as if the last finished node had produced it; the next invoke starts at START
        self.graph.update_state(self._cfg(thread_id), init, as_node="finalize")
        return {"thread_id": thread_id, **self.status(thread_id)}

    def status(self, thread_id: str) -> dict:
        snap = self.graph.get_state(self._cfg(thread_id))
        v = snap.values
        pending = [i.value for i in snap.interrupts] if snap.interrupts else []
        return {"case": get_case(v["case_id"]), "phase": v.get("phase"),
                "evidence_found": v.get("evidence_found", []),
                "verdict": v.get("verdict"), "pending": pending[0] if pending else None,
                "history": [_msg(m) for m in v.get("messages", [])]}

    def _run(self, thread_id: str, payload) -> dict:
        cfg = self._cfg(thread_id)
        before = self.graph.get_state(cfg).values
        n_trace, n_msgs = len(before.get("trace", [])), len(before.get("messages", []))
        t0 = time.perf_counter()
        self.graph.invoke(payload, cfg)
        after = self.graph.get_state(cfg).values
        turn = {"trace": after.get("trace", [])[n_trace:],
                "messages": [_msg(m) for m in after.get("messages", [])[n_msgs:]],
                "route": after.get("route"), "ms": round((time.perf_counter() - t0) * 1000)}
        status = self.status(thread_id)
        status.pop("history")
        status.pop("case")
        return {**turn, **status}

    def stream(self, thread_id: str, text: str | None = None, answer: str | None = None):
        """Like send()/resume(), but yields events while the graph runs, so the UI can light up each node
        live: {"type": "step"} per node, {"type": "message"} per reply, and finally {"type": "done"}."""
        pending = self.status(thread_id)["pending"]
        if text is not None and pending:
            raise ValueError("The game is waiting for your answer to a question first.")
        if answer is not None and not pending:
            raise ValueError("Nothing to answer: the game is not paused.")
        payload = (Command(resume=answer) if answer is not None
                   else {"question": text, "messages": [HumanMessage(content=text)]})
        cfg, t0 = self._cfg(thread_id), time.perf_counter()
        for chunk in self.graph.stream(payload, cfg, stream_mode="updates"):
            for node, update in chunk.items():
                if node.startswith("__") or not update:
                    continue
                for step in update.get("trace", []):
                    yield {"type": "step", "step": step}
                for m in update.get("messages", []):
                    yield {"type": "message", "message": _msg(m)}
        status = self.status(thread_id)
        status.pop("history")
        status.pop("case")
        route = self.graph.get_state(cfg).values.get("route")
        yield {"type": "done", "route": route, "ms": round((time.perf_counter() - t0) * 1000), **status}

    def send(self, thread_id: str, text: str) -> dict:
        if self.status(thread_id)["pending"]:
            raise ValueError("The game is waiting for your answer to a question first.")
        return self._run(thread_id, {"question": text, "messages": [HumanMessage(content=text)]})

    def resume(self, thread_id: str, answer: str) -> dict:
        if not self.status(thread_id)["pending"]:
            raise ValueError("Nothing to answer: the game is not paused.")
        return self._run(thread_id, Command(resume=answer))


def _msg(m) -> dict:
    role = "player" if isinstance(m, HumanMessage) else (getattr(m, "name", None) or "game_master")
    return {"role": role, "text": m.content}
