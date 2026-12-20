"""Web server (FastAPI). Serves the game page and a small JSON API on top of GameService.

Run locally:
    python -m app.server                      -> http://localhost:8000
or  uvicorn app.server:app --host 0.0.0.0 --port 8000   (for a deployment)
"""
from __future__ import annotations

import json
import os
import threading
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, PlainTextResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from app import config
from app.cases import list_cases
from app.game import GameService
from app.graph.builder import build_graph

WEB = Path(__file__).resolve().parent / "web"

app = FastAPI(title="Detective RAG", version="1.0")
app.mount("/static", StaticFiles(directory=WEB), name="static")

_game: GameService | None = None
_lock = threading.Lock()   # one local 7B model: run one graph turn at a time


def game() -> GameService:
    global _game
    if _game is None:
        _game = GameService()
    return _game


class NewGame(BaseModel):
    case_id: str


class Message(BaseModel):
    text: str


class Answer(BaseModel):
    answer: str


@app.get("/")
def index():
    return FileResponse(WEB / "index.html")


@app.get("/api/health")
def health():
    return {"ok": True, "model": config.OLLAMA_MODEL, "collection": config.COLLECTION}


@app.get("/api/cases")
def cases():
    return list_cases()


@app.get("/api/graph", response_class=PlainTextResponse)
def graph_diagram():
    """Mermaid source of the LangGraph, drawn by LangGraph itself (shown in the UI and the README)."""
    return build_graph().get_graph().draw_mermaid()


@app.post("/api/games")
def new_game(body: NewGame):
    try:
        return game().new_game(body.case_id)
    except KeyError:
        raise HTTPException(404, f"Unknown case {body.case_id}")


def _known(thread_id: str) -> None:
    if not game().graph.get_state(game()._cfg(thread_id)).values:
        raise HTTPException(404, "Unknown game")


@app.get("/api/games/{thread_id}")
def get_game(thread_id: str):
    _known(thread_id)
    return game().status(thread_id)


@app.post("/api/games/{thread_id}/messages")
def send(thread_id: str, body: Message):
    _known(thread_id)
    if not body.text.strip():
        raise HTTPException(400, "Empty message")
    with _lock:
        try:
            return game().send(thread_id, body.text.strip())
        except ValueError as e:
            raise HTTPException(409, str(e))


@app.post("/api/games/{thread_id}/resume")
def resume(thread_id: str, body: Answer):
    _known(thread_id)
    with _lock:
        try:
            return game().resume(thread_id, body.answer)
        except ValueError as e:
            raise HTTPException(409, str(e))


def _ndjson(events):
    """Stream graph events as newline-delimited JSON (one graph turn at a time on the local model)."""
    with _lock:
        try:
            for event in events:
                yield json.dumps(event, ensure_ascii=False) + "\n"
        except ValueError as e:
            yield json.dumps({"type": "error", "message": str(e)}) + "\n"
        except Exception as e:  # e.g. Ollama not running
            yield json.dumps({"type": "error", "message": f"The game engine failed: {e}"}) + "\n"


@app.post("/api/games/{thread_id}/stream")
def send_stream(thread_id: str, body: Message):
    """Live version of /messages: the UI shows each LangGraph node as soon as it finishes."""
    _known(thread_id)
    if not body.text.strip():
        raise HTTPException(400, "Empty message")
    return StreamingResponse(_ndjson(game().stream(thread_id, text=body.text.strip())),
                             media_type="application/x-ndjson")


@app.post("/api/games/{thread_id}/resume/stream")
def resume_stream(thread_id: str, body: Answer):
    _known(thread_id)
    return StreamingResponse(_ndjson(game().stream(thread_id, answer=body.answer)),
                             media_type="application/x-ndjson")


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("app.server:app", host=os.getenv("HOST", "127.0.0.1"), port=int(os.getenv("PORT", "8000")))
