"""general_chat (how to play) and refuse (out of scope / "just tell me the killer"): no retrieval needed."""
from __future__ import annotations

from langchain_core.messages import AIMessage
from langchain_core.output_parsers import StrOutputParser

from app.graph.nodes.common import traced
from app.llm import get_llm
from app.prompts import GENERAL_PROMPT, REFUSE_MESSAGE


@traced("general_chat")
def general_chat(state: dict) -> dict:
    chain = GENERAL_PROMPT | get_llm(temperature=0.3) | StrOutputParser()
    answer = chain.invoke({"suspects": ", ".join(state["suspects"]),
                           "chat_history": state.get("messages", [])[:-1][-4:], "question": state["question"]})
    return {"messages": [AIMessage(content=answer.strip(), name="game_master")], "trace": [{}]}


@traced("refuse")
def refuse(state: dict) -> dict:
    return {"messages": [AIMessage(content=REFUSE_MESSAGE, name="game_master")], "trace": [{}]}


@traced("game_over")
def game_over(state: dict) -> dict:
    return {"messages": [AIMessage(content="This case is closed. Start a new case to play again.",
                                   name="game_master")], "trace": [{}]}
