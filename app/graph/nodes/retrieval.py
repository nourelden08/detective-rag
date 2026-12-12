"""retrieve -> grade_docs -> (rewrite_query -> retrieve)*: the iterative self-correction loop.

retrieve is where "who knows what" is enforced: the Chroma metadata filter only lets a suspect see their
own chunks plus public ones. Nothing that is filtered out can ever reach the generator.
"""
from __future__ import annotations

from langchain_core.output_parsers import StrOutputParser

from app import config
from app.graph.nodes.common import doc_to_dict, format_docs, traced
from app.graph.schemas import grade_schema
from app.llm import get_llm, get_vectorstore
from app.prompts import GRADER_PROMPT, REWRITE_PROMPT


def knowledge_filter(state: dict) -> dict:
    """Chroma filter for the current route (the core of the design)."""
    case = {"case_id": state["case_id"]}
    if state["route"] == "interrogate":
        visible = [state["target_suspect"], "public"]       # a suspect knows their own facts + public ones
    else:
        visible = ["evidence_locker", "public"]             # the case file: evidence + notes
    return {"$and": [case, {"visible_to": {"$in": visible}}]}


@traced("retrieve")
def retrieve(state: dict) -> dict:
    k = config.TOP_K_COMPLEX if state.get("complexity") == "contradiction_check" else config.TOP_K_SIMPLE
    flt = knowledge_filter(state)
    retriever = get_vectorstore().as_retriever(search_kwargs={"k": k, "filter": flt})
    docs = [doc_to_dict(d) for d in retriever.invoke(state["query"])]
    if state["route"] == "inspect_evidence":
        # the case file always contains the police report (public); similarity alone often ranks it below
        # the evidence items, so "show me the police report" found nothing in the first evaluation run
        got = get_vectorstore().get(where={"$and": [{"case_id": state["case_id"]}, {"doc_type": "police_report"}]})
        ids = {d["id"] for d in docs}
        docs += [{"id": i, "text": t, "metadata": m}
                 for i, t, m in zip(got["ids"], got["documents"], got["metadatas"]) if i not in ids]
    return {"retrieved_docs": docs,
            "trace": [{"query": state["query"], "k": k, "visible_to": flt["$and"][1]["visible_to"]["$in"],
                       "hits": [d["id"] for d in docs]}]}


@traced("grade_docs")
def grade_docs(state: dict) -> dict:
    """Evaluator node: an LLM grades every retrieved chunk as relevant or not."""
    docs = state["retrieved_docs"]
    if not docs:
        return {"relevant_docs": [], "trace": [{"relevant": 0, "of": 0}]}
    chain = GRADER_PROMPT | get_llm().with_structured_output(grade_schema(len(docs)))
    speaker = state["target_suspect"] if state["route"] == "interrogate" else "the case file"
    grades = chain.invoke({"question": state["question"], "speaker": speaker,
                           "documents": "\n".join(f"[d{i}] {d['text']}" for i, d in enumerate(docs)),
                           "ids": ", ".join(f"d{i}" for i in range(len(docs)))})
    relevant = [d for i, d in enumerate(docs) if getattr(grades, f"d{i}") == "yes"]
    return {"relevant_docs": relevant,
            "trace": [{"relevant": len(relevant), "of": len(docs), "threshold": config.MIN_RELEVANT,
                       "passed": len(relevant) >= config.MIN_RELEVANT}]}


@traced("rewrite_query")
def rewrite_query(state: dict) -> dict:
    chain = REWRITE_PROMPT | get_llm() | StrOutputParser()
    new_query = chain.invoke({"question": state["question"], "query": state["query"]}).strip().strip('"')
    retry = state.get("retry_count", 0) + 1
    return {"query": new_query or state["question"], "retry_count": retry,
            "trace": [{"old_query": state["query"], "new_query": new_query, "retry": retry,
                       "max": config.MAX_RETRIES}]}


__all__ = ["retrieve", "grade_docs", "rewrite_query", "knowledge_filter", "format_docs"]
