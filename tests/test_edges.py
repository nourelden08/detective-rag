"""Unit tests for the conditional edges and the knowledge filter (no LLM, no vector store needed)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from app import config  # noqa: E402
from app.graph import edges  # noqa: E402
from app.graph.nodes.common import match_name, mentions  # noqa: E402
from app.graph.nodes.retrieval import knowledge_filter  # noqa: E402

SUSPECTS = ["Mackenzie", "Ana"]


def test_entry_blocks_finished_game():
    assert edges.route_entry({"phase": "solved"}) == "game_over"
    assert edges.route_entry({"phase": "investigating"}) == "router"


def test_router_edges():
    assert edges.route_after_router({"route": "interrogate", "target_suspect": None}) == "clarify"
    assert edges.route_after_router({"route": "accuse", "target_suspect": None}) == "clarify"
    assert edges.route_after_router({"route": "interrogate", "target_suspect": "Ana"}) == "retrieve"
    assert edges.route_after_router({"route": "accuse", "target_suspect": "Ana"}) == "confirm_accusation"
    assert edges.route_after_router({"route": "inspect_evidence"}) == "retrieve"
    assert edges.route_after_router({"route": "general"}) == "general_chat"
    assert edges.route_after_router({"route": "out_of_scope"}) == "refuse"


def test_grading_loop_stops_at_max_retries():
    assert edges.route_after_grading({"relevant_docs": [{}], "retry_count": 0}) == "generate"
    assert edges.route_after_grading({"relevant_docs": [], "retry_count": 0}) == "rewrite_query"
    assert edges.route_after_grading({"relevant_docs": [], "retry_count": config.MAX_RETRIES}) == "generate"


def test_leak_guard_loop_stops_at_max_retries():
    ok, bad = {"passed": True}, {"passed": False}
    assert edges.route_after_leak_guard({"leak_report": ok, "retry_count": 5}) == "finalize"
    assert edges.route_after_leak_guard({"leak_report": bad, "retry_count": 1}) == "generate"
    assert edges.route_after_leak_guard({"leak_report": bad, "retry_count": config.MAX_RETRIES + 1}) == "fallback"


def test_confirm_edges():
    assert edges.route_after_confirm({"accusation": "Ana"}) == "judge_accusation"
    assert edges.route_after_confirm({"accusation": None}) == "cancel_accusation"


def test_knowledge_filter_partitions_by_suspect():
    f = knowledge_filter({"case_id": "mm_000", "route": "interrogate", "target_suspect": "Ana"})
    assert f == {"$and": [{"case_id": "mm_000"}, {"visible_to": {"$in": ["Ana", "public"]}}]}
    f = knowledge_filter({"case_id": "mm_000", "route": "inspect_evidence"})
    assert f["$and"][1]["visible_to"]["$in"] == ["evidence_locker", "public"]


def test_name_matching_does_not_confuse_victim_and_suspect():
    assert mentions("Mack was found dead", SUSPECTS) == []          # Mack (victim) != Mackenzie
    assert mentions("ana, where were you?", SUSPECTS) == ["Ana"]
    assert match_name("Mackenzie Smith", SUSPECTS) == "Mackenzie"
    assert match_name("both of them", SUSPECTS) is None
