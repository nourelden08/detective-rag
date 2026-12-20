"""Public case information for the game (what the player is allowed to see before playing).

The solution is NOT loaded here. Only nodes/accusation.py reads solutions.jsonl, and only after the
player has confirmed an accusation.
"""
from __future__ import annotations

import json
from functools import lru_cache

from app import config


@lru_cache(maxsize=1)
def _all_cases() -> dict[str, dict]:
    cases = {}
    for line in config.CASES_FILE.read_text(encoding="utf-8").splitlines():
        if line.strip():
            c = json.loads(line)
            cases[c["case_id"]] = c
    return cases


def get_case(case_id: str) -> dict:
    """Public briefing of a case: no culprit, no story, no secrets."""
    c = _all_cases()[case_id]
    expanded = config.EXPANDED_DIR / f"{case_id}.json"
    police_report = c["intro"]
    if expanded.exists():
        police_report = json.loads(expanded.read_text(encoding="utf-8"))["police_report"]
    return {"case_id": case_id, "title": c["title"], "victim": c.get("victim") or "unknown",
            "weapon": c.get("weapon") or "unknown", "crime_scene": c.get("crime_scene") or "unknown",
            "suspects": c["suspects"], "roles": {n: suspect_role(case_id, n) for n in c["suspects"]},
            "police_report": police_report, "split": c["split"]}


@lru_cache(maxsize=512)
def suspect_role(case_id: str, name: str) -> str:
    """The suspect's relationship to the victim, from the hybrid case file (public information)."""
    expanded = config.EXPANDED_DIR / f"{case_id}.json"
    if expanded.exists():
        for s in json.loads(expanded.read_text(encoding="utf-8"))["suspects"]:
            role = (s.get("role") or "").strip()
            if s["name"] == name and role and role.lower() != name.lower():
                return role
    return "a person of interest"


def list_cases(split: str | None = "game", expanded_only: bool = True) -> list[dict]:
    """Cases the player can pick. By default: game split, and only cases with a hybrid case file."""
    out = []
    for cid, c in _all_cases().items():
        if split and c["split"] != split:
            continue
        if expanded_only and not (config.EXPANDED_DIR / f"{cid}.json").exists():
            continue
        out.append({"case_id": cid, "title": c["title"], "suspects": c["suspects"],
                    "victim": c.get("victim") or "unknown", "weapon": c.get("weapon") or "unknown",
                    "crime_scene": c.get("crime_scene") or "unknown"})
    return out
