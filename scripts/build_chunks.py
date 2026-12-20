"""Step 4 - Build knowledge-tagged chunks ready for the vector store (Chroma).

Input : data/processed/cases.jsonl  + data/expanded/<case_id>.json (if expand_cases.py ran)
Output: data/processed/chunks.jsonl     -> what gets embedded
        data/processed/solutions.jsonl  -> culprit + gold facts, NEVER embedded (evaluation only)

Every chunk has metadata used for filtering at query time:
    case_id        which mystery
    visible_to     "public" | "<suspect name>" | "evidence_locker"
                   (Chroma metadata cannot hold lists, so a fact known by two people becomes two chunks)
    doc_type       police_report | briefing | statement | alibi | knowledge | secret | evidence |
                   timeline | investigation_note
    about          the suspect the chunk is about ("" if none)
    spoiler_level  0 public, 1 clue, 2 strongly incriminating
    split          "game" or "test" (every 5th case is held out for evaluation)

Query-time rule (in the graph):  questioning suspect X  ->  where visible_to in {X, "public"}
                                 inspecting evidence    ->  where visible_to in {"evidence_locker", "public"}

Usage:
    python scripts/build_chunks.py
"""
from __future__ import annotations

import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CASES = ROOT / "data" / "processed" / "cases.jsonl"
EXPANDED = ROOT / "data" / "expanded"
CHUNKS = ROOT / "data" / "processed" / "chunks.jsonl"
SOLUTIONS = ROOT / "data" / "processed" / "solutions.jsonl"

# Same splitter as the course RAG notebook. Hybrid facts are single sentences, so in practice only long
# raw-fallback paragraphs get split. chunk_size is in characters: 900 chars ~ 150 words, overlap 20%.
CHUNK_SIZE = 900
CHUNK_OVERLAP = 180


def split_text(text: str) -> list[str]:
    from langchain_text_splitters import RecursiveCharacterTextSplitter

    splitter = RecursiveCharacterTextSplitter(chunk_size=CHUNK_SIZE, chunk_overlap=CHUNK_OVERLAP,
                                              separators=["\n\n", "\n", ". ", " ", ""])
    return [part.strip() for part in splitter.split_text(text) if part.strip()]


SPLITS: dict[str, str] = {}  # case_id -> "game" | "test", filled from cases.jsonl (split by scenario)


def split_of(case_id: str) -> str:
    return SPLITS.get(case_id) or ("test" if int(re.sub(r"\D", "", case_id)) // 2 % 5 == 0 else "game")


class ChunkWriter:
    def __init__(self, fh):
        self.fh, self.count, self.per_case = fh, 0, {}

    def add(self, case_id: str, text: str, visible_to: str, doc_type: str,
            about: str = "", spoiler: int = 0, ref: str = "") -> None:
        if not text or not text.strip():
            return
        for part_no, part in enumerate(split_text(text)):
            n = self.per_case.get(case_id, 0)
            self.per_case[case_id] = n + 1
            rec = {
                "id": f"{case_id}::{n:03d}",
                "text": part,
                "metadata": {
                    "case_id": case_id, "visible_to": visible_to, "doc_type": doc_type,
                    "about": about, "spoiler_level": spoiler, "split": split_of(case_id),
                    "ref": ref or doc_type, "part": part_no,
                },
            }
            self.fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
            self.count += 1


def from_expanded(w: ChunkWriter, case: dict, cf: dict) -> None:
    cid = case["case_id"]
    w.add(cid, cf["police_report"], "public", "police_report")
    w.add(cid, f"Victim: {cf['victim']}. Weapon: {cf['weapon']}. Scene: {cf['crime_scene']}. "
               f"Suspects: {', '.join(case['suspects'])}.", "public", "briefing")
    for s in cf["suspects"]:
        name = s["name"]
        w.add(cid, f"{name} ({s['role']}) says: {s['public_statement']}", name, "statement", name)
        w.add(cid, f"{name}'s alibi: {s['alibi_claim']}", name, "alibi", name)
        for i, fact in enumerate(s["private_knowledge"]):
            w.add(cid, fact, name, "knowledge", name, 1, f"knowledge_{i}")
        for i, fact in enumerate(s["secrets"]):
            w.add(cid, fact, name, "secret", name, 2, f"secret_{i}")
    for e in cf["evidence"]:
        w.add(cid, f"[{e['evidence_id']}] {e['title']} (found by {e['how_found']}): {e['description']}",
              "evidence_locker", "evidence", e.get("implicates") or "", e["spoiler_level"], e["evidence_id"])
    for i, note in enumerate(cf.get("case_notes", [])):  # hybrid expansion: facts about no single suspect
        w.add(cid, note, "evidence_locker", "investigation_note", "", 1, f"note_{i}")
    for i, ev in enumerate(cf["timeline"]):
        text = f"{ev['time']}: {ev['event']}"
        w.add(cid, text, "evidence_locker", "timeline", "", 1, f"timeline_{i}")
        for witness in ev.get("witnesses", []):
            if witness in case["suspects"]:
                w.add(cid, text, witness, "timeline", witness, 1, f"timeline_{i}")


def from_raw_sections(w: ChunkWriter, case: dict) -> None:
    """Fallback before the LLM expansion has run: still usable, coarser knowledge control."""
    cid = case["case_id"]
    w.add(cid, case["intro"], "public", "briefing")
    for p in case["sections"].get("_general", []):
        w.add(cid, p, "evidence_locker", "investigation_note", "", 1)
    for name in case["suspects"]:
        for i, p in enumerate(case["sections"].get(name, [])):
            # the detective's notes about this suspect ...
            w.add(cid, p, "evidence_locker", "investigation_note", name, 1, f"section_{i}")
            # ... and the suspect knows the facts about themselves
            w.add(cid, p, name, "knowledge", name, 1, f"section_{i}")


def main() -> None:
    cases = [json.loads(l) for l in CASES.read_text(encoding="utf-8").splitlines() if l.strip()]
    SPLITS.update({c["case_id"]: c.get("split") for c in cases if c.get("split")})
    expanded = raw = 0
    with CHUNKS.open("w", encoding="utf-8") as fc, SOLUTIONS.open("w", encoding="utf-8") as fs:
        w = ChunkWriter(fc)
        for case in cases:
            path = EXPANDED / f"{case['case_id']}.json"
            if path.exists():
                from_expanded(w, case, json.loads(path.read_text(encoding="utf-8")))
                expanded += 1
            else:
                from_raw_sections(w, case)
                raw += 1
            fs.write(json.dumps({"case_id": case["case_id"], "scenario_id": case.get("scenario_id"),
                                 "culprit": case["culprit"],
                                 "suspects": case["suspects"], "split": split_of(case["case_id"]),
                                 "gold_facts": case.get("gold_facts", [])}, ensure_ascii=False) + "\n")
    print(f"{w.count} chunks from {len(cases)} cases ({expanded} expanded, {raw} raw-fallback) -> {CHUNKS}")
    print(f"solutions (never embed this file) -> {SOLUTIONS}")


if __name__ == "__main__":
    main()
