"""Step 2 - Turn raw MuSR murder mysteries into structured cases.

Input : data/raw/murder_mystery.csv  (Hugging Face)  or  data/raw/murder_mystery.json (GitHub)
Output: data/processed/cases.jsonl   (one JSON object per case)

Each case contains:
    case_id, title, intro, victim, weapon, crime_scene, suspects, culprit,
    sections       -> {suspect_name: [paragraphs about that suspect], "_general": [...]}
    gold_facts     -> reasoning-tree facts when the GitHub JSON provides them (else [])
    narrative      -> the full original story (kept ONLY for the solution file / evaluation)

Victim / weapon / scene are extracted with best-effort regexes; anything missed is
filled in later by expand_cases.py (LLM step).

Usage:
    python scripts/build_cases.py
"""
from __future__ import annotations

import ast
import csv
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
OUT = ROOT / "data" / "processed" / "cases.jsonl"

csv.field_size_limit(10_000_000)


# --------------------------------------------------------------------------- loading
def _as_list(value) -> list[str]:
    if isinstance(value, list):
        return [str(v) for v in value]
    try:
        parsed = ast.literal_eval(str(value))
        if isinstance(parsed, (list, tuple)):
            return [str(v) for v in parsed]
    except (ValueError, SyntaxError):
        pass
    return [v.strip() for v in str(value).split(",") if v.strip()]


def load_rows() -> list[dict]:
    """Return a list of {narrative, question, choices, answer_index, trees}."""
    csv_path, json_path = RAW / "murder_mystery.csv", RAW / "murder_mystery.json"
    rows: list[dict] = []
    if csv_path.exists():
        with csv_path.open(encoding="utf-8") as f:
            for r in csv.DictReader(f):
                choices = _as_list(r.get("choices", "[]"))
                idx = r.get("answer_index")
                if idx in (None, "") and r.get("answer_choice") in choices:
                    idx = choices.index(r["answer_choice"])
                rows.append({
                    "narrative": r.get("narrative") or r.get("context") or "",
                    "question": r.get("question", "Who is the most likely murderer?"),
                    "choices": choices,
                    "answer_index": int(idx) if idx not in (None, "") else None,
                    "trees": [],
                })
    elif json_path.exists():
        data = json.loads(json_path.read_text(encoding="utf-8"))
        for item in data:
            for q in item.get("questions", [{}])[:1]:
                rows.append({
                    "narrative": item.get("context", ""),
                    "question": q.get("question", "Who is the most likely murderer?"),
                    "choices": _as_list(q.get("choices", [])),
                    "answer_index": q.get("answer"),
                    "trees": q.get("intermediate_trees", []) or [],
                })
    else:
        sys.exit("No raw data found. Run: python scripts/download_musr.py")
    return rows


# --------------------------------------------------------------------------- parsing
# Best-effort patterns observed in MuSR intros. Order = priority. Misses are filled by the LLM step.
NAME = r"([A-Z][a-z]+)"
VICTIM_PATS = [
    re.compile(rf"\b(?:murder|death|killing|demise|life|remains) of (?:innocent |young |poor )?{NAME}"),
    re.compile(rf"\bclaiming the life of (?:innocent |young )?{NAME}"),
    re.compile(rf"\b{NAME}'s (?:[a-z\-]+ ){{0,3}}(?:life|lifeless|body|adventure|regime|charred|remains)"),
    re.compile(rf"\b{NAME}' (?:[a-z\-]+ ){{0,3}}(?:death|life|demise|body|end)"),
    re.compile(rf"\b{NAME} (?:meets|met|succumbs|succumbed|drops dead|dropped dead|is discovered|was discovered|lay|lies)\b"),
    re.compile(rf"\b{NAME}, (?:bludgeoned|strangled|stabbed|shot|axed|poisoned|slain)"),
    re.compile(rf"\b{NAME} (?:is|was|had)(?: \w+ly| tragically)? (?:found|met|shot|silenced|slain)\b"),
    re.compile(rf"\bin {NAME}'s (?:heart|chest|back|neck)"),
    re.compile(rf"\b{NAME}(?:,[^,]{{1,60}},)? (?:lies|lay|was found|is found|was discovered|lying) (?:dead|lifeless|murdered)"),
    re.compile(rf"\b{NAME}(?:,[^,]{{1,60}},)? (?:falls?|fell) (?:victim|prey|dead)"),
    re.compile(rf"\b{NAME}(?:,[^,]{{1,60}},)? (?:was|is|has been|got) (?:\w+ly )?(?:killed|murdered|slain|injected|stabbed|shot|poisoned|struck|strangled|bludgeoned|impaled|choked)"),
    re.compile(rf"\b{NAME}(?:,[^,]{{1,60}},)? (?:found|met|meets|finds) (?:his|her|their) (?:\w+ )?(?:end|death|demise|fate|doom)"),
    re.compile(rf"\b{NAME}'s (?:[a-z\-]+ ){{0,4}}(?:death|end|murder|life|demise|body|murderer|killer|corpse)"),
]
# Gazetteer (lexicon-based NER, Lecture 4): MuSR reuses a fixed set of weapons. Longest match wins.
WEAPON_LEXICON = sorted({
    "nunchaku", "sai", "syringe", "chainsaw", "trident", "snake venom", "shotgun", "grenade", "pistol",
    "sickle", "corkscrew", "barbed wire", "stun gun", "frog poison", "poison from a rare frog", "shiv",
    "hunting knife", "pickaxe", "poisonous gas", "deadly gas", "flamethrower", "bottle of bleach", "bleach",
    "dagger", "iron bar", "nail gun", "axe", "lead pipe", "rifle", "katana", "meat cleaver", "hatchet",
    "crossbow", "vial of acid", "acid", "explosive", "explosion", "bomb", "shovel", "baseball bat",
    "hammer", "knife", "rope", "revolver", "handgun", "bullet", "poisoned drink", "poison", "garrote",
    "machete", "sword", "spear", "bow and arrow", "arrow", "wrench", "crowbar", "scythe", "taser",
    "slingshot", "harpoon", "anchor", "brick", "frying pan", "glass shard", "letter opener", "razor",
    "lawnmower", "blowgun dart", "blowgun", "halberd", "bear trap", "ice pick", "pitchfork", "mace",
}, key=len, reverse=True)
WEAPON_LEX_PAT = re.compile(r"\b(" + "|".join(re.escape(w) for w in WEAPON_LEXICON) + r")s?\b", re.I)
WEAPON_PATS = [
    re.compile(r"\b([a-z]+(?: [a-z]+)?)-wielding"),
    re.compile(r"\bprongs of an? ([a-z\- ]+?)(?=[;,.])"),
    re.compile(r"\bvictim to an? (?:deadly |lethal |fatal |poisonous )?([a-z][a-z \-]{2,30}?)(?=[;,.]| leaving| in | at )"),
    re.compile(r"\b(?:an?|the) ([a-z][a-z\-]{2,20}(?: [a-z\-]{2,20})?) (?:his|her|their) (?:cruel |untimely |grim |final |brutal )?(?:end|demise|doom|undoing)"),
    re.compile(r"\b(?:by|with) (?:an?|the|his|her|their|a deadly|a lethal) ([a-z][a-z \-]{2,30}?)(?=[;,.]| and | now| in | at | leaving| has| that| on )"),
    re.compile(r"\b(?:with|by|from) ([a-z]+ (?:venom|poison|gas))"),
]
SCENE_PATS = [
    re.compile(r"\b(?:dead|killed|murdered|found|end|death)\b[^.;]{0,40}?\b(?:in|at|inside) (?:an?|the|his|her|their)(?: own)? ([a-z][a-z \-]{2,30}?)(?=[,;.]| leaving| with| where)"),
    re.compile(r"\b(?:in|at|inside|within) (?:an?|the) ([^,;]+?)[,;]", re.I),
]
ATMOSPHERE = re.compile(r"^(?:[a-z\-]+ ){0,3}(?:of|amidst|among) (?:the |an? )?", re.I)


def split_paragraphs(text: str) -> list[str]:
    paras = [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]
    if len(paras) <= 1:  # some dumps lose blank lines -> fall back to single newlines
        paras = [p.strip() for p in text.split("\n") if p.strip()]
    return paras


def first_names(name: str) -> list[str]:
    parts = [p for p in re.split(r"\s+", name.strip()) if p]
    return list({name.strip(), parts[0]}) if parts else [name]


BAD_WEAPON_WORDS = {"detective", "winston", "suspects", "two", "only", "murder", "mystery", "case", "night"}


def extract_meta(intro: str, suspects: list[str]) -> dict:
    meta = {"victim": None, "weapon": None, "crime_scene": None}
    suspect_tokens = {t for s in suspects for t in first_names(s)} | {"Detective", "Winston", "In", "The", "Now"}

    for pat in VICTIM_PATS:
        hit = next((c for c in pat.findall(intro) if c not in suspect_tokens), None)
        if hit:
            meta["victim"] = hit
            break

    lex = WEAPON_LEX_PAT.search(intro)
    if lex:
        meta["weapon"] = lex.group(1).lower()
    # Free-text fallback produced junk ("common tool") on real data, so only the precise patterns are kept.
    for pat in ([] if meta["weapon"] else WEAPON_PATS[:3] + WEAPON_PATS[-1:]):
        for cand in pat.findall(intro):
            cand = cand.strip()
            if cand and not (set(cand.lower().split()) & BAD_WEAPON_WORDS) and len(cand.split()) <= 3:
                meta["weapon"] = cand
                break
        if meta["weapon"]:
            break

    for pat in SCENE_PATS:
        m = pat.search(intro)
        if m:
            scene = m.group(1).strip()
            # "quiet chaos of the city zoo" -> "city zoo"
            stripped = ATMOSPHERE.sub("", scene)
            meta["crime_scene"] = stripped if 0 < len(stripped) < len(scene) else scene
            break
    return meta


def assign_sections(paragraphs: list[str], suspects: list[str]) -> dict[str, list[str]]:
    """Assign each paragraph to the suspect it mentions most (keeps runs together)."""
    sections: dict[str, list[str]] = {s: [] for s in suspects}
    sections["_general"] = []
    current = "_general"
    for p in paragraphs:
        counts = {s: sum(len(re.findall(rf"\b{re.escape(t)}\b", p)) for t in first_names(s))
                  for s in suspects}
        best = max(counts, key=counts.get) if counts else None
        if best and counts[best] > 0:
            top = sorted(counts.values(), reverse=True)
            # clear winner -> switch; tie -> stay with the current suspect if it is involved
            if len(top) == 1 or top[0] > top[1] or current not in counts or counts[current] < top[0]:
                current = best
        sections[current].append(p)
    return sections


def flatten_tree_facts(trees) -> list[str]:
    facts: list[str] = []

    def walk(node):
        if isinstance(node, dict):
            for key in ("value", "fact", "text"):
                if isinstance(node.get(key), str):
                    facts.append(node[key].strip())
            for v in node.values():
                if isinstance(v, (list, dict)):
                    walk(v)
        elif isinstance(node, list):
            for v in node:
                walk(v)

    walk(trees)
    seen, out = set(), []
    for f in facts:
        if f and f not in seen:
            seen.add(f)
            out.append(f)
    return out


def build_case(i: int, row: dict) -> dict:
    suspects = row["choices"]
    paragraphs = split_paragraphs(row["narrative"])
    intro = paragraphs[0] if paragraphs else ""
    body = paragraphs[1:]
    meta = extract_meta(intro, suspects)
    culprit = (suspects[row["answer_index"]]
               if row["answer_index"] is not None and 0 <= row["answer_index"] < len(suspects)
               else None)
    return {
        "case_id": f"mm_{i:03d}",
        "title": f"Case {i + 1:03d}" + (f": The death of {meta['victim']}" if meta["victim"] else ""),
        "intro": intro,
        **meta,
        "suspects": suspects,
        "culprit": culprit,
        "question": row["question"],
        "sections": assign_sections(body, suspects),
        "gold_facts": flatten_tree_facts(row["trees"]),
        "narrative": row["narrative"],
        "source": "MuSR murder_mysteries (Sprague et al., 2024), CC BY 4.0",
    }


def main() -> None:
    rows = load_rows()
    OUT.parent.mkdir(parents=True, exist_ok=True)
    stats = {"cases": 0, "victim": 0, "weapon": 0, "scene": 0, "culprit": 0, "empty_suspect_section": 0}
    # MuSR writes every setting twice (same intro & suspects, different story, different culprit).
    # Group the twins into one scenario so they always land in the same split (no test leakage).
    scenario_of: dict[str, int] = {}
    with OUT.open("w", encoding="utf-8") as f:
        for i, row in enumerate(rows):
            case = build_case(i, row)
            key = case["intro"].strip().lower()
            scenario = scenario_of.setdefault(key, len(scenario_of))
            case["scenario_id"] = f"sc_{scenario:03d}"
            case["split"] = "test" if scenario % 5 == 0 else "game"
            f.write(json.dumps(case, ensure_ascii=False) + "\n")
            stats["cases"] += 1
            stats["victim"] += bool(case["victim"])
            stats["weapon"] += bool(case["weapon"])
            stats["scene"] += bool(case["crime_scene"])
            stats["culprit"] += bool(case["culprit"])
            stats["empty_suspect_section"] += sum(1 for s in case["suspects"] if not case["sections"][s])
    print(f"Wrote {stats['cases']} cases ({len(scenario_of)} scenarios) -> {OUT}")
    print("Regex coverage (rest is filled by the LLM step):")
    for k in ("victim", "weapon", "scene", "culprit"):
        print(f"  {k:8s}: {stats[k]}/{stats['cases']}")
    print(f"  suspects with no paragraph assigned: {stats['empty_suspect_section']}")


if __name__ == "__main__":
    main()
