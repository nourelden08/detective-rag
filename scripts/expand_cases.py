"""Step 3 - Turn each MuSR story into a playable case file (HYBRID: extractive facts + generated statements).

Why hybrid: a fully generated case file (scripts/legacy/expand_cases_generative.py) let a 7B model invent
or mix up facts between suspects, which no cheap check can catch. Here every FACT the game can retrieve
is a real sentence of the story, so facts are grounded by construction. The LLM only does what it is
good at and what may safely be invented:

    1. LABEL   every story sentence: who it is about + what kind of clue it is.  (culprit-blind)
    2. VOICE   each suspect's first-person public statement and alibi claim.     (lies are allowed here)

Facts are then routed by label, which is the "who knows what" design of the game:
    motive / means / opportunity about X  -> X's secrets          (visible_to = X, spoiler 2)
    alibi / background about X            -> X's private knowledge (visible_to = X)
    evidence                              -> evidence locker, implicates = the suspect it is about
    background about nobody               -> case notes in the evidence locker
    police report                         -> MuSR's neutral intro + a template sentence (no LLM)

Self-correction loop, as in the game graph: label -> check -> relabel with feedback (max --retries),
statement -> leak checks -> regenerate with feedback; if a statement still fails, the suspect's own
quoted lines from the story are used instead. Cases that still fail are logged, and build_chunks.py
falls back to the raw story sections for them.

Usage:
    python scripts/expand_cases.py --limit 5               # try a few first
    python scripts/expand_cases.py --case mm_000 mm_001    # specific cases
    python scripts/expand_cases.py                         # all cases (resumes; skips finished ones)
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
from pathlib import Path
from typing import Literal, Optional

from pydantic import BaseModel, Field, create_model

sys.path.insert(0, str(Path(__file__).resolve().parent))
from leak_checks import overlap, solution_leaks, split_sentences  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
CASES = ROOT / "data" / "processed" / "cases.jsonl"
OUT_DIR = ROOT / "data" / "expanded"
LOG = OUT_DIR / "_expansion_log.jsonl"

SECRET_KINDS = {"motive", "means", "opportunity"}
KNOWLEDGE_KINDS = {"alibi", "background"}


# --------------------------------------------------------------------------- schemas
Kind = Literal["motive", "means", "opportunity", "alibi", "evidence", "background", "none"]


def batch_schema(ids: list[int]) -> type[BaseModel]:
    """One REQUIRED field per sentence (s12, s13, ...). With a list schema the 7B model returned an
    empty list; required fields make Ollama's constrained decoding produce a label for every sentence."""
    return create_model(f"Kinds_{ids[0]}_{ids[-1]}", **{f"s{i}": (Kind, ...) for i in ids})


class SuspectVoice(BaseModel):
    role: str = Field(description="Relationship to the victim in a few words, e.g. 'housemate'")
    public_statement: str = Field(description="2-4 sentences, first person, what the suspect tells the detective")
    alibi_claim: str = Field(description="One sentence, first person: where the suspect says they were")


# --------------------------------------------------------------------------- prompts
LABEL_SYSTEM = """You classify sentences of a murder-mystery story for a detective game.
Decide for EACH numbered sentence, on its own, which ONE kind of fact it contains:
  motive      a reason someone could want to harm the victim: jealousy, rivalry, money, a lost promotion,
              being insulted, mocked or ridiculed, threats, a bad relationship
  means       someone owns, bought, carries, trains with or knows how to use the weapon
  opportunity someone was at or near the crime scene, or alone with the victim, around the time of death
  alibi       where someone says they were, or what they say they were doing
  evidence    a physical object, photo, video, record, or a witness report that the detective finds or sees
  background  another useful fact: job, relationship, habit, personality
  none        no useful fact: greetings, small talk, atmosphere, the detective's own feelings or movements
Examples: "the victim liked to mock her faith" is a MOTIVE of the person mocked; "she came back from the
crime scene late last night" is OPPORTUNITY; "he trains with nunchaku" is MEANS when nunchaku is the weapon.
Neighbouring sentences often have DIFFERENT kinds. Give a kind for every sentence id."""

LABEL_USER = """VICTIM: {victim}. WEAPON: {weapon}. SUSPECTS: {suspects}.

CONTEXT (earlier sentences, do not label):
{context}

SENTENCES TO LABEL (the person each one is about is given in brackets):
{sentences}
{feedback}
Return the kind for each of these ids: {ids}."""

VOICE_SYSTEM = """You write what a murder suspect says to the detective at their first interview.
Rules:
1. First person, in character, 2-4 sentences. The alibi claim is one sentence.
2. Never confess, and never say they hurt or killed the victim. Do not mention motives or grudges.
3. Only use people, places and events from the facts below. Do not invent new ones.
4. {stance}"""

CULPRIT_STANCE = ("This suspect is the killer. They stay calm, deny everything, and give a vague or false "
                  "account of where they were.")
INNOCENT_STANCE = ("This suspect is innocent but nervous. They tell the truth about where they were, "
                   "but say no more than they have to.")

VOICE_USER = """VICTIM: {victim}
SUSPECT: {name}

FACTS THE SUSPECT MAY TALK ABOUT:
{knowledge}

THINGS THE SUSPECT ACTUALLY SAID IN THE STORY (match this voice):
{quotes}
{feedback}
Return the role, public statement and alibi claim."""


# --------------------------------------------------------------------------- helpers
def norm(name: str) -> str:
    return name.strip().lower()


def mentions(text: str, suspects: list[str]) -> list[str]:
    # case-sensitive first names, so "Mack" (victim) does not match "Mackenzie" and "May" (name) not "may"
    return [s for s in suspects if re.search(rf"\b{re.escape(s.split()[0])}\b", text)]


def story_units(case: dict) -> list[tuple[str, Optional[str]]]:
    """Story sentences with the suspect each one is about, decided by code (deterministic):
    the one suspect the sentence names; else the last suspect named earlier in the same paragraph;
    else, if the paragraph names nobody, the suspect whose section it belongs to (build_cases.py).
    Sentences naming both suspects, or before the first name in a paragraph, are about nobody (None)."""
    owner_of = {p.strip(): name for name, paras in case["sections"].items() if name != "_general" for p in paras}
    units = []
    for p in (p for p in case["narrative"].split("\n") if p.strip()):
        # a paragraph that names nobody continues the current section (dialogue, "She said ...");
        # in a paragraph that names a suspect later, the sentences before that name are general
        current = owner_of.get(p.strip()) if not mentions(p, case["suspects"]) else None
        for s in split_sentences(p):
            named = mentions(s, case["suspects"])
            if len(named) == 1:
                current = named[0]
                units.append((s, named[0]))
            elif len(named) > 1:
                units.append((s, None))
            else:
                units.append((s, current))
    return units


def quotes_of(name: str, sentences: list[str]) -> list[str]:
    """Quoted speech in sentences that mention the suspect and look like they are the speaker."""
    first = re.escape(name.split()[0])
    out = []
    for s in sentences:
        if re.search(rf"\b{first}\b", s) and re.search(r"[\"“]", s):
            for q in re.findall(r"[\"“]([^\"”]{12,})[\"”]?", s):
                # skip the detective's lines: questions, or lines that address the suspect by name
                if not re.search(rf"\b{first}\b", q) and not q.rstrip(" ,.…").endswith("?"):
                    out.append(q.strip())
    return out[:6]


def bullet(items: list[str]) -> str:
    return "\n".join(f"- {x}" for x in items) if items else "- (none)"


# --------------------------------------------------------------------------- step 1: label
def label_story(case: dict, units: list[tuple[str, Optional[str]]], labeler, llm, retries: int,
                batch: int = 10) -> tuple[list[dict], list[dict]]:
    """Ask the LLM for the KIND of every sentence, in small batches (a 7B model labels long lists lazily,
    copying one label down a whole run). A batch that keeps failing leaves its sentences as 'none'."""
    labels, attempts = [], []
    header = {"victim": case.get("victim") or "unknown", "weapon": case.get("weapon") or "unknown",
              "suspects": ", ".join(case["suspects"])}
    for start in range(0, len(units), batch):
        ids = list(range(start, min(start + batch, len(units))))
        context = "\n".join(units[i][0] for i in range(max(0, start - 3), start)) or "(start of story)"
        lines = "\n".join(f"[s{i}] ({units[i][1] or 'nobody in particular'}) {units[i][0]}" for i in ids)
        chain = labeler | llm.with_structured_output(batch_schema(ids))
        feedback, kinds = "", {}
        for attempt in range(1, retries + 2):
            try:
                out = chain.invoke({**header, "context": context, "sentences": lines,
                                    "ids": ", ".join(f"s{i}" for i in ids), "feedback": feedback})
                kinds = {i: getattr(out, f"s{i}") for i in ids}
                attempts.append({"batch": start, "attempt": attempt})
                break
            except Exception as exc:  # malformed JSON etc.; unlabelled sentences default to 'none'
                attempts.append({"batch": start, "attempt": attempt, "error": str(exc)[:200]})
                feedback = "\nYOUR PREVIOUS OUTPUT WAS NOT VALID JSON FOR THE SCHEMA. Follow the schema exactly.\n"
        for i in ids:
            labels.append({"id": i, "text": units[i][0], "about": units[i][1], "kind": kinds.get(i, "none")})
    return labels, attempts


# --------------------------------------------------------------------------- step 2: voice
def voice_suspect(case: dict, name: str, knowledge: list[str], secrets: list[str], quotes: list[str],
                  voicer, retries: int) -> tuple[dict, list[dict]]:
    """The secrets are NEVER shown to the model (same idea as the game's retrieval filter: what the
    generator does not see, it cannot leak). They are only used to check the result afterwards."""
    is_culprit = norm(name) == norm(case.get("culprit") or "")
    # the suspect's own story quotes can contain their motive ("It should've been mine"), drop those too
    quotes = [q for q in quotes if not any(overlap(q, sec) >= 0.5 for sec in secrets)]
    feedback, attempts = "", []
    for attempt in range(1, retries + 2):
        try:
            v: SuspectVoice = voicer.invoke({
                "stance": CULPRIT_STANCE if is_culprit else INNOCENT_STANCE,
                "victim": case.get("victim") or "the victim", "name": name, "knowledge": bullet(knowledge),
                "quotes": bullet(quotes), "feedback": feedback})
        except Exception as exc:
            attempts.append({"attempt": attempt, "error": str(exc)[:300]})
            feedback = "\nYOUR PREVIOUS OUTPUT WAS NOT VALID JSON FOR THE SCHEMA. Follow the schema exactly.\n"
            continue
        said = v.public_statement + " " + v.alibi_claim
        problems = []
        if solution_leaks(said, case["suspects"]):
            problems.append("The statement describes the suspect hurting or killing the victim. Remove it.")
        for sec in secrets if is_culprit else []:  # an innocent revealing a secret is harmless
            if overlap(sec, said) >= 0.5:
                problems.append(f"The statement gives away this secret, remove it: '{sec}'")
        attempts.append({"attempt": attempt, "problems": problems})
        if not problems:
            return {"role": v.role, "public_statement": v.public_statement, "alibi_claim": v.alibi_claim,
                    "voice_source": "llm"}, attempts
        feedback = "\nFIX THESE PROBLEMS FROM YOUR PREVIOUS ATTEMPT:\n- " + "\n- ".join(problems) + "\n"
    # fallback: the suspect's own words from the story if there are enough of them, else a neutral line
    safe = [q for q in quotes if not solution_leaks(q, case["suspects"])]
    victim = case.get("victim") or "the victim"
    if sum(len(q.split()) for q in safe[:3]) >= 12:
        return {"role": "person of interest", "public_statement": " ".join(safe[:3]),
                "alibi_claim": "I already told the police where I was.", "voice_source": "story_quotes"}, attempts
    return {"role": "person of interest",
            "public_statement": f"I'm still shocked about what happened to {victim}. Ask me what you need to know.",
            "alibi_claim": "I already told the police where I was.", "voice_source": "neutral_template"}, attempts


# --------------------------------------------------------------------------- assemble
def police_report(case: dict) -> str:
    names = " and ".join(case["suspects"])
    parts = [case["intro"].strip()]
    if case.get("victim") and case.get("weapon") and case.get("crime_scene"):
        parts.append(f"{case['victim']} was found dead at the {case['crime_scene']}; the weapon was "
                     f"{case['weapon']}.")
    if not all(re.search(rf"\b{re.escape(n.split()[0])}\b", parts[0]) for n in case["suspects"]):
        parts.append(f"Two people with ties to the victim are being questioned: {names}.")
    return " ".join(parts)


def expand_one(case: dict, labeler, voicer, retries: int) -> tuple[Optional[dict], dict]:
    units = story_units(case)
    sentences = [u[0] for u in units]
    labels, label_attempts = label_story(case, units, *labeler, retries)
    labels = [l for l in labels if l["kind"] != "none"]
    log: dict = {"sentences": len(sentences), "useful": len(labels), "label_attempts": label_attempts}
    if len(labels) < 0.2 * len(sentences):  # the labeller failed (e.g. every batch was invalid JSON)
        return None, log

    # a fact sentence that states who did it would leak the solution, so it never enters the game
    leaking = [l for l in labels if solution_leaks(l["text"], case["suspects"])]
    labels = [l for l in labels if l not in leaking]
    log["dropped_leaking_sentences"] = [l["text"] for l in leaking]

    suspects_out, evidence, notes = [], [], []
    voice_log = {}
    for name in case["suspects"]:
        mine = [l for l in labels if l["about"] == name]
        secrets = [l["text"] for l in mine if l["kind"] in SECRET_KINDS]
        knowledge = [l["text"] for l in mine if l["kind"] in KNOWLEDGE_KINDS]
        voice, voice_log[name] = voice_suspect(case, name, knowledge, secrets, quotes_of(name, sentences),
                                               voicer, retries)
        suspects_out.append({"name": name, **voice, "private_knowledge": knowledge, "secrets": secrets,
                             "refs": {"knowledge": [l["id"] for l in mine if l["kind"] in KNOWLEDGE_KINDS],
                                      "secrets": [l["id"] for l in mine if l["kind"] in SECRET_KINDS]}})
    for l in labels:
        if l["kind"] == "evidence":
            evidence.append({"evidence_id": f"E{len(evidence) + 1}",
                             "title": f"Finding about {l['about']}" if l["about"] else "Scene finding",
                             "description": l["text"], "implicates": l["about"],
                             "how_found": "the detective's investigation", "spoiler_level": 1, "ref": l["id"]})
        elif l["about"] is None and l["kind"] in KNOWLEDGE_KINDS:
            notes.append(l["text"])
    log["voice_attempts"] = voice_log
    log["evidence"] = len(evidence)
    log["evidence_per_suspect"] = {n: sum(e["implicates"] == n for e in evidence) for n in case["suspects"]}
    log["secrets_per_suspect"] = {s["name"]: len(s["secrets"]) for s in suspects_out}

    case_file = {
        "case_id": case["case_id"], "suspects_order": case["suspects"], "method": "hybrid_extractive",
        "victim": case.get("victim") or "unknown", "weapon": case.get("weapon") or "unknown",
        "crime_scene": case.get("crime_scene") or "unknown", "police_report": police_report(case),
        "suspects": suspects_out, "evidence": evidence, "case_notes": notes, "timeline": [],
        "labels": labels,  # full provenance: every fact is sentence `id` of the story
    }
    return case_file, log


# --------------------------------------------------------------------------- main loop
def make_llms(model: str, base_url: str):
    from langchain_core.prompts import ChatPromptTemplate
    from langchain_ollama import ChatOllama

    # the label schema depends on the batch ids, so the prompt and the model are combined per batch
    label_prompt = ChatPromptTemplate.from_messages([("system", LABEL_SYSTEM), ("human", LABEL_USER)])
    label_llm = ChatOllama(model=model, base_url=base_url, temperature=0, num_ctx=4096)
    voicer = (ChatPromptTemplate.from_messages([("system", VOICE_SYSTEM), ("human", VOICE_USER)])
              | ChatOllama(model=model, base_url=base_url, temperature=0.4, num_ctx=4096)
              .with_structured_output(SuspectVoice))
    return (label_prompt, label_llm), voicer


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=os.getenv("OLLAMA_MODEL", "qwen2.5:7b"))
    ap.add_argument("--base-url", default=os.getenv("OLLAMA_BASE_URL", "http://localhost:11434"))
    ap.add_argument("--limit", type=int, default=None, help="only expand the first N unfinished cases")
    ap.add_argument("--case", nargs="+", default=None, help="only these case ids, e.g. --case mm_000 mm_001")
    ap.add_argument("--retries", type=int, default=2, help="max re-tries per LLM step (self-correction loop)")
    args = ap.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    cases = [json.loads(line) for line in CASES.read_text(encoding="utf-8").splitlines() if line.strip()]
    todo = [c for c in cases if not (OUT_DIR / f"{c['case_id']}.json").exists()]
    if args.case:
        todo = [c for c in todo if c["case_id"] in set(args.case)]
    if args.limit:
        todo = todo[: args.limit]
    print(f"{len(cases)} cases, {len(todo)} to expand with {args.model} (hybrid)")

    labeler, voicer = make_llms(args.model, args.base_url)
    ok = failed = 0
    for case in todo:
        t0 = time.time()
        case_file, log = expand_one(case, labeler, voicer, args.retries)
        record = {"case_id": case["case_id"], "seconds": round(time.time() - t0, 1), **log}
        if case_file:
            case_file.update({"model": args.model, "source": case["source"]})
            (OUT_DIR / f"{case['case_id']}.json").write_text(json.dumps(case_file, indent=2, ensure_ascii=False),
                                                             encoding="utf-8")
            ok += 1
            status = "ok"
        else:
            failed += 1
            status = "FAILED"
        record["status"] = status
        with LOG.open("a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
        extra = (f"useful={log['useful']}/{log['sentences']} evidence={log['evidence_per_suspect']} "
                 f"secrets={log['secrets_per_suspect']}") if case_file else ""
        print(f"[{status:6s}] {case['case_id']}  {record['seconds']}s  {extra}")
    print(f"done: {ok} ok, {failed} failed (see {LOG})")


if __name__ == "__main__":
    main()
