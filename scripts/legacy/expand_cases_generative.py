"""LEGACY (replaced by the hybrid scripts/expand_cases.py on 2026-12-09, kept for the report comparison).
Outputs of this version are archived in data/expanded/_old_v1.._old_v3.

Step 3 - Expand each ~1000-word MuSR story into a full case file with a local LLM (Ollama).

Why: a single short story fits in one prompt, so plain RAG would be pointless. We split it into
many small documents that each belong to ONE character (or to the evidence locker), so that
retrieval can enforce "who knows what". A suspect can only ever retrieve their own knowledge.

For each case we generate (structured output, validated with Pydantic):
    police_report    public facts only (no suspicion)
    suspects[]       public_statement, alibi_claim, private_knowledge[], secrets[]
    evidence[]       physical / documentary clues the detective can inspect
    timeline[]       events with who witnessed them

Every generated case file goes through a self-correction loop (the same idea as the project's graph):
    generate -> deterministic checks + LLM grounding judge -> if it fails, regenerate with the
    problems as feedback (max --retries times). Failed cases are logged, never silently kept.

Usage:
    ollama pull qwen2.5:7b        # once (or any model you like)
    python scripts/expand_cases.py --limit 5            # try a few first
    python scripts/expand_cases.py                      # all cases (resumes; skips finished ones)
    python scripts/expand_cases.py --model qwen2.5:7b --retries 3
"""
from __future__ import annotations

import argparse
import json
import os
import re
import time
from pathlib import Path
from typing import Literal, Optional

from pydantic import BaseModel, Field

ROOT = Path(__file__).resolve().parents[2]
CASES = ROOT / "data" / "processed" / "cases.jsonl"
OUT_DIR = ROOT / "data" / "expanded_generative"  # kept apart from the hybrid output
LOG = OUT_DIR / "_expansion_log.jsonl"
DRAFTS = OUT_DIR / "_drafts"  # every rejected attempt, kept for inspection (never used by the game)


# --------------------------------------------------------------------------- schemas
class SuspectFile(BaseModel):
    name: str = Field(description="Exactly as given in the suspect list")
    role: str = Field(description="Relationship to the victim, e.g. 'business partner'")
    public_statement: str = Field(description="First-person statement this suspect gives the detective "
                                              "when first questioned. The real culprit may lie or omit "
                                              "facts but must NEVER confess.")
    alibi_claim: str = Field(description="Where the suspect CLAIMS they were at the time of the murder")
    private_knowledge: list[str] = Field(description="True facts this suspect knows and will admit if asked "
                                                     "directly (2-5 short sentences, third person)")
    secrets: list[str] = Field(description="True facts from the story this suspect hides (motive, means, "
                                           "opportunity). Revealed only when confronted with evidence "
                                           "(1-4 short sentences, third person)")


class Evidence(BaseModel):
    evidence_id: str = Field(description="E1, E2, ...")
    title: str
    description: str = Field(description="What the detective sees/reads. Facts only, no conclusions.")
    implicates: Optional[str] = Field(default=None, description="Suspect name this clue points to, or null")
    how_found: str = Field(description="e.g. 'searching the crime scene', 'phone records'")
    spoiler_level: int = Field(ge=1, le=2, description="1 = mild clue, 2 = strongly incriminating")


class TimelineEvent(BaseModel):
    time: str
    event: str
    witnesses: list[str] = Field(description="Suspect names who know this event happened (may be empty)")


class CaseFile(BaseModel):
    victim: str
    weapon: str
    crime_scene: str
    police_report: str = Field(description="Neutral public summary: victim, weapon, scene, time. "
                                           "No suspicion, no names of suspects as guilty.")
    suspects: list[SuspectFile]
    evidence: list[Evidence] = Field(description="3-8 items, every item grounded in the story")
    timeline: list[TimelineEvent]


class JudgeProblem(BaseModel):
    claim: str = Field(description="The exact problem, quoting the field it is in")
    severity: Literal["serious", "minor"] = Field(
        description="serious = contradicts the story, invents a person/clue/event, a first-person confession, "
                    "or the police report names/points at the culprit. minor = vague, incomplete or a style issue")


class GroundingVerdict(BaseModel):
    problems: list[JudgeProblem] = Field(default_factory=list,
                                         description="Every problem found; empty list if the case file is fine")


# --------------------------------------------------------------------------- prompts
EXPAND_SYSTEM = """You are a meticulous mystery-game designer converting a short murder-mystery story into a
playable case file. Rules:
1. Use ONLY facts stated in or directly implied by the story. Do not invent new clues, people, or events.
   Include every key clue of the story (motive, means and opportunity of EACH suspect).
2. Never write anywhere that a suspect killed, attacked or used the weapon on the victim. The game must
   stay unsolved; the player has to infer the culprit from the clues.
3. The police report is neutral: victim, weapon, scene, time, and either both suspect names or none.
   It must not mention any clue that points to one suspect.
4. public_statement and alibi_claim are what the suspect SAYS (first person). The suspect hides their
   secrets, so the statement must NOT mention their motive or other incriminating facts. The culprit
   lies or evades; innocents may also hide embarrassing things.
5. private_knowledge and secrets are lists of SHORT separate facts (one sentence each, max 30 words),
   in the third person ("Ana knows ...", "Ana ..."). Never repeat the same fact in both lists.
   private_knowledge = harmless facts the suspect admits if asked. secrets = motive, means, opportunity
   and other suspicious facts. Every suspect (culprit AND innocent) needs at least one secret.
6. Evidence: ids E1, E2, ...; AT LEAST 3 items (up to 8); how_found is a short phrase (max 10 words); description is what
   the detective observes, no conclusions. At least one item must implicate EACH suspect (so the
   innocent one is a believable red herring). "implicates" is exactly ONE suspect name, or null.
7. Use the suspects' names exactly as listed. Timeline witnesses may only be suspect names.

FORMAT (placeholders in <angle brackets> must be replaced with facts from YOUR story):
{example}"""

# A placeholder skeleton instead of a real example story: a concrete example made the 7B model copy its
# facts into other cases ("the weapon is stored in the shed", "plays cards"). Braces are fine here
# because it is passed as a template variable, not parsed as part of the template.
FORMAT_SKELETON = """{
 "victim": "<victim name>", "weapon": "<weapon>", "crime_scene": "<place>",
 "police_report": "<Victim> was found dead at <place>. <How they died, with the weapon>. <Time if known>. Two people with ties to the victim are being questioned: <Suspect A> and <Suspect B>.",
 "suspects": [
  {"name": "<Suspect A>", "role": "<relationship to the victim>",
   "public_statement": "<first person: what A tells the detective; hides A's secrets; never admits the murder>",
   "alibi_claim": "<where A says they were>",
   "private_knowledge": ["<Suspect A> knows <harmless fact from the story>."],
   "secrets": ["<Suspect A> <motive from the story>.", "<Suspect A> <means or opportunity from the story>."]},
  {"name": "<Suspect B>", "...": "same fields as above"}
 ],
 "evidence": [
  {"evidence_id": "E1", "title": "<short title>", "description": "<what the detective sees, from the story>",
   "implicates": "<Suspect A>", "how_found": "<short phrase, e.g. reviewing camera footage>", "spoiler_level": 2},
  {"evidence_id": "E2", "title": "<...>", "description": "<clue from the story about Suspect B>",
   "implicates": "<Suspect B>", "how_found": "<...>", "spoiler_level": 1},
  {"evidence_id": "E3", "title": "<...>", "description": "<another clue from the story>",
   "implicates": "<Suspect A, Suspect B or null>", "how_found": "<...>", "spoiler_level": 1}
 ],
 "timeline": [{"time": "<time from the story>", "event": "<event from the story>", "witnesses": ["<Suspect A>"]}]
}"""

EXPAND_USER = """STORY:
{story}

SUSPECTS: {suspects}
TRUE CULPRIT (for your design only, never reveal it in the case file): {culprit}
{hints}{feedback}
Return the case file."""

JUDGE_SYSTEM = """You check a generated mystery case file against its source story.
Report a problem as SERIOUS only if: a fact contradicts the story; a person, clue or event is invented;
any field says or implies that a suspect killed or attacked the victim; or the police report points
at the culprit. Everything else (vagueness, missing detail, weak clues) is MINOR.
Important: "secrets" and "private_knowledge" are hidden game facts, so motives, means or opportunity
written there are expected and are NOT confessions. Evidence that implicates a suspect is expected.
Do not report something as a problem just because it is suspicious. Return an empty list if it is fine."""

JUDGE_USER = """STORY:
{story}

TRUE CULPRIT: {culprit}

CASE FILE (JSON):
{case_file}"""


# --------------------------------------------------------------------------- checks


def norm(name: str) -> str:
    return name.strip().lower()


# An active violent act ("Ana ... used them to subdue Mack"). Passive mentions ("Mack was killed with ...")
# are fine, so a verb directly after was/were/been/being is skipped in solution_leaks().
VIOLENT = re.compile(r"\b(kill\w*|murder\w*|stabb?\w*|strangl\w*|poison\w*|shot|shoot\w*|subdu\w*|attack\w*|"
                     r"struck|strike\w*|bludgeon\w*|smash\w*|bash\w*|hit)\b", re.I)
# skip passive verbs ("was killed") and nouns ("before the murder", "time of the killing")
PASSIVE = re.compile(r"\b(was|were|been|being|get|got|the|a|an|of|his|her|their)\s+$", re.I)
NEGATION = re.compile(r"(\bnot|\bnever|n't)\s+(\w+\s+){0,2}$", re.I)
# motive/means/opportunity are what MuSR clues are made of, they are not the act itself:
# "had a motive to kill X", "the knife used to kill X" are fine, but "Ana used them to subdue X" is not.
INFINITIVE = re.compile(r"(\b(motive|means|opportunity|reason|chance|wanted|wants|want|threatened|planned|plans|"
                        r"intended|tried|desire)\s+(\w+\s+){0,2}to|\bused\s+to)\s+$", re.I)
STOP = set("the a an and or but of to in on at for with from by that this was were is are be been had has have "
           "his her him she he they them their it its as not did does do about after before when while who "
           "which what would could also into than then there knows know motive means opportunity hidden "
           "often series leading recently get rid seen frequently suspect victim".split())


def content_words(text: str) -> set[str]:
    return {w for w in re.findall(r"[a-z]+", text.lower()) if len(w) > 2 and w not in STOP}


def overlap(small: str, big: str) -> float:
    """Share of `small`'s content words that also appear in `big`."""
    a = content_words(small)
    return len(a & content_words(big)) / len(a) if a else 0.0


def solution_leaks(text: str, suspects: list[str]) -> bool:
    """True if a sentence has a suspect (or 'I') as the doer of a violent act."""
    for sentence in re.split(r"(?<=[.!?])\s+", text):
        doers = [n.split()[0] for n in suspects] + ["I"]
        if not any(re.search(rf"\b{re.escape(d)}\b", sentence) for d in doers):
            continue
        for m in VIOLENT.finditer(sentence):
            before = sentence[: m.start()]
            if PASSIVE.search(before) or NEGATION.search(before) or INFINITIVE.search(before):
                continue
            return True
    return False


def stems(text: str) -> set[str]:
    # crude 4-letter prefix stemming, so "jealous" matches "jealousy" and "arguments" matches "arguing"
    return {w[:4] for w in content_words(text)}


def ungrounded(fact: str, story_stems: set[str]) -> bool:
    """Lexical grounding (cheap, deterministic): most content words of a fact must occur in the story.
    Catches invented details such as 'the nunchaku are stored in the equipment shed'."""
    s = stems(fact)
    return len(s) >= 3 and len(s & story_stems) / len(s) < 0.5


def deterministic_checks(cf: CaseFile, case: dict) -> list[str]:
    problems: list[str] = []
    names = case["suspects"]
    expected = {norm(s) for s in names}
    got = {norm(s.name) for s in cf.suspects}
    if got != expected:
        problems.append(f"Suspect names must be exactly {sorted(names)}, got {sorted(s.name for s in cf.suspects)}")
    culprit = case.get("culprit") or ""

    # 1. nothing may say who did it
    if solution_leaks(cf.police_report, names):
        problems.append("Police report describes the killing being done by a suspect")
    mentioned = [n for n in names if re.search(rf"\b{re.escape(n.split()[0])}\b", cf.police_report)]
    if len(mentioned) == 1:  # case-sensitive on purpose: first names like "May" are also ordinary words
        problems.append(f"Police report names only {mentioned[0]}; name both suspects or neither")
    for s in cf.suspects:
        for field in ("public_statement", "alibi_claim"):
            if solution_leaks(getattr(s, field), names):
                problems.append(f"{s.name}'s {field} admits the killing")
        for item in s.private_knowledge + s.secrets:
            if solution_leaks(item, names):
                problems.append(f"{s.name}'s fact reveals who killed the victim (rewrite as a clue): '{item}'")
    for e in cf.evidence:
        if solution_leaks(e.description, names):
            problems.append(f"Evidence {e.evidence_id} states who killed the victim (describe only what is seen)")

    # 2. suspects keep secrets out of what they say
    for s in cf.suspects:
        if not s.secrets:
            problems.append(f"{s.name} has no secrets")
        said = s.public_statement + " " + s.alibi_claim
        for sec in s.secrets if norm(s.name) == norm(culprit) else []:  # only the culprit's matter
            if len(content_words(sec)) >= 4 and overlap(sec, said) >= 0.6:
                problems.append(f"{s.name}'s public statement gives away the secret '{sec}'")
        for pk in s.private_knowledge:
            if any(overlap(pk, sec) >= 0.8 for sec in s.secrets):
                problems.append(f"{s.name}: the same fact is in both private_knowledge and secrets: '{pk}'")
        for item in s.private_knowledge + s.secrets:
            if len(item.split()) > 40:
                problems.append(f"{s.name}: split this long fact into short sentences: '{item[:60]}...'")
            if re.match(r"\s*I\b", item):
                problems.append(f"{s.name}: write facts in the third person, not '{item[:40]}...'")

    # 3. facts the game will retrieve must come from the story (statements/alibis may be lies, so skipped)
    story_stems = stems(case["narrative"])
    facts = [(s.name, f) for s in cf.suspects for f in s.private_knowledge + s.secrets]
    facts += [(e.evidence_id, e.description) for e in cf.evidence] + [("timeline", t.event) for t in cf.timeline]
    for owner, fact in facts:
        if ungrounded(fact, story_stems):
            problems.append(f"{owner}: this fact is not in the story (do not invent or copy from the example): '{fact}'")

    # 4. evidence is well-formed and the game is balanced
    if len(cf.evidence) < 3:
        problems.append("Need at least 3 evidence items")
    for e in cf.evidence:
        if not re.fullmatch(r"E\d+", e.evidence_id):
            problems.append(f"Evidence id '{e.evidence_id}' must look like E1, E2, ...")
        if e.implicates and norm(e.implicates) not in expected:
            problems.append(f"Evidence {e.evidence_id} implicates unknown person '{e.implicates}'")
        if len(e.how_found.split()) > 12 or overlap(e.how_found, e.description) > 0.8:
            problems.append(f"Evidence {e.evidence_id}: how_found must be a short phrase like 'searching the scene'")
    implicated = {norm(e.implicates) for e in cf.evidence if e.implicates}
    for n in names:
        if norm(n) not in implicated:
            role = "the culprit" if norm(n) == norm(culprit) else "the innocent suspect (red herring)"
            problems.append(f"No evidence implicates {n}; add a story clue that points at {role}")
    return problems


# --------------------------------------------------------------------------- auto-repair
def auto_repair(cf: CaseFile, case: dict) -> tuple[CaseFile, list[str]]:
    """Fix mechanical mistakes in code instead of regenerating (the 7B model tends to repeat them).
    Only safe edits: dropping or moving facts, renaming ids. Leaks are never repaired here, a leaking
    case file always goes back to the model."""
    cf = cf.model_copy(deep=True)
    log: list[str] = []
    by_norm = {norm(n): n for n in case["suspects"]}
    story_stems = stems(case["narrative"])

    for s in cf.suspects:
        if norm(s.name) in by_norm and s.name != by_norm[norm(s.name)]:
            s.name = by_norm[norm(s.name)]
        for lst_name in ("private_knowledge", "secrets"):
            lst = getattr(s, lst_name)
            kept = [f for f in lst if not ungrounded(f, story_stems)]
            if kept != lst and (kept or lst_name == "private_knowledge"):
                log.append(f"dropped {len(lst) - len(kept)} invented {lst_name} item(s) of {s.name}")
                setattr(s, lst_name, kept)
        said = s.public_statement + " " + s.alibi_claim
        public = [sec for sec in s.secrets if len(content_words(sec)) >= 4 and overlap(sec, said) >= 0.6]
        if public and len(public) < len(s.secrets):  # the suspect says it openly, so it is not a secret
            s.secrets = [sec for sec in s.secrets if sec not in public]
            s.private_knowledge += public
            log.append(f"moved {len(public)} openly stated secret(s) of {s.name} to private_knowledge")
        dupes = [pk for pk in s.private_knowledge if any(overlap(pk, sec) >= 0.8 for sec in s.secrets)]
        if dupes:
            s.private_knowledge = [pk for pk in s.private_knowledge if pk not in dupes]
            log.append(f"removed {len(dupes)} private_knowledge item(s) of {s.name} duplicated in secrets")

    grounded_ev = [e for e in cf.evidence if not ungrounded(e.description, story_stems)]
    if len(grounded_ev) < len(cf.evidence) and len(grounded_ev) >= 3:
        log.append(f"dropped {len(cf.evidence) - len(grounded_ev)} invented evidence item(s)")
        cf.evidence = grounded_ev
    for i, e in enumerate(cf.evidence, 1):
        if e.implicates is not None and norm(e.implicates) not in by_norm:
            log.append(f"evidence implicates '{e.implicates}' is not a suspect -> null")
            e.implicates = None
        elif e.implicates is not None:
            e.implicates = by_norm[norm(e.implicates)]
        if e.evidence_id != f"E{i}":
            e.evidence_id = f"E{i}"
    timeline = [t for t in cf.timeline if not ungrounded(t.event, story_stems)]
    if len(timeline) < len(cf.timeline):
        log.append(f"dropped {len(cf.timeline) - len(timeline)} invented timeline event(s)")
    for t in timeline:
        t.witnesses = [by_norm[norm(w)] for w in t.witnesses if norm(w) in by_norm]
    cf.timeline = timeline
    return cf, log


# --------------------------------------------------------------------------- main loop
def make_llms(model: str, base_url: str):
    from langchain_core.prompts import ChatPromptTemplate
    from langchain_ollama import ChatOllama

    llm = ChatOllama(model=model, base_url=base_url, temperature=0.2, num_ctx=8192)
    expand = (ChatPromptTemplate.from_messages([("system", EXPAND_SYSTEM), ("human", EXPAND_USER)])
              .partial(example=FORMAT_SKELETON)
              | llm.with_structured_output(CaseFile))
    judge = (ChatPromptTemplate.from_messages([("system", JUDGE_SYSTEM), ("human", JUDGE_USER)])
             # num_ctx matters: story + case file is ~3-4k tokens; a smaller default window silently
             # truncates the story and makes the judge report "invented" facts.
             | ChatOllama(model=model, base_url=base_url, temperature=0, num_ctx=8192)
             .with_structured_output(GroundingVerdict))
    return expand, judge


def expand_one(case: dict, expand, judge, retries: int) -> tuple[Optional[CaseFile], list[dict]]:
    hints = ""
    known = {k: case.get(k) for k in ("victim", "weapon", "crime_scene") if case.get(k)}
    if known:
        hints = "KNOWN DETAILS (verify against the story): " + json.dumps(known) + "\n"
    feedback, attempts = "", []
    for attempt in range(1, retries + 2):
        try:
            cf: CaseFile = expand.invoke({"story": case["narrative"], "suspects": ", ".join(case["suspects"]),
                                          "culprit": case.get("culprit"), "hints": hints, "feedback": feedback})
        except Exception as exc:  # malformed JSON etc.
            attempts.append({"attempt": attempt, "error": str(exc)[:300]})
            feedback = "\nYOUR PREVIOUS OUTPUT WAS NOT VALID JSON FOR THE SCHEMA. Follow the schema exactly.\n"
            continue
        # Repair what code can fix safely, so a 7B model is only asked to redo what needs judgement.
        cf, repairs = auto_repair(cf, case)
        # Deterministic checks are always serious. The LLM judge is a 7B model and can be over-strict,
        # so only its SERIOUS findings trigger a retry; minor ones are logged and accepted.
        serious, minor = deterministic_checks(cf, case), []
        if not serious:
            verdict: GroundingVerdict = judge.invoke({"story": case["narrative"], "culprit": case.get("culprit"),
                                                      "case_file": cf.model_dump_json(indent=1)})
            serious = [p.claim for p in verdict.problems if p.severity == "serious"]
            minor = [p.claim for p in verdict.problems if p.severity == "minor"]
        attempts.append({"attempt": attempt, "repairs": repairs, "serious": serious, "minor": minor})
        if not serious:
            return cf, attempts
        DRAFTS.mkdir(parents=True, exist_ok=True)
        (DRAFTS / f"{case['case_id']}_attempt{attempt}.json").write_text(
            json.dumps({"serious": serious, "minor": minor, **cf.model_dump()}, indent=2, ensure_ascii=False),
            encoding="utf-8")
        feedback = "\nFIX THESE PROBLEMS FROM YOUR PREVIOUS ATTEMPT:\n- " + "\n- ".join(serious) + "\n"
    return None, attempts


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=os.getenv("OLLAMA_MODEL", "qwen2.5:7b"))
    ap.add_argument("--base-url", default=os.getenv("OLLAMA_BASE_URL", "http://localhost:11434"))
    ap.add_argument("--limit", type=int, default=None, help="only expand the first N unfinished cases")
    ap.add_argument("--retries", type=int, default=2, help="max regenerations per case (self-correction loop)")
    ap.add_argument("--case", nargs="+", default=None, help="only these case ids, e.g. --case mm_000 mm_001")
    args = ap.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    cases = [json.loads(line) for line in CASES.read_text(encoding="utf-8").splitlines() if line.strip()]
    todo = [c for c in cases if not (OUT_DIR / f"{c['case_id']}.json").exists()]
    if args.case:
        todo = [c for c in todo if c["case_id"] in set(args.case)]
    if args.limit:
        todo = todo[: args.limit]
    print(f"{len(cases)} cases, {len(todo)} to expand with {args.model}")

    expand, judge = make_llms(args.model, args.base_url)
    ok = failed = 0
    for case in todo:
        t0 = time.time()
        cf, attempts = expand_one(case, expand, judge, args.retries)
        record = {"case_id": case["case_id"], "seconds": round(time.time() - t0, 1), "attempts": attempts}
        if cf:
            payload = {"case_id": case["case_id"], "suspects_order": case["suspects"], **cf.model_dump(),
                       "model": args.model, "source": case["source"]}
            (OUT_DIR / f"{case['case_id']}.json").write_text(json.dumps(payload, indent=2, ensure_ascii=False),
                                                             encoding="utf-8")
            ok += 1
            status = "ok"
        else:
            failed += 1
            status = "FAILED"
        record["status"] = status
        with LOG.open("a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
        print(f"[{status:6s}] {case['case_id']}  attempts={len(attempts)}  {record['seconds']}s")
    print(f"done: {ok} ok, {failed} failed (see {LOG})")


if __name__ == "__main__":
    main()
