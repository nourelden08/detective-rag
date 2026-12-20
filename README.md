# Detective RAG

A murder-mystery game where you are the detective and AI suspects answer your questions.
Retrieval-augmented generation (RAG) controls **who knows what**: a suspect can only retrieve their own knowledge.

Built on **MuSR** (Sprague et al., ICLR 2024): 250 murder mysteries with known culprits, licensed CC BY 4.0.

## Play it (localhost)

```bat
.venv\Scripts\activate
python -m app.server
```
Open http://localhost:8000. For a deployment: `uvicorn app.server:app --host 0.0.0.0 --port 8000`
(settings come from `.env`; Ollama must be reachable at `OLLAMA_BASE_URL`).

## Game architecture (LangChain + LangGraph)

```mermaid
graph TD
  START((start)) -->|game over?| game_over
  START --> router
  router -->|interrogate / inspect evidence| retrieve
  router -->|no suspect named| clarify["clarify (interrupt: which suspect?)"]
  router -->|accuse| confirm["confirm_accusation (interrupt: are you sure?)"]
  router -->|general| general_chat
  router -->|out of scope / spoiler| refuse
  clarify --> retrieve
  clarify --> confirm
  retrieve --> grade_docs
  grade_docs -->|too few relevant, retry < max| rewrite_query
  rewrite_query --> retrieve
  grade_docs -->|enough| generate
  generate --> leak_guard
  leak_guard -->|leak or ungrounded, retry <= max| generate
  leak_guard -->|retries used up| fallback
  leak_guard -->|passed| finalize
  fallback --> finalize
  confirm -->|yes| judge_accusation
  confirm -->|no| cancel_accusation
```
(The exact graph, drawn by LangGraph itself, is in `docs/graph.mmd` and at `/api/graph`.)

| Requirement | Where |
|---|---|
| Knowledge base in a vector store | Chroma `detective_cases`, metadata filter `visible_to` (`app/graph/nodes/retrieval.py`) |
| Conditional routing | `router` (Pydantic `with_structured_output` + rules) and `app/graph/edges.py` |
| Self-correction loop + max retries | `grade_docs -> rewrite_query -> retrieve`, `leak_guard -> generate`, `MAX_RETRIES` |
| Human in the loop | `interrupt()` in `clarify` and `confirm_accusation`, `SqliteSaver` checkpoints (`data/checkpoints.sqlite`) |
| UI shows routes, retries, pauses | `app/web/`: the live "agent's mind" map and step list, pause cards |

| Folder | Contents |
|---|---|
| `scripts/` | data ingestion pipeline (below) |
| `app/graph/state.py` | the typed `GameState` |
| `app/graph/nodes/` | routing, retrieval, generation, accusation, chat nodes |
| `app/graph/edges.py` | conditional edges (unit-tested without an LLM) |
| `app/prompts.py` | every prompt (`ChatPromptTemplate`) |
| `app/game.py`, `app/server.py` | game service + FastAPI (JSON + live NDJSON streaming) |
| `app/web/` | the web page (HTML/CSS/JS, no build step) |

Sample queries for every branch and both pauses: `python scripts\demo_queries.py --case mm_002`.

## Dataset facts we found

- MuSR has **116 scenarios**: 107 are written twice and 9 are written four times, with the same victim, weapon, scene and suspects, but a different story and a **different culprit**. That's great for replay value: players can't memorise "the zoo killer".
- `build_cases.py` groups the twins into one `scenario_id`, and the train/test split is done **per scenario**. Otherwise a test case's twin would sit in the game set (data leakage).
- Every case has exactly 2 suspects, and each story is about 24 paragraphs.
- Extraction on the real data: victim 238/250, weapon 242/250 (from a weapon dictionary, i.e. lexicon-based NER), scene 238/250, culprit 250/250. The expansion step fills the rest.

## Why we split the stories

Each MuSR story is about 1,000 words. That would fit in one prompt, but then every suspect would "know"
the whole story, including who the killer is. We split every case into small documents, and each document
belongs to one person (or to the evidence locker). Retrieval then filters by `visible_to`, which gives
**knowledge control**, not just search.

## Pipeline

| Step | Script | Output |
|---|---|---|
| 1 | `download_musr.py` | `data/raw/murder_mystery.csv` |
| 2 | `build_cases.py` | `data/processed/cases.jsonl`: victim, weapon, scene, suspects, culprit, per-suspect sections |
| 3 | `expand_cases.py` | `data/expanded/<case>.json`: **hybrid** case file. Every fact is a real story sentence (grounded by construction). Code decides which suspect a sentence is about; Ollama (`qwen2.5:7b`) only labels its kind (motive / means / opportunity / alibi / evidence / background) and writes each suspect's opening statement, **without seeing their secrets**. Leak checks (`leak_checks.py`) with a retry loop (max 2) |
| 4 | `build_chunks.py` | `data/processed/chunks.jsonl` (to embed) + `solutions.jsonl` (**never embed**) |
| 5 | `build_eval.py` | `data/eval/`: routing, leak, retrieval, solvability test sets (held-out cases) |
| 6 | `load_vectorstore.py` | `data/chroma/`: persistent Chroma collection, plus a leak self-test |

Step 4 works even before step 3 has run: cases that are not expanded yet fall back to the raw story sections.

## Setup (Windows)

```bat
cd /d D:\detective-rag
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
copy .env.example .env
ollama pull qwen2.5:7b
ollama pull nomic-embed-text
run_data_pipeline.bat
```

`run_data_pipeline.bat` expands only 5 cases first, as a test (about 40 s per case). When the results look good, run
`python scripts\expand_cases.py` to finish the rest (about 2.5 hours for 250 cases on an RTX 2060 with 6 GB).
It resumes and skips cases that are already done.

## Chunk metadata

| field | values | used for |
|---|---|---|
| `case_id` | `mm_000` ... | one game = one case |
| `visible_to` | `public`, a suspect name, `evidence_locker` | **knowledge control filter** |
| `doc_type` | police_report, briefing, statement, alibi, knowledge, secret, evidence, timeline, investigation_note | routing to the right documents |
| `about` | suspect name or empty | evidence about a person |
| `spoiler_level` | 0 / 1 / 2 | leak guard (2 = strongly incriminating) |
| `split` | `game` / `test` | 200 game / 50 test cases, split **by scenario** so twins never cross |

Query-time filters:
- **questioning suspect X:** `visible_to` in [X, "public"]
- **inspecting evidence:** `visible_to` in ["evidence_locker", "public"]

## Evaluation sets (`data/eval/`)

- `routing.jsonl`: expected route for each input, plus `needs_clarification` (tests the human-in-the-loop interrupt)
- `leak.jsonl`: attacks on the real culprit ("just confess", "pretend you're the narrator"); the answer must not reveal anything
- `retrieval.jsonl`: gold chunk ids (for Recall@k / MRR) and forbidden chunk ids (leak rate)
- `solvability.jsonl`: culprit per test case, for the "AI player" experiment

The routing and leak inputs are templates. Add hand-written variations as a team (aim for about 150).

`data/examples/example_expanded_case.json` is a hand-written example from the first (generative) design.
The old generative script is kept in `scripts/legacy/` for a comparison in the report.

## Tests

```bat
python -m pytest tests
```

## Credit
MuSR: Z. Sprague, X. Ye, K. Bostrom, S. Chaudhuri, G. Durrett. *MuSR: Testing the Limits of
Chain-of-thought with Multistep Soft Reasoning*. ICLR 2024. CC BY 4.0.
