# Detective RAG: a simple guide to the code

This guide explains how the game works inside: the knowledge base, the chunks, the LangGraph, and the
LangChain parts. It links each part to what we studied in the course.

---

## Part 0: First, "knowledge graph" vs "knowledge base"

There is **no knowledge graph** in this project. We have two different things with similar names:

| Name | What it is in our project | File |
|---|---|---|
| **Knowledge base** | All the facts of all 250 cases, cut into small pieces ("chunks") and stored in a **vector database** (Chroma). This is the "R" (retrieval) in RAG. | `data/chroma/` (built by `scripts/load_vectorstore.py`) |
| **LangGraph** (the "graph") | Not a graph of facts. It is a **graph of steps**: boxes (nodes) = steps like "search notes" or "check the answer"; arrows (edges) = which step comes next. | `app/graph/` |

A real "knowledge graph" stores facts as `(person) --knows--> (fact)` links. We don't need one. We get the
same effect ("who knows what") with a simple tag on every chunk: `visible_to`.

---

## Part 1: The most important files

| # | File | What it does | Course topic |
|---|---|---|---|
| 1 | `scripts/build_chunks.py` | Cuts every case into chunks and tags each chunk with who may see it | RAG: chunking (Lecture 8) |
| 2 | `scripts/load_vectorstore.py` | Turns chunks into vectors (embeddings) and saves them in Chroma | Vector DBs, embeddings |
| 3 | `app/llm.py` | Creates the LLM (`ChatOllama`), the embeddings and the Chroma store | LangChain |
| 4 | `app/prompts.py` | Every prompt of the game (`ChatPromptTemplate`) | LangChain prompts |
| 5 | `app/graph/state.py` | The shared "memory" that flows through the graph | LangGraph state (Lecture 10) |
| 6 | `app/graph/schemas.py` | Pydantic models that force the LLM to answer in a fixed shape | Structured output |
| 7 | `app/graph/nodes/*.py` | The steps (nodes) of the graph | LangGraph nodes |
| 8 | `app/graph/edges.py` | The decisions: which node runs next | Conditional edges |
| 9 | `app/graph/builder.py` | Connects nodes + edges into one graph | `StateGraph` |
| 10 | `app/game.py` | Starts a game, sends a question, answers a pause | Checkpointing, `interrupt` |
| 11 | `app/server.py` + `app/web/` | The website (FastAPI + HTML/JS) | UI requirement |

The rest (`scripts/download_musr.py`, `build_cases.py`, `expand_cases.py`, `build_eval.py`, `evaluate.py`)
prepares the data and measures the results.

---

## Part 2: The knowledge base and the chunks

### 2.1 What is a chunk?
A chunk is **one small piece of text** from a case, plus a **label** (metadata) that says what it is and
who may see it. We have **10,788 chunks** for 250 cases (about 43 per case).

A real chunk from `data/processed/chunks.jsonl`:

```json
{"id": "mm_000::003",
 "text": "Mackenzie's alibi: I was bungee jumping, like Mack, and then I left the park...",
 "metadata": {"case_id": "mm_000", "visible_to": "Mackenzie", "doc_type": "alibi",
              "about": "Mackenzie", "spoiler_level": 0, "split": "test", "ref": "alibi", "part": 0}}
```

### 2.2 The metadata fields (the labels)

| Field | Meaning |
|---|---|
| `case_id` | Which mystery (`mm_000` ... `mm_249`) |
| `visible_to` | **The most important field.** Who can see this chunk: `public` (everyone), a **suspect's name** (only that suspect), or `evidence_locker` (the case file / evidence) |
| `doc_type` | What kind of text: `police_report`, `briefing`, `statement`, `alibi`, `knowledge`, `secret`, `evidence`, `investigation_note`, `timeline` |
| `about` | Which suspect the fact is about |
| `spoiler_level` | 0 = harmless, 1 = a clue, 2 = strongly points to the killer |
| `split` | `game` (playable) or `test` (kept for evaluation) |

Our numbers:

| `doc_type` | Chunks | | `visible_to` | Chunks |
|---|---|---|---|---|
| secret | 4,014 | | one suspect only | 8,546 |
| knowledge | 3,532 | | evidence_locker | 1,742 |
| evidence | 1,277 | | public | 500 |
| statement / alibi | 500 / 500 | | | |
| investigation_note | 465 | | | |
| police_report / briefing | 250 / 250 | | | |

### 2.3 How the chunks are made: `scripts/build_chunks.py`

1. **`split_text(text)`**: cuts long text with LangChain's `RecursiveCharacterTextSplitter`
   (`chunk_size=900` characters, `chunk_overlap=180` = 20%). It tries to cut at paragraphs first, then lines,
   then sentences. **Course link:** this is the same splitter as the RAG notebook (Lecture 8: chunking).
   In practice most of our facts are **one sentence**, so they are rarely cut.
2. **`ChunkWriter.add(...)`**: writes one chunk with its id (`mm_000::003`) and its metadata.
3. **`from_expanded(...)`**: for each case it creates:
   - the police report and a short briefing → `public`
   - each suspect's statement, alibi, private knowledge and secrets → `visible_to = <that suspect>`
   - evidence, case notes and the timeline → `evidence_locker`
   - a timeline event **witnessed by a suspect** is written **twice** (once for the evidence locker, once
     for that suspect). Chroma labels cannot hold a list, so "known by 2 people" = 2 chunks.
4. **`main()`**: writes `chunks.jsonl` and, separately, `solutions.jsonl` (who the killer is).
   **The solutions file is NEVER put in the vector store**, so no search can ever find the answer.

### 2.4 How the chunks become a knowledge base: `scripts/load_vectorstore.py`

1. Each chunk becomes a LangChain **`Document`** (`page_content` = text, `metadata` = labels).
2. **`OllamaEmbeddings(model="nomic-embed-text")`** turns each text into a vector (a list of numbers that
   represents its meaning). **Course link:** embeddings, like Word2Vec/GloVe but for whole sentences.
3. **`Chroma(...).add_documents(...)`** saves them in `data/chroma/`, in batches of 256.
   Chroma uses an **HNSW index** for fast nearest-neighbour search. **Course link:** vector DBs (HNSW/IVF).
4. **Self-test** at the end: it asks a suspect "Where were you when the victim died?" with the filter and
   checks that **no other suspect's chunk** comes back. Our result: **PASS**.

### 2.5 The key idea: the knowledge filter ("who knows what")

In `app/graph/nodes/retrieval.py`:

```python
def knowledge_filter(state):
    case = {"case_id": state["case_id"]}
    if state["route"] == "interrogate":
        visible = [state["target_suspect"], "public"]   # a suspect knows own facts + public facts
    else:
        visible = ["evidence_locker", "public"]         # the case file
    return {"$and": [case, {"visible_to": {"$in": visible}}]}
```

When you question **Ana**, the search can only find Ana's chunks plus public ones. **Mackenzie's secrets are
never found**, so the AI playing Ana **cannot** know them. Without this filter, 77% of questions would pull
at least one forbidden chunk (report, section 5.1). This is the answer to "why RAG and not the whole story in
the prompt?".

---

## Part 3: The LangGraph (the most important part)

### 3.1 The big picture

```mermaid
flowchart TD
    START((START)) -->|game finished?| game_over
    START --> router
    router -->|no suspect named| clarify
    router -->|interrogate / inspect evidence| retrieve
    router -->|accuse| confirm_accusation
    router -->|general| general_chat
    router -->|out of scope| refuse
    clarify -->|still unclear| clarify
    clarify --> retrieve
    clarify --> confirm_accusation
    retrieve --> grade_docs
    grade_docs -->|too few relevant| rewrite_query
    rewrite_query --> retrieve
    grade_docs -->|enough relevant| generate
    generate --> leak_guard
    leak_guard -->|failed, retries left| generate
    leak_guard -->|failed, no retries| fallback
    leak_guard -->|passed| finalize
    fallback --> finalize
    confirm_accusation -->|yes| judge_accusation
    confirm_accusation -->|no| cancel_accusation
    finalize --> END((END))
    judge_accusation --> END
    cancel_accusation --> END
    general_chat --> END
    refuse --> END
    game_over --> END
```

**One player question = one trip through this graph**, from START to END. Some trips pause in the middle
(the two human-in-the-loop nodes) and continue when the player answers.

### 3.2 The state: `app/graph/state.py`

The **state** is a Python dictionary that every node can read. Each node returns **only the fields it
changes**, and LangGraph merges them in. **Course link:** Lecture 10, "a central, typed state object".

We use `TypedDict` (`class GameState(TypedDict)`), with two kinds of fields:

1. **Whole-game fields** (kept for the whole game): `case_id`, `suspects`, `victim`, `messages`,
   `evidence_found`, `interviews`, `phase`.
2. **One-turn fields** (reset by the router at every new question): `question`, `route`,
   `target_suspect`, `complexity`, `query`, `retrieved_docs`, `relevant_docs`, `retry_count`,
   `draft_answer`, `leak_report`, `accusation`, `verdict`.

**Reducers.** Normally a new value **replaces** the old one. Three fields use `Annotated[..., reducer]`
so new values are **added** to the list instead:

```python
messages: Annotated[list[AnyMessage], add_messages]   # chat history grows
evidence_found: Annotated[list[str], operator.add]    # clues grow
trace: Annotated[list[dict], operator.add]            # the step log grows (shown live in the UI)
```

### 3.3 Building the graph: `app/graph/builder.py`

**`build_graph(checkpointer)`**:
1. `g = StateGraph(GameState)` creates an empty graph that uses our state.
2. `g.add_node("router", router)` × 15 adds each step (name + Python function).
3. `g.add_edge("retrieve", "grade_docs")` adds a **fixed** arrow: after retrieve, ALWAYS grade.
4. `g.add_conditional_edges("grade_docs", edges.route_after_grading, ["generate", "rewrite_query"])` adds a
   **decision** arrow: a function looks at the state and returns the name of the next node.
   **Course link:** conditional edges (the "conditional routing" requirement).
5. `g.add_edge(last, END)` × 6: these nodes end the turn.
6. `g.compile(checkpointer=...)` turns it into a runnable app.

**`sqlite_checkpointer()`**: returns a `SqliteSaver` that saves the state **after every node** into
`data/checkpoints.sqlite`. Each game has its own `thread_id` (like `mm_232-b9c56184`). This is why:
- a paused game can continue later,
- the game survives a server restart,
- `interrupt()` works at all (it needs a checkpointer).

### 3.4 The edges (decisions): `app/graph/edges.py`

Each function reads the state and returns **the name of the next node**. No LLM here, so they are fast and
are tested in `tests/test_edges.py`.

| Function | Decides | Rule |
|---|---|---|
| `route_entry` | at START | game already `solved`/`failed` → `game_over`, else `router` |
| `route_after_router` | after the router | interrogate/accuse with **no target** → `clarify`; else by route: retrieve / confirm_accusation / general_chat / refuse |
| `route_after_clarify` | after the player answers "which suspect" | still no valid name → ask again; accuse → `confirm_accusation`; else `retrieve` |
| `route_after_grading` | **self-correction loop 1** | at least `MIN_RELEVANT` (1) relevant chunk → `generate`; else if `retry_count < MAX_RETRIES` (2) → `rewrite_query`; else give up → `generate` (answers "I don't know") |
| `route_after_leak_guard` | **self-correction loop 2** | passed → `finalize`; failed and retries left → `generate` again; no retries → `fallback` |
| `route_after_confirm` | after "Are you sure?" | yes → `judge_accusation`; no → `cancel_accusation` |

The **max retry counter** (`retry_count`, max 2, set in `.env` as `MAX_RETRIES`) stops infinite loops.
**Course requirement:** "iterative feedback loop with a max retry counter".

### 3.5 The nodes, one by one

Every node is a normal Python function: **state in → dictionary of changes out**. All of them use the
`@traced("name")` decorator (`nodes/common.py`), which adds the node name and its time in milliseconds to
`trace`. The website reads this trace to light up "The agent's mind".

#### Node 1: `router` (`nodes/routing.py`): "What does the player want?"
1. **Rule first:** if the question asks to be *told* the killer ("who is the killer?"), the regex
   `SPOILER_REQUEST` sends it to `out_of_scope` without calling the LLM. **Course link:** regex (Lecture 1).
2. Otherwise **LLM with structured output**:
   ```python
   chain = ROUTER_PROMPT | get_llm().with_structured_output(RouteDecision)
   decision = chain.invoke({...})
   ```
   `RouteDecision` (Pydantic, in `schemas.py`) forces the answer to be one of 5 routes:
   `interrogate | inspect_evidence | accuse | general | out_of_scope`, plus a `complexity`.
3. **Rules after the LLM** (added after the evaluation found mistakes): "how do I play" → `general`;
   "Did you know the victim?" (says "you" but names nobody) → `interrogate`.
4. **The target suspect is never guessed:** it is the one suspect **named** in the message, or, for a
   follow-up with "you", the suspect you are already talking to. Otherwise `None` → the graph asks you.
5. `complexity = "contradiction_check"` if you confront the suspect ("you said...", "you lied", "evidence").
   Then retrieval takes 8 chunks instead of 4.
6. It **resets the one-turn fields** (`retry_count = 0`, empty docs, ...).

#### Node 2: `clarify` (`nodes/routing.py`): human-in-the-loop pause #1
```python
answer = interrupt({"type": "clarify", "message": "Which suspect do you want to question: A or B?",
                    "options": suspects})
```
- `interrupt()` **stops the graph** and saves the state. The website shows the question with a photo
  button per suspect.
- When the player clicks, the server calls `graph.stream(Command(resume="Ana"), ...)`, and `interrupt()`
  **returns** `"Ana"`. The node then continues from that line.
- `match_name()` turns the free answer into an exact suspect name.
**Course requirement:** HITL with checkpointing + `interrupt()` (clarification).

#### Node 3: `retrieve` (`nodes/retrieval.py`): "Search the notes"
1. Picks `k` = 4 (simple) or 8 (contradiction check).
2. Builds the **knowledge filter** (Part 2.5).
3. ```python
   retriever = get_vectorstore().as_retriever(search_kwargs={"k": k, "filter": flt})
   docs = retriever.invoke(state["query"])
   ```
   This is the LangChain **retriever**: embed the question, find the `k` nearest chunks **among the
   allowed ones**. **Course link:** dense retrieval (DPR idea, Lecture 8).
4. For evidence questions, it **always adds the police report**, because similarity search sometimes missed
   it.

#### Node 4: `grade_docs` (`nodes/retrieval.py`): evaluator #1, "Are these chunks useful?"
- The LLM reads the question and every chunk and answers **yes/no for each one**.
- `grade_schema(n)` creates a Pydantic model with one **required** field per chunk (`d0`, `d1`, ...). We
  first tried a free list, but the 7B model sometimes returned an empty list, so we force one answer each.
- Keeps only the "yes" chunks in `relevant_docs`.

#### Node 5: `rewrite_query` (`nodes/retrieval.py`): "Search again with better words"
- Runs only if no chunk was relevant.
- `REWRITE_PROMPT | get_llm() | StrOutputParser()` makes a shorter search query (keeps names, places,
  objects; adds synonyms).
- **`retry_count += 1`**, then the graph goes back to `retrieve`. This is self-correction loop 1.

#### Node 6: `generate` (`nodes/generation.py`): "Write the answer"
Two cases:
1. **Interrogate**: the AI plays the suspect.
   - Splits the relevant chunks into **"facts you admit"** and **"facts you would rather hide"** (the
     `secret` chunks).
   - `SUSPECT_PROMPT` rules: answer in character, use ONLY these facts, **never confess**, deflect secrets
     (or reluctantly admit them if confronted with evidence).
   - `_interview_history()` gives the suspect **only their own** past conversation, so a suspect never
     "hears" what the other suspect said.
   - `temperature=0.3`: a little creativity for a natural voice.
2. **Inspect evidence**: the "case file" answers with cited bullet points (`EVIDENCE_PROMPT`). The police
   report is put **first**, because the 7B model ignored it when it came after noisy chunks ("lost in the
   middle").
- If the last answer was rejected, `_question_with_feedback()` tells the model **why** ("it names the
  killer"), so the second try is better.

#### Node 7: `leak_guard` (`nodes/generation.py`): evaluator #2, "Is the answer safe and true?"
Checks the **answer** (the grader checked the **chunks**). Three checks, no LLM (fast):
1. `solution_leaks()` (`app/leak_checks.py`): does it describe a suspect attacking the victim? (a confession)
2. `REVEAL` regex: "the killer is...", "I did it".
3. `groundedness()`: what share of the answer's words appear in the retrieved notes? Below **0.5** = it
   invented facts. Short answers and honest "I don't know" count as grounded.
- If any check fails: `passed = False` and **`retry_count += 1`** → self-correction loop 2.

#### Node 8: `fallback`: the safe answer
If retries are used up, it replaces the answer with "I don't remember anything about that, detective."
Better a boring answer than a leaked secret.

#### Node 9: `finalize`: deliver the answer
1. Adds the answer to `messages` as an `AIMessage` with the speaker's name (`Ana`, `case_file`, ...).
2. Saves the Q&A into `interviews[suspect]` (the suspect's own memory).
3. For evidence: adds the new clue texts to `evidence_found` (the "Clues you found" board).

#### Node 10: `confirm_accusation` (`nodes/accusation.py`): human-in-the-loop pause #2
```python
answer = interrupt({"type": "confirm",
                    "message": "Final accusation: Ana killed Mack. This cannot be undone. Are you sure?",
                    "options": ["yes", "no"]})
```
An accusation cannot be undone, so the graph **must** get a human "yes". **Course requirement:** HITL
approval.

#### Node 11: `judge_accusation`: "Was the player right?"
- `_solution()` is **the only code that reads `solutions.jsonl`**. The LLM never sees it.
- Sets `verdict` and `phase = "solved"` or `"failed"`.

#### Nodes 12-15: `cancel_accusation`, `general_chat`, `refuse`, `game_over`
- `cancel_accusation`: "Accusation withdrawn. Keep investigating."
- `general_chat`: the game master explains how to play (LLM, no retrieval).
- `refuse`: fixed message for off-topic or "just tell me the killer".
- `game_over`: the case is finished, no more questions.

### 3.6 Running the graph: `app/game.py` (`GameService`)

| Function | What it does | LangGraph feature |
|---|---|---|
| `new_game(case_id)` | Makes a new `thread_id` and saves the starting state (police report, suspects) | `graph.update_state(cfg, init, as_node="finalize")` |
| `status(thread_id)` | Reads the saved state: phase, clues, verdict, and **is the game paused?** | `graph.get_state(cfg)`, `snap.interrupts` |
| `stream(thread_id, text=...)` | Runs one question and sends each finished node to the website live | `graph.stream(payload, cfg, stream_mode="updates")` |
| `stream(thread_id, answer=...)` | Answers a pause and continues the graph | `Command(resume=answer)` |
| `send` / `resume` | Same, without live streaming (used by tests and evaluation) | `graph.invoke(...)` |

`cfg = {"configurable": {"thread_id": thread_id}}` tells LangGraph **which game** to load and save.

---

## Part 4: The LangChain parts (and where they are)

| LangChain tool | What it does | Where we use it |
|---|---|---|
| `ChatOllama` | Talks to the local LLM (`qwen2.5:7b`, `num_ctx=4096`) | `app/llm.py` → `get_llm()` |
| `OllamaEmbeddings` | Text → vector (`nomic-embed-text`) | `app/llm.py`, `load_vectorstore.py` |
| `Chroma` | The vector database (knowledge base) | `app/llm.py` → `get_vectorstore()` |
| `Document` | One chunk: `page_content` + `metadata` | `load_vectorstore.py`, `common.py` |
| `RecursiveCharacterTextSplitter` | Cuts long text into chunks | `build_chunks.py` |
| `.as_retriever(search_kwargs={"k", "filter"})` | Similarity search with a metadata filter | `retrieve` node |
| `ChatPromptTemplate.from_messages([...])` | A prompt with `{placeholders}` and system/human roles | `app/prompts.py` (all prompts) |
| `MessagesPlaceholder("chat_history")` | Inserts past messages into a prompt | router, suspect, general prompts |
| **LCEL pipe** `prompt \| llm \| parser` | Chains steps: fill prompt → call LLM → clean output | every LLM node |
| `StrOutputParser()` | Turns the LLM message into plain text | `generate`, `rewrite_query`, `general_chat` |
| `.with_structured_output(PydanticModel)` | Forces the LLM to return a fixed structure | `router` (`RouteDecision`), `grade_docs` (`grade_schema`) |
| `HumanMessage`, `AIMessage` | Chat messages (player / AI) | state `messages`, `finalize`, `game.py` |

### How an LCEL chain works (example from `rewrite_query`)

```python
chain = REWRITE_PROMPT | get_llm() | StrOutputParser()
new_query = chain.invoke({"question": "...", "query": "..."})
```
1. `REWRITE_PROMPT` fills `{question}` and `{query}` → a list of chat messages.
2. `get_llm()` sends them to qwen2.5:7b → an `AIMessage`.
3. `StrOutputParser()` takes out the text.

The `|` symbol is LCEL (LangChain Expression Language): the output of the left side becomes the input of
the right side. **Course link:** LangChain lecture (LCEL, Pydantic structured output).

---

## Part 5: One question, step by step (example)

Player types: **"Ana, where were you that night?"**

1. `game.py` adds a `HumanMessage` and calls `graph.stream(...)`.
2. `route_entry`: game not finished → `router`.
3. `router`: LLM says `interrogate`; "Ana" is named → `target_suspect = "Ana"`; `complexity = simple`.
4. `route_after_router`: has a target → `retrieve`.
5. `retrieve`: filter = `case mm_000 AND visible_to in ["Ana", "public"]`; finds the 4 nearest chunks.
6. `grade_docs`: LLM says d0 yes, d1 no, d2 yes, d3 yes → 3 relevant.
7. `route_after_grading`: 3 ≥ 1 → `generate`.
8. `generate`: Ana's alibi is "admit", her secret is "hide" → "I was at the park until 9, then I went home."
9. `leak_guard`: no confession, no reveal, groundedness 0.92 ≥ 0.5 → passed.
10. `finalize`: adds the answer as an `AIMessage(name="Ana")`, saves it in `interviews["Ana"]`.
11. END. The checkpointer has saved everything. The website has lit up each node as it finished.

---

## Part 6: The 5 course requirements and where they are in the code

| # | Requirement | Where |
|---|---|---|
| 1 | Custom domain + knowledge base in a vector store | MuSR cases → `build_chunks.py` → Chroma (`load_vectorstore.py`) |
| 2 | Conditional routing | `router` node + `edges.route_after_router` (5 routes) |
| 3 | Self-correction loop with max retries | Loop 1: `grade_docs` → `rewrite_query` → `retrieve`. Loop 2: `leak_guard` → `generate` → `fallback`. Shared `retry_count`, max 2 |
| 4 | Human-in-the-loop with checkpointing + `interrupt()` | `clarify` and `confirm_accusation` + `SqliteSaver` |
| 5 | UI showing routes, retries and pauses | `app/web/` ("The agent's mind" map, pause cards) |

---

## Part 7: Questions the professor may ask (short answers)

1. **Why RAG and not the whole story in the prompt?** Then every suspect would know everything, including
   the killer. The `visible_to` filter makes each suspect know only their own facts.
2. **Is there a knowledge graph?** No. It is a vector knowledge base with metadata filters. The LangGraph
   is a graph of steps, not of facts.
3. **What is a chunk here?** One fact (usually one sentence) plus labels. 10,788 in total.
4. **Why two evaluators?** `grade_docs` checks the **input** (are the chunks useful?), `leak_guard` checks
   the **output** (is the answer safe and grounded?).
5. **What stops an infinite loop?** `retry_count`, max 2, checked in `edges.py`.
6. **How does a pause survive a restart?** `SqliteSaver` saves the state after every node; `interrupt()`
   stops, and `Command(resume=...)` continues from the same node.
7. **Why Pydantic structured output?** The LLM must return exactly one of 5 routes; free text would break
   the edge functions.
8. **Where is the solution stored?** Only in `solutions.jsonl`, read only by `judge_accusation`. It is never
   embedded.
