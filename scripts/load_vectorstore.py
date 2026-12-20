"""Step 5 - Embed chunks.jsonl into a persistent Chroma collection.

Uses Ollama embeddings (nomic-embed-text, as in the LangChain lecture). solutions.jsonl is
never loaded. A quick self-test at the end shows the "who knows what" filter working.

Usage:
    ollama pull nomic-embed-text      # once
    python scripts/load_vectorstore.py
    python scripts/load_vectorstore.py --cases mm_002 mm_003 --collection detective_dev   # small dev store
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CHUNKS = ROOT / "data" / "processed" / "chunks.jsonl"
DB_DIR = ROOT / "data" / "chroma"
COLLECTION = "detective_cases"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cases", nargs="*", help="only these case ids (default: all)")
    ap.add_argument("--collection", default=os.getenv("CHROMA_COLLECTION", COLLECTION))
    args = ap.parse_args()

    from langchain_chroma import Chroma
    from langchain_core.documents import Document
    from langchain_ollama import OllamaEmbeddings

    emb = OllamaEmbeddings(model=os.getenv("EMBED_MODEL", "nomic-embed-text"),
                           base_url=os.getenv("OLLAMA_BASE_URL", "http://localhost:11434"))
    records = [json.loads(l) for l in CHUNKS.read_text(encoding="utf-8").splitlines() if l.strip()]
    if args.cases:
        records = [r for r in records if r["metadata"]["case_id"] in set(args.cases)]
    docs = [Document(page_content=r["text"], metadata=r["metadata"], id=r["id"]) for r in records]

    store = Chroma(collection_name=args.collection, embedding_function=emb, persist_directory=str(DB_DIR))
    existing = set(store.get(include=[])["ids"])
    new = [d for d in docs if d.id not in existing]
    for i in range(0, len(new), 256):
        batch = new[i:i + 256]
        store.add_documents(batch, ids=[d.id for d in batch])
        print(f"embedded {min(i + 256, len(new))}/{len(new)}")
    print(f"collection '{args.collection}' now has {len(existing) + len(new)} chunks in {DB_DIR}")

    # self-test: a suspect must only see their own + public chunks
    sample = records[0]["metadata"]["case_id"]
    suspects = sorted({r["metadata"]["visible_to"] for r in records
                       if r["metadata"]["case_id"] == sample} - {"public", "evidence_locker"})
    if suspects:
        who = suspects[0]
        hits = store.similarity_search(
            "Where were you when the victim died?", k=5,
            filter={"$and": [{"case_id": sample}, {"visible_to": {"$in": [who, "public"]}}]})
        leaked = [h for h in hits if h.metadata["visible_to"] not in (who, "public")]
        print(f"self-test ({sample}, asking {who}): {len(hits)} hits, {len(leaked)} leaked -> "
              f"{'PASS' if not leaked else 'FAIL'}")


if __name__ == "__main__":
    main()
