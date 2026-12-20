"""All settings in one place. Values come from .env (see .env.example), with safe defaults."""
from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[1]
load_dotenv(ROOT / ".env")

# models (Ollama runs locally, no API key)
OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "qwen2.5:7b")
EMBED_MODEL = os.getenv("EMBED_MODEL", "nomic-embed-text")

# data
CHROMA_DIR = Path(os.getenv("CHROMA_DIR", ROOT / "data" / "chroma"))
COLLECTION = os.getenv("CHROMA_COLLECTION", "detective_cases")
CASES_FILE = ROOT / "data" / "processed" / "cases.jsonl"
EXPANDED_DIR = ROOT / "data" / "expanded"
SOLUTIONS_FILE = ROOT / "data" / "processed" / "solutions.jsonl"  # only judge_accusation reads this
CHECKPOINT_DB = Path(os.getenv("CHECKPOINT_DB", ROOT / "data" / "checkpoints.sqlite"))

# graph behaviour
MAX_RETRIES = int(os.getenv("MAX_RETRIES", "2"))        # self-correction loop limit (rewrite / regenerate)
TOP_K_SIMPLE = int(os.getenv("TOP_K_SIMPLE", "4"))      # chunks for a simple question
TOP_K_COMPLEX = int(os.getenv("TOP_K_COMPLEX", "8"))    # chunks for a contradiction check
MIN_RELEVANT = int(os.getenv("MIN_RELEVANT", "1"))      # grade_docs threshold: relevant chunks needed
MIN_GROUNDEDNESS = float(os.getenv("MIN_GROUNDEDNESS", "0.5"))  # leak_guard threshold
