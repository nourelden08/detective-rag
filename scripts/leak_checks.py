"""Kept for the data scripts: the checks now live in app/leak_checks.py (shared with the game's leak_guard)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from app.leak_checks import *  # noqa: E402,F401,F403
from app.leak_checks import (overlap, solution_leaks, split_sentences, stems,  # noqa: E402,F401
                             ungrounded, content_words)
