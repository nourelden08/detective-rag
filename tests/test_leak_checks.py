"""Unit tests for app/leak_checks.py (run: python -m pytest tests).

Every case here is a real false positive or false negative found while building the data pipeline.
"""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from app.leak_checks import solution_leaks, split_sentences, ungrounded, stems  # noqa: E402

SUSPECTS = ["Ana", "Harry"]


@pytest.mark.parametrize("text, leaks", [
    # real leaks: a suspect (or "I") does the violent act
    ("Ana used them to subdue Mack.", True),
    ("Ana hit Mack with the nunchaku.", True),
    ("Ana stabbed Mack in the back.", True),
    ("I killed him.", True),
    ("Then I struck him with the nunchaku.", True),
    # not leaks: passive, nouns, possessives, negation, motive/means talk
    ("Mack was killed with nunchaku.", False),
    ("Harry was seen before the murder took place.", False),
    ("I was still in shock about Mack's murder.", False),
    ("I came back, shaken by Mack’s killing.", False),
    ("But that doesn't mean I killed him.", False),
    ("Harry had a motive to kill Timothy.", False),
    ("Harry had the means to kill him as he owns a gun.", False),
    ("Harry wanted to kill Timothy for years.", False),
    ("A syringe similar to the one used to kill Daniel was found.", False),
])
def test_solution_leaks(text, leaks):
    assert solution_leaks(text, SUSPECTS) is leaks


def test_names_must_match_whole_words():
    # the victim "Mack" must not count as the suspect "Mackenzie"
    assert solution_leaks("Mack hit the wall.", ["Mackenzie"]) is False


def test_split_sentences_glues_short_fragments():
    out = split_sentences('"Yeah," he said. Mackenzie shifted on his feet, looking away before answering.')
    assert len(out) == 1


def test_ungrounded_catches_invented_detail():
    story = stems("Mackenzie bought nunchaku a week before. The security cameras showed him at the shop.")
    assert ungrounded("Ana knows the nunchaku are stored in the equipment shed.", story)
    assert not ungrounded("Security cameras showed Mackenzie buying nunchaku.", story)
