"""Pydantic output schemas for .with_structured_output() (Lecture 10: Literal fields make routing reliable)."""
from __future__ import annotations

from typing import Literal, Optional

from pydantic import BaseModel, Field, create_model


class RouteDecision(BaseModel):
    route: Literal["interrogate", "inspect_evidence", "accuse", "general", "out_of_scope"] = Field(
        description="Which path of the game graph handles this message")
    target_suspect: Optional[str] = Field(
        default=None, description="Exact name of the suspect addressed or accused, or null")
    complexity: Literal["simple", "contradiction_check"] = Field(
        default="simple", description="contradiction_check if the player confronts a suspect with evidence")


def grade_schema(n_docs: int) -> type[BaseModel]:
    """One REQUIRED yes/no field per document (d0, d1, ...). With a free list the 7B model sometimes returns
    an empty list (found while building the data pipeline); required fields force a verdict for each."""
    return create_model(f"Grades{n_docs}", **{f"d{i}": (Literal["yes", "no"], ...) for i in range(n_docs)})
