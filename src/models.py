from __future__ import annotations
from typing import List, Optional, TypedDict, Any, Dict
from pydantic import BaseModel, Field, field_validator

class Range(BaseModel):
    min: Optional[float] = None
    max: Optional[float] = None

class Plan(BaseModel):
    """
    LLM produces this. We enforce EXACT element set search using chemsys + nelements.
    """
    include_elements: List[str] = Field(
        ..., description="Exact set of elements, e.g. ['Cs','Sn','I']"
    )
    band_gap: Optional[Range] = None           # {min, max} in eV
    e_above_hull_max: float = 0.05             # <= 50 meV/atom by default
    crystal_system: Optional[str] = None       # e.g. 'cubic'
    spacegroup_symbol: Optional[str] = None    # e.g. 'Pm-3m'
    top_k: int = 30

    @field_validator("include_elements")
    @classmethod
    def norm_elems(cls, v: List[str]):
        norm = sorted({e.strip().capitalize() for e in v if e.strip()})
        if not norm:
            raise ValueError("include_elements cannot be empty")
        return norm

class State(TypedDict):
    user_query: str
    plan: Plan | None
    candidates: List[Dict[str, Any]] | None  # [{idx, material_id, formula, spacegroup}]
    picks: List[int] | None
    downloads: List[str] | None              # saved file paths
