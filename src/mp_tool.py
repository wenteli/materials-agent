from __future__ import annotations
import os
from typing import Dict, Any, List
from pathlib import Path

from mp_api.client import MPRester

mp_key = "uRSOB57NNuzKpAHSUMAg2iTJkTucCej7"

def _chemsys_from_elements(elems: List[str]) -> str:
    return "-".join(sorted(elems))

def search_exact_elements(
    *,
    include_elements: List[str],
    fields: List[str],
    band_gap=None,
    e_above_hull_max: float | None = 0.05,
    crystal_system: str | None = None,
    spacegroup_symbol: str | None = None,
    top_k: int = 60,
):
    """
    Query Materials Project for candidates that contain EXACTLY the given element set.
    Implements exactness as: chemsys + nelements=len(elements).
    """
    if not mp_key:
        raise RuntimeError("Missing MP_API_KEY")

    filters: Dict[str, Any] = {
        "num_elements": len(include_elements),  # ensures no extra elements
        "crystal_system": crystal_system,
        "spacegroup_symbol": spacegroup_symbol,
    }
    if e_above_hull_max is not None:
        filters["energy_above_hull"] = (0, e_above_hull_max)
    if band_gap is not None:
        filters["band_gap"] = band_gap  # (min, max)

    chemsys = _chemsys_from_elements(include_elements)

    with MPRester(mp_key) as mpr:
        docs = mpr.materials.summary.search(
            chemsys=[chemsys],
            fields=fields,
            **filters,
        )
        print("len_doc", len(list(docs)))
        return list(docs)[: top_k]

def download_structures(material_ids: List[str], *, outdir: str, fmt: str = "poscar") -> List[str]:
    """
    Download POSCAR or CIF for material_ids.
    """
    if not mp_key:
        raise RuntimeError("Missing MP_API_KEY")

    out = Path(outdir)
    out.mkdir(parents=True, exist_ok=True)
    saved: List[str] = []

    with MPRester(mp_key) as mpr:
        docs = mpr.materials.summary.search(material_ids=material_ids, fields=["material_id", "structure"])
        for d in docs:
            ext = "POSCAR" if fmt.lower() == "poscar" else "cif"
            fpath = out / f"{d.material_id}.{ext}"
            d.structure.to(fmt="poscar" if fmt.lower()=="poscar" else "cif", filename=str(fpath))
            saved.append(str(fpath))
    return saved
