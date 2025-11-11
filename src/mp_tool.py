from __future__ import annotations
import os
from typing import Dict, Any, List, Tuple
from pathlib import Path
from pymatgen.io.vasp.sets import MPRelaxSet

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

def preview_vasp_inputs_for_ids(material_ids: List[str]) -> Dict[str, Tuple[str, str]]:
    """
    Returns {material_id: (INCAR_text, KPOINTS_text)} without writing files.
    Uses MPRelaxSet defaults for a quick, reasonable starting point.
    """
    if not mp_key:
        raise RuntimeError("Missing MP_API_KEY")

    previews: Dict[str, Tuple[str, str]] = {}
    with MPRester(mp_key) as mpr:
        docs = mpr.materials.summary.search(material_ids=material_ids, fields=["material_id", "structure"])
        for d in docs:
            vis = MPRelaxSet(d.structure)
            incar_text = str(vis.incar)        # pretty string
            kpoints_text = str(vis.kpoints)    # pretty string
            previews[str(d.material_id)] = (incar_text, kpoints_text)
    return previews

def write_vasp_inputs_for_ids(material_ids: List[str], *, outdir: str) -> Dict[str, Dict[str, str]]:
    """
    Writes INCAR and KPOINTS (only) for each material into <outdir>/<material_id>/.
    Returns {material_id: {"INCAR": path, "KPOINTS": path}}
    """
    if not mp_key:
        raise RuntimeError("Missing MP_API_KEY")

    written: Dict[str, Dict[str, str]] = {}
    base = Path(outdir); base.mkdir(parents=True, exist_ok=True)

    with MPRester(mp_key) as mpr:
        docs = mpr.materials.summary.search(material_ids=material_ids, fields=["material_id", "structure"])
        for d in docs:
            mid = str(d.material_id)
            vis = MPRelaxSet(d.structure)
            mdir = base / mid
            mdir.mkdir(parents=True, exist_ok=True)

            incar_fp = mdir / "INCAR"
            kpoints_fp = mdir / "KPOINTS"

            vis.incar.write_file(str(incar_fp))
            vis.kpoints.write_file(str(kpoints_fp))

            written[mid] = {"INCAR": str(incar_fp), "KPOINTS": str(kpoints_fp)}
    return written
