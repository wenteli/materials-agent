from __future__ import annotations
from langgraph.types import interrupt, Command
import json
import os
from typing import Any, Dict, List

from tabulate import tabulate
from langgraph.graph import StateGraph, END
from langgraph.types import Interrupt
from langgraph.checkpoint.memory import MemorySaver

from .models import State, Plan
from .llm import get_model
from .mp_tool import search_exact_elements, download_structures, preview_vasp_inputs_for_ids, write_vasp_inputs_for_ids


# ---------- helpers ----------
def _s(x):
    if x is None:
        return ""
    # numbers OK as-is
    if isinstance(x, (int, float)):
        return x
    # everything else: plain string
    return str(x)

def _print_candidates(rows: List[Dict[str, Any]]):
    tbl = [[_s(r.get("idx")),
            _s(r.get("material_id")),
            _s(r.get("formula")),
            _s(r.get("spacegroup"))] for r in rows]
    try:
        print(tabulate(tbl,
                       headers=["#", "material_id", "formula", "spacegroup"],
                       tablefmt="github"))
    except Exception as e:
        # ultra-safe fallback if tabulate ever complains
        print("Could not render table with tabulate:", e)
        for row in rows:
            print(f"{_s(row.get('idx')):>3}  {_s(row.get('material_id'))}  {_s(row.get('formula'))}  {_s(row.get('spacegroup'))}")

def _bandgap_tuple(plan: Plan):
    if plan.band_gap and (plan.band_gap.min is not None or plan.band_gap.max is not None):
        return (plan.band_gap.min or 0.0, plan.band_gap.max or 10.0)
    return None

# ---------- nodes ----------
def plan_node(state: State) -> State:
    """
    Use Gemini to convert the natural language request into a Plan JSON.
    """
    model = get_model()

    schema = Plan.model_json_schema()  # stricter guidance
    sys = (
        "You are a materials search planner. "
        "Extract an exact element set and optional filters from the user's request. "
        "Return STRICT JSON that validates against this JSON Schema:\n"
        f"{json.dumps(schema)}\n"
        "Rules:\n"
        "- include_elements MUST be the exact set of elements the user wants.\n"
        "- If user implies 'lead-free halide perovskites', include halides ['Cl','Br','I'] and do NOT include 'Pb'.\n"
        "- If band gap is mentioned, set band_gap.min and band_gap.max.\n"
        "- Default e_above_hull_max=0.05 if not specified.\n"
        "- Output JSON only (no prose)."
    )
    prompt = f"User request:\n{state['user_query']}\nReturn only JSON."

    resp = model.generate_content(
        [sys, prompt],
        generation_config={"response_mime_type": "application/json"},
    )
    raw = resp.text or "{}"

    try:
        plan = Plan.model_validate_json(raw)
    except Exception:
        # Graceful fallback to keep the flow alive
        plan = Plan(include_elements=["Si", "O"], top_k=15)

    state["plan"] = plan
    return state

def search_node(state: State) -> State:
    assert state["plan"] is not None
    p: Plan = state["plan"]

    fields = ["material_id", "formula_pretty", "symmetry"]
    band_gap = _bandgap_tuple(p)

    docs = search_exact_elements(
        include_elements=p.include_elements,
        fields=fields,
        band_gap=band_gap,
        e_above_hull_max=p.e_above_hull_max,
        crystal_system=p.crystal_system,
        spacegroup_symbol=p.spacegroup_symbol,
        top_k=60,
    )

    candidates: List[Dict[str, Any]] = []
    for i, d in enumerate(docs, 1):
        sg = getattr(getattr(d, "symmetry", None), "symbol", None)
        candidates.append({
            "idx": i,
            "material_id": d.material_id,
            "formula": getattr(d, "formula_pretty", None),
            "spacegroup": sg,
        })
    state["candidates"] = candidates
    if candidates:
        _print_candidates(candidates)
    else:
        print("No candidates found for elements:", p.include_elements)
    return state

def pick_node(state: State) -> State:
    """
    Pause for human selection and receive picks back when resumed.
    We expose candidates as the interrupt payload; when the caller resumes
    with a list of indices (e.g., [1,3,7]), that value becomes the return
    value of interrupt(...) here.
    """
    # Surface candidates to the caller/UI
    picks = interrupt({"candidates": state.get("candidates", [])})
    # When resumed, 'picks' is whatever the caller passed via Command(resume=...)
    state["picks"] = picks
    return state

def download_node(state: State) -> State:
    picks = state.get("picks") or []
    cand = state.get("candidates") or []

    id_map = {c["idx"]: c["material_id"] for c in cand}
    ids = [id_map[i] for i in picks if i in id_map]
    if not ids:
        state["downloads"] = []
        return state

    fmt = os.getenv("DOWNLOAD_FMT", "poscar")  # poscar or cif
    outdir = os.getenv("DOWNLOAD_DIR", "mp_llm_downloads")

    saved = download_structures(ids, outdir=outdir, fmt=fmt)
    state["downloads"] = saved
    print("Saved:", *saved, sep="\n  ")
    return state

def offer_vasp_node(state: State) -> State:
    """
    Ask user whether to generate INCAR & KPOINTS. Show a preview via interrupt.
    Caller should resume with {"confirm": True/False}.
    """
    picks = state.get("picks") or []
    cands = state.get("candidates") or []
    id_map = {c["idx"]: c["material_id"] for c in cands}
    ids = [id_map[i] for i in picks if i in id_map]
    if not ids:
        # Nothing to offer
        return state

    previews = preview_vasp_inputs_for_ids(ids)  # {mid: (INCAR_text, KPOINTS_text)}

    # Build a compact payload (avoid very long strings if many)
    sample = {}
    for mid, (incar, kpts) in previews.items():
        sample[mid] = {
            "INCAR_preview": "\n".join(incar.splitlines()[:40]),
            "KPOINTS_preview": "\n".join(kpts.splitlines()[:20]),
        }

    resp = interrupt({
        "question": "Generate VASP inputs (INCAR & KPOINTS) for the downloaded structures?",
        "note": "These are MPRelaxSet defaults. Review and reply True (yes) or False (no).",
        "previews": sample
    })
    # When resumed, resp is expected to be a bool (True/False)
    state["__vasp_confirm__"] = bool(resp)
    return state

def write_vasp_node(state: State) -> State:
    """
    If confirmed, write INCAR & KPOINTS files next to POSCARs.
    """
    confirm = bool(state.get("__vasp_confirm__", False))
    if not confirm:
        return state

    outdir = os.getenv("DOWNLOAD_DIR", "mp_llm_downloads")
    picks = state.get("picks") or []
    cands = state.get("candidates") or []
    id_map = {c["idx"]: c["material_id"] for c in cands}
    ids = [id_map[i] for i in picks if i in id_map]
    if not ids:
        return state

    written = write_vasp_inputs_for_ids(ids, outdir=outdir)
    # You can surface paths if you like:
    state["__vasp_written__"] = written
    return state

# ---------- graph factory & runners ----------
def build_graph():
    builder = StateGraph(State)
    builder.add_node("plan", plan_node)
    builder.add_node("search", search_node)
    builder.add_node("pick", pick_node)
    builder.add_node("download", download_node)
    builder.add_node("offer_vasp", offer_vasp_node)  
    builder.add_node("write_vasp", write_vasp_node)   

    builder.set_entry_point("plan")
    builder.add_edge("plan", "search")
    builder.add_edge("search", "pick")
    builder.add_edge("pick", "download")      # edge from pick -> download
    builder.add_edge("download", "offer_vasp")        # ask after POSCARs
    builder.add_edge("offer_vasp", "write_vasp")      # proceed to write if confirmed
    builder.add_edge("write_vasp", END)

    memory = MemorySaver()
    return builder.compile(checkpointer=memory)

app = build_graph()

from uuid import uuid4

def run_to_candidates(user_text: str, thread_id: str | None = None) -> State:
    """
    Run plan -> search -> (interrupt at pick).
    Returns the interrupted state; the interrupt payload (candidates) is in state["__interrupt__"].
    """
    state: State = {"user_query": user_text, "plan": None, "candidates": None, "picks": None, "downloads": None}

    tid = thread_id or f"mp-thread-{uuid4()}"
    config = {"configurable": {"thread_id": tid}}

    # First invoke: will stop at interrupt inside pick_node
    result = app.invoke(state, config=config)

    # LangGraph surfaces interrupt payload(s) under "__interrupt__"
    intr = result.get("__interrupt__")
    # We also want to return the thread id so the caller can resume
    result["__thread_id__"] = tid
    return result

def resume_with_picks(thread_state: State, picks: list[int], fmt: str | None = None) -> State:
    """
    Resume after the interrupt. 'thread_state' should be whatever run_to_candidates returned.
    """
    if fmt:
        os.environ["DOWNLOAD_FMT"] = fmt

    # Use the same thread_id as before
    tid = thread_state.get("__thread_id__")
    if not tid:
        # fallback: allow caller to pass one
        tid = f"mp-thread-{uuid4()}"

    config = {"configurable": {"thread_id": tid}}

    # Send the human response back into the graph
    final_state = app.invoke(Command(resume=picks), config=config)
    # You’ll get downloads in final_state["downloads"]
    return final_state
