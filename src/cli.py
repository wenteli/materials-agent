import os
from dotenv import load_dotenv
from .graph import run_to_candidates, resume_with_picks
from langgraph.types import Command


def _extract_interrupt_payload(intr):
    """Return the payload dict regardless of Intr type/shape."""
    if intr is None:
        return None
    # Newer LangGraph often returns a single Interrupt object
    if hasattr(intr, "value"):
        return intr.value
    # Sometimes a list (take first)
    if isinstance(intr, list) and intr:
        first = intr[0]
        if hasattr(first, "value"):
            return first.value
        if isinstance(first, dict):
            return first.get("value")
    # Some builds return a plain dict
    if isinstance(intr, dict):
        return intr.get("value")
    return None


def main():
    load_dotenv()
    print("== MP LLM Agent (Gemini + LangGraph) ==")
    query = input("Your request: ").strip()
    if not query:
        print("No query given. Exiting.")
        return

    # First hop until interrupt
    s = run_to_candidates(query)
    intr = s.get("__interrupt__")
    payload = _extract_interrupt_payload(intr)
    cands = (payload or {}).get("candidates", [])

    if not cands:
        print("No candidates found. Try broadening your request.")
        return

    # Pretty print (optional—already printed from search node; but helpful in CLI)
    for r in cands:
        print(f"{r['idx']:>3}  {r['material_id']}  {r['formula']}  {r['spacegroup']}")

    picks_text = input("Pick indices (comma-separated, e.g., 1,3,7): ").strip()
    picks = [int(tok) for tok in picks_text.split(",") if tok.strip().isdigit()]
    if not picks:
        print("No valid picks entered. Exiting.")
        return

    fmt_in = input("Download format [poscar|cif] (default poscar): ").strip().lower()
    fmt = fmt_in if fmt_in in ("poscar", "cif") else "poscar"

    # Step 2: resume with picks (this runs download -> offer_vasp and likely interrupts again)
    final_or_intr = resume_with_picks(s, picks, fmt=fmt)

    # If there's a second interrupt (offer_vasp)
    intr2 = final_or_intr.get("__interrupt__")
    if intr2:
        payload2 = _extract_interrupt_payload(intr2)
        previews = (payload2 or {}).get("previews", {})
        print("\nAgent can generate VASP inputs (INCAR & KPOINTS). Previews:")
        for mid, texts in previews.items():
            print(f"\n[{mid}] INCAR (first lines):\n{texts.get('INCAR_preview')}")
            print(f"\n[{mid}] KPOINTS (first lines):\n{texts.get('KPOINTS_preview')}")

        ans = input("\nGenerate and write INCAR & KPOINTS for these? [y/N]: ").strip().lower()
        confirm = ans in ("y", "yes")

        # Resume this same thread with your boolean answer
        from .graph import app  # or keep a resume helper similar to before
        tid = final_or_intr.get("__thread_id__") or s.get("__thread_id__")
        config = {"configurable": {"thread_id": tid}}
        final_state = app.invoke(Command(resume=confirm), config=config)
    else:
        final_state = final_or_intr

    saved = final_state.get("downloads") or []
    vasp_written = final_state.get("__vasp_written__") or {}

    if saved:
        print("\nDownloaded POSCAR/CIF files:")
        for p in saved:
            print(" -", p)

    if vasp_written:
        print("\nWrote VASP inputs:")
        for mid, paths in vasp_written.items():
            print(f" {mid}:")
            for k, v in paths.items():
                print(f"   {k}: {v}")

if __name__ == "__main__":
    main()