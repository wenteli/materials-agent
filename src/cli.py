import os
from dotenv import load_dotenv
from .graph import run_to_candidates, resume_with_picks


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
    print("debug_intr", intr)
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

    final_state = resume_with_picks(s, picks, fmt=fmt)
    saved = final_state.get("downloads") or []
    if saved:
        print("\nDownloaded files:")
        for p in saved:
            print(" -", p)
    else:
        print("Nothing downloaded.")

if __name__ == "__main__":
    main()