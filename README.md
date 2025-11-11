# MP LLM Agent (Gemini + LangGraph)

Natural-language → **exact-element-set** search on Materials Project, with a **human pick & download** loop.

## Features
- Uses **Google Gemini** to parse your free-form request into a structured Plan (elements, band gap, stability, etc.)
- Searches **Materials Project** for **exactly** those elements (uses `chemsys` + `nelements`)
- Shows **formula** and **space group** for top candidates
- You pick indices → downloads **POSCAR** or **CIF**

## Setup
```bash
git clone <this-repo>
cd mp-llm-agent
python -m venv .venv && source .venv/bin/activate  # or conda create -n mp-llm-agent python=3.11
pip install -r requirements.txt
cp .env.example .env
# edit .env to add GOOGLE_API_KEY and MP_API_KEY

