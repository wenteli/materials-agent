import os
import google.generativeai as genai

def get_model():
    """
    Returns a configured Gemini model. Model name can be overridden via MODEL_NAME env.
    """
    api_key = "AIzaSyDVDcRPEkYhevHl9zoIifbu7gV5YULiioA"
    if not api_key:
        raise RuntimeError("Missing GOOGLE_API_KEY")
    genai.configure(api_key=api_key)
    model_name = "gemini-2.5-flash"
    # You can optionally set system_instruction here; we’ll pass it per-call in graph.py
    return genai.GenerativeModel(model_name=model_name)
