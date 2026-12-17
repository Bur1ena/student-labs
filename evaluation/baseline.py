import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.model_client import call_llm

SYSTEM = """Ты — ИИ-поисковая система. Отвечай на вопрос кратко.
Если не знаешь — скажи «Недостаточно информации»."""

def run_baseline(query_text: str) -> str:
    return call_llm(SYSTEM, query_text)