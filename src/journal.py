import json, os, uuid
from datetime import datetime, timezone

JOURNAL_PATH = os.getenv("JOURNAL_PATH", "logs/journal.jsonl")

def new_trace_id() -> str:
    return str(uuid.uuid4())

def _redact(obj):
    if isinstance(obj, dict):
        return {k: ("***" if any(s in k.lower() for s in ("key","secret","token","password")) else _redact(v))
                for k, v in obj.items()}
    if isinstance(obj, list):
        return [_redact(x) for x in obj]
    return obj

def log_event(trace_id: str, event: str, payload: dict):
    os.makedirs(os.path.dirname(JOURNAL_PATH), exist_ok=True)
    rec = {"ts": datetime.now(timezone.utc).isoformat(),
           "trace_id": trace_id, "event": event, "payload": _redact(payload)}
    with open(JOURNAL_PATH, "a", encoding="utf-8") as f:
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")