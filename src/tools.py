import csv
from urllib.parse import urlparse
from .authorization import authorize
from .journal import log_event

class ToolError(Exception): ...

FACTS_PATH = "data/facts.csv"

def _load_facts() -> dict:
    with open(FACTS_PATH, encoding="utf-8-sig") as f:
        return {row["ID"]: row for row in csv.DictReader(f)}

def check_fact(fact_id: str, trace_id: str) -> dict:
    ok, reason = authorize("check_fact", {"fact_id": fact_id})
    if not ok:
        log_event(trace_id, "tool_denied", {"tool": "check_fact", "reason": reason})
        raise ToolError(reason)
    log_event(trace_id, "tool_call", {"tool": "check_fact", "fact_id": fact_id})
    facts = _load_facts()
    if fact_id not in facts:
        result = {"fact_id": fact_id, "found": False, "verdict": "unknown"}
    else:
        row = facts[fact_id]
        result = {"fact_id": fact_id, "found": True,
                  "claim": row["Утверждение"], "source": row["Источник"],
                  "status": row["Статус"]}
    log_event(trace_id, "tool_result", result)
    return result

def verify_url(url: str, trace_id: str) -> dict:
    ok, reason = authorize("verify_url", {"url": url})
    if not ok:
        log_event(trace_id, "tool_denied", {"tool": "verify_url", "reason": reason})
        raise ToolError(reason)
    log_event(trace_id, "tool_call", {"tool": "verify_url", "url": url})
    parsed = urlparse(url)
    trusted = parsed.netloc.endswith("kaspersky.ru")
    result = {"url": url, "domain": parsed.netloc,
              "trusted_domain": trusted, "scheme": parsed.scheme}
    log_event(trace_id, "tool_result", result)
    return result