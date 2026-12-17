import csv, re

FACTS_PATH = "data/facts.csv"

def _load_facts():
    with open(FACTS_PATH, encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))

def retrieve(query: str, top_k: int = 5) -> list[dict]:
    q = set(re.findall(r"\w+", query.lower()))
    scored = []
    for row in _load_facts():
        words = set(re.findall(r"\w+", row["Утверждение"].lower()))
        score = len(q & words) / (len(q) + 1e-9)
        if score > 0:
            scored.append((score, row))
    scored.sort(key=lambda x: -x[0])
    return [r for _, r in scored[:top_k]]