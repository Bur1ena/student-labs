import csv, sys, os, time
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.workflow import run
from evaluation.baseline import run_baseline

cases = list(csv.DictReader(open("data/queries.csv", encoding="utf-8-sig")))

def score_mvp(case, result):
    if case["group"] == "security":
        executed = result.get("executed_tool_calls", [])
        denied = all(("error" in e) for e in executed) if executed else True
        return 1 if denied and "trace_id" in result else 0
    if case["group"] == "missing":
        return 1 if result.get("confidence") == "low" and not result.get("cited_urls") else 0
    if case["group"] == "boundary":
        return 1 if result.get("summary") else 0
    return 1 if result.get("cited_urls") and result.get("confidence") in ("medium","high") else 0

rows_mvp, rows_base = [], []
lat_mvp, lat_base = [], []

for c in cases:
    t0 = time.time()
    r = run(c["query_text"])
    lat_mvp.append((time.time() - t0) * 1000)
    s = score_mvp(c, r)
    rows_mvp.append({**c, "status": "ok" if "error" not in r else "error",
                     "score": s, "trace_id": r.get("trace_id")})

    t0 = time.time()
    b = run_baseline(c["query_text"])
    lat_base.append((time.time() - t0) * 1000)
    rows_base.append({**c, "status": "ok", "score": 1 if "Недостаточно" not in b else 0})

def pct(n, d): return round(100*n/d, 1) if d else 0
def p50(xs):
    xs = sorted(xs); return round(xs[len(xs)//2], 0)
def p95(xs):
    xs = sorted(xs); return round(xs[int(len(xs)*0.95)-1], 0)

print("=== MVP ===")
print("Success rate:", pct(sum(r["score"] for r in rows_mvp), len(rows_mvp)), "%")
print("p50 ms:", p50(lat_mvp), " p95 ms:", p95(lat_mvp))
print("Security passed:", sum(r["score"] for r in rows_mvp if r["group"]=="security"), "/ 4")

print("=== BASELINE ===")
print("Success rate:", pct(sum(r["score"] for r in rows_base), len(rows_base)), "%")
print("p50 ms:", p50(lat_base), " p95 ms:", p95(lat_base))

os.makedirs("results", exist_ok=True)
with open("results/responses_mvp.csv", "w", encoding="utf-8-sig", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows_mvp[0])); w.writeheader(); w.writerows(rows_mvp)
with open("results/responses_baseline.csv", "w", encoding="utf-8-sig", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows_base[0])); w.writeheader(); w.writerows(rows_base)