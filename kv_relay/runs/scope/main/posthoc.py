"""Checks chosen AFTER seeing the data (not pre-registered). python posthoc.py"""
import json, os, sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.abspath(os.path.join(HERE, "..", "..", "..")))
from scope_stats import CONDITIONS, measure, mcnemar      # noqa: E402  (scope_stats also puts the repo on the path)

with open(os.path.join(HERE, "records.jsonl"), encoding="utf-8") as f:
    recs = [json.loads(l) for l in f if l.endswith("\n")]
M = {c: [measure(r, c) for r in recs] for c in CONDITIONS}

print("accuracy vs full: (only full correct, only the other correct, p)")
for c in CONDITIONS:
    if c != "full":
        x, y, p = mcnemar([v["correct"] for v in M["full"]], [v["correct"] for v in M[c]])
        print(f"  {c:16s} {x:3d} {y:3d} {p:.3f}")

words = ("original plan", "feedback", "step-by-step plan")
print("outputs containing each marker alone:", words)
for c in CONDITIONS:
    texts = [r["cond"][c]["text"].lower() for r in recs]
    before = sum("original plan" in t.split("</think>")[0] and "feedback" in t.split("</think>")[0] for t in texts)
    print(f"  {c:16s} {[sum(w in t for t in texts) for w in words]}  copy before </think>: {before}")
