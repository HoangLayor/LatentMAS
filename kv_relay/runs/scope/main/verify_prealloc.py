"""Re-run completed questions with the current harness and compare every condition's text with the stored record."""
import json, sys, time
sys.path.insert(0, "D:/Projects/a2i2/LatentMAS/kv_relay")
import torch
import scope_pilot as sp
from data import load_task

recs = {}
for line in open("D:/Projects/a2i2/LatentMAS/kv_relay/runs/scope/main/records.jsonl", encoding="utf-8"):
    r = json.loads(line)
    recs[r["idx"]] = r
items = list(load_task("gsm8k", split="test"))
P = sp.Pilot("Qwen/Qwen3-0.6B")
for idx in map(int, sys.argv[1:]):
    torch.cuda.reset_peak_memory_stats()
    t = time.time()
    res = P.run_question(idx, items[idx]["question"], 1)
    diff = []
    for c in sp.CONDITIONS:
        a, b = recs[idx]["cond"][c]["text"], res[c]["text"]
        if a != b:
            at = next((i for i, (x, y) in enumerate(zip(a, b)) if x != y), min(len(a), len(b)))
            diff.append(f"{c}@char{at}/{len(a)}")
    print(f"idx {idx}: identical {len(sp.CONDITIONS) - len(diff)}/{len(sp.CONDITIONS)} {diff} | old {recs[idx]['sec']}s new {time.time() - t:.0f}s"
          f" | peak reserved {torch.cuda.max_memory_reserved() / 2**30:.2f} GiB", flush=True)
    torch.cuda.empty_cache()
