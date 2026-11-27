"""Three greedy agents using the released experiment.py prompts (proxy for Test 4)."""
import json
import os
import runpy
from collections import Counter
from pathlib import Path

import torch
from polykv.agents import PooledAgent
from transformers.cache_utils import DynamicCache

g = runpy.run_path("/home/hoangu/paper-reproduction/polykv/run/reproduce_test4.py")
model, tokenizer, pool, raw = (g[x] for x in ("model", "tokenizer", "pool", "raw"))
queries = [
    "Agent A: What specific names, places, or dates are mentioned in this text?",
    "Agent B: What is the main subject described in the opening of this passage?",
    "Agent C: Describe any events or processes explained in this text.",
]

def baseline(query):
    input_ids = tokenizer.encode(query, return_tensors="pt").to("cuda")
    cache = DynamicCache()
    for i, (k, v) in enumerate(raw):
        cache.update(k.to("cuda"), v.to("cuda"), i)
    length = cache.get_seq_length()
    mask = torch.ones((1, length + input_ids.shape[1]), dtype=torch.long, device="cuda")
    positions = torch.arange(length, length + input_ids.shape[1], device="cuda")
    with torch.no_grad():
        out = model.generate(input_ids, attention_mask=mask, cache_position=positions,
                             past_key_values=cache, max_new_tokens=200, do_sample=False)
    return tokenizer.decode(out[0][input_ids.shape[1]:], skip_special_tokens=True)

rows = []
for i, query in enumerate(queries):
    print(f"Running agent {i+1}/3", flush=True)
    a = baseline(query)
    b = PooledAgent(f"agent_{i}", pool, model, tokenizer).generate(query, max_tokens=200)
    a_ids = tokenizer.encode(a, add_special_tokens=False)
    b_ids = tokenizer.encode(b, add_special_tokens=False)
    common = sum((Counter(a_ids) & Counter(b_ids)).values())
    f1 = 2 * common / (len(a_ids) + len(b_ids)) if a_ids or b_ids else 1.0
    rows.append({"query": query, "baseline": a, "compressed": b,
                 "exact_text_match": a == b, "baseline_tokens": len(a_ids),
                 "compressed_tokens": len(b_ids), "unigram_multiset_f1": f1})
    print(json.dumps(rows[-1], ensure_ascii=False), flush=True)
report = {"agents": rows, "prompt_source": "official released experiment.py, Llama configuration; Test 4 SmolLM2 prompts not specified",
          "limitation": "proxy comparison, sequential agent generation; paper overlap implementation unavailable",
          "overlap_definition": "multiset tokenizer-unigram F1; text exact match also reported"}
(Path(os.environ["POLYKV_OUTPUT"]) / "agent_results.json").write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")
