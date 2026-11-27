"""PolyKV paper Test 4: external harness around the unmodified official pool."""
import hashlib
import json
import math
import os
import platform
import time
from pathlib import Path

import torch
import transformers
from datasets import load_dataset
from polykv.pool import SharedKVPool
from transformers import AutoModelForCausalLM, AutoTokenizer
from transformers.cache_utils import DynamicCache

MODEL = "HuggingFaceTB/SmolLM2-1.7B-Instruct"
REV = "31b70e2e869a7173562077fd711b654946d38674"
OUT = Path(os.environ.get("POLYKV_OUTPUT", "."))
OUT.mkdir(parents=True, exist_ok=True)
torch.manual_seed(42)
torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "4")))
print("Loading WikiText-2 test split", flush=True)
dataset = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="test")
document = " ".join(dataset["text"])[:8000]
print("Loading tokenizer and original paper model", flush=True)
tokenizer = AutoTokenizer.from_pretrained(MODEL, revision=REV)
model = AutoModelForCausalLM.from_pretrained(MODEL, revision=REV, torch_dtype=torch.float32).to("cuda").eval()
tokens = tokenizer.encode(document, return_tensors="pt").to("cuda")
split = int(tokens.shape[1] * .7)
context, target = tokens[:, :split], tokens[:, split:]
print(f"Tokens={tokens.shape[1]}, prefill={split}, target={target.shape[1]}", flush=True)
torch.cuda.reset_peak_memory_stats()
with torch.no_grad():
    initial = model(context, use_cache=True).past_key_values
raw = [(k.detach().cpu().float(), v.detach().cpu().float()) for k, v in initial]
del initial
torch.cuda.synchronize()
prefill_peak = torch.cuda.max_memory_allocated()
print("Encoding official SharedKVPool", flush=True)
start = time.monotonic()
pool = SharedKVPool(head_dim=raw[0][0].shape[-1])
pool.encode(raw)
encode_seconds = time.monotonic() - start

def tb(t):
    return t.numel() * t.element_size()

actual = sum(tb(b.q_k) + tb(b.k_scale) + tb(b.v_indices) + tb(b.v_norms) for b in pool.blocks.values())
raw_fp32 = sum(tb(k) + tb(v) for k, v in raw)
raw_bf16 = raw_fp32 // 2
print("Running baseline and compressed PPL", flush=True)
mask = torch.ones((1, tokens.shape[1]), dtype=torch.long, device="cuda")
positions = torch.arange(split, tokens.shape[1], device="cuda")

def evaluate(compressed):
    cache = DynamicCache()
    for i, (k, v) in enumerate(raw):
        if compressed:
            k, v = pool.get_kv_for_layer(i)
        cache.update(k.to("cuda"), v.to("cuda"), i)
    torch.cuda.reset_peak_memory_stats()
    start = time.monotonic()
    with torch.no_grad():
        out = model(input_ids=target, labels=target, past_key_values=cache,
                    attention_mask=mask, cache_position=positions)
    torch.cuda.synchronize()
    return math.exp(out.loss.item()), time.monotonic() - start, torch.cuda.max_memory_allocated()

base, base_s, base_peak = evaluate(False)
comp, comp_s, comp_peak = evaluate(True)
report = {
    "status": "complete_ppl_and_pool_bytes", "model": MODEL, "model_revision": REV,
    "paper_test": "4 (SmolLM2, WikiText-2 test, first 8000 characters, 3 agents)",
    "method": "official SharedKVPool; external harness follows published 70/30 PPL split",
    "limitations": "GPU FP32 instead of CPU; only PPL and single-pool bytes tested; no agent generation/token overlap; model and dataset revisions not specified in paper",
    "torch": torch.__version__, "transformers": transformers.__version__,
    "host": platform.node(), "gpu": torch.cuda.get_device_name(), "dtype": "float32",
    "dataset": "Salesforce/wikitext wikitext-2-raw-v1 test", "document_chars": len(document),
    "document_sha256": hashlib.sha256(document.encode()).hexdigest(),
    "document_tokens": tokens.shape[1], "context_tokens": split, "target_tokens": target.shape[1],
    "layers": len(raw), "baseline_ppl": base, "compressed_ppl": comp,
    "delta_ppl_percent": 100*(comp/base-1), "paper_baseline_ppl": 8.592,
    "paper_compressed_ppl": 8.671, "paper_delta_percent": .92,
    "theoretical_ratio_official": pool.get_compression_ratio(),
    "actual_pool_tensor_bytes": actual, "uncompressed_fp32_bytes": raw_fp32,
    "uncompressed_bf16_bytes": raw_bf16, "actual_ratio_vs_bf16": raw_bf16/actual,
    "actual_ratio_vs_fp32": raw_fp32/actual, "includes": "q_k, k_scale, v_indices (int8, unpacked), v_norms; excludes python allocator/temporary tensors",
    "encode_seconds_cpu": encode_seconds, "ppl_seconds_baseline": base_s,
    "ppl_seconds_compressed": comp_s, "gpu_prefill_peak_allocated_bytes_includes_model": prefill_peak,
    "gpu_ppl_peak_allocated_bytes_includes_model_baseline": base_peak,
    "gpu_ppl_peak_allocated_bytes_includes_model_compressed": comp_peak,
}
(OUT / "result.json").write_text(json.dumps(report, indent=2) + "\n")
print(json.dumps(report, indent=2), flush=True)
