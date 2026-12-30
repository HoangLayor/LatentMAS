"""Is the relayed KV at latent_steps=0 the same thing as one long prompt made of all previous prompts?"""
import sys
sys.path.insert(0, "D:/Projects/a2i2/LatentMAS/kv_relay")
import torch
import scope_pilot as sp
from data import load_task

items = list(load_task("gsm8k", split="test"))
P = sp.Pilot("Qwen/Qwen3-0.6B")
with torch.no_grad():
    for idx in (1000, 1001, 1002, 1003, 1004):
        q = items[idx]["question"]
        cache, vis, _ = P.build("full", idx, q)                    # chained sender passes (bit-equal to the repo pipeline)
        chained_kv = [(l.keys.clone(), l.values.clone()) for l in cache.layers]
        jids = P.judger_ids(q)
        x = torch.tensor([jids], device="cuda")
        pos = torch.arange(len(vis), len(vis) + len(jids), device="cuda")[None]
        a = P.model(input_ids=x, attention_mask=torch.ones((1, len(vis) + len(jids)), dtype=torch.long, device="cuda"),
                    position_ids=pos, past_key_values=cache, use_cache=True, logits_to_keep=1).logits[0, -1].float()
        ids = [t for role in sp.SENDERS for t in P.sender(role, q)[0]]
        one = P.model(input_ids=torch.tensor([ids + jids], device="cuda"), use_cache=True, logits_to_keep=1)   # a single long prompt
        b = one.logits[0, -1].float()
        kv = max((k - l.keys[:, :, :k.shape[2]]).abs().max().item() for (k, _), l in zip(chained_kv, one.past_key_values.layers))
        pa, pb = a.log_softmax(-1), b.log_softmax(-1)
        print(f"idx {idx}: slots {len(vis)} == tokens {len(ids)} | KL(relay || one prompt) {(pa.exp() * (pa - pb)).sum().item():.1e} "
              f"| same argmax {bool(pa.argmax() == pb.argmax())} | max |dK| {kv:.3f} | max |K| {max(k.abs().max().item() for k, _ in chained_kv):.1f}", flush=True)
