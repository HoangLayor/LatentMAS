"""Teacher-forced comparison of two decoding implementations: same tokens fed to both, logits compared at every step.
  A = 'dyn4'  : DynamicCache, groups of 4   |  'old8' : the frozen script's batch_caches, all 8 rows
  B = 'pre4'  : the new PreallocLayer, groups of 4
"""
import importlib.util, sys
sys.path.insert(0, "D:/Projects/a2i2/LatentMAS/kv_relay")
import torch
import scope_pilot as sp
from data import load_task

spec = importlib.util.spec_from_file_location("frozen", "D:/Projects/a2i2/LatentMAS/kv_relay/runs/scope/main/scope_pilot_frozen.py")
frozen = importlib.util.module_from_spec(spec)
spec.loader.exec_module(frozen)
STEPS = 380

class State:
    def __init__(self, P, built, kind, jids, first_row):
        if kind == "pre":
            cache, mask, real = P.batch_caches(built, len(jids) + STEPS)
        else:
            cache, mask, real = frozen.Pilot.batch_caches(P, built)       # DynamicCache + torch.cat, as before the fix
        self.logits, att, self.last_pos = P.first_step(cache, mask, real, jids)
        self.cache, self.cur = cache, att.shape[1]
        self.full = torch.zeros((att.shape[0], att.shape[1] + STEPS), dtype=torch.long, device="cuda")
        self.full[:, :att.shape[1]] = att
        self.rows = [first_row + i for i in range(att.shape[0])]

    def step(self, P, forced):
        keep = [i for i, r in enumerate(self.rows) if forced.get(r) is not None]
        if not keep:
            self.rows = []
            return
        if len(keep) < len(self.rows):
            k = torch.tensor(keep, device="cuda")
            self.cache.batch_select_indices(k)
            self.full, self.last_pos = self.full[k], self.last_pos[k]
            self.rows = [self.rows[i] for i in keep]
        tok = torch.tensor([forced[r] for r in self.rows], device="cuda")
        self.full[:, self.cur] = 1
        self.cur += 1
        self.last_pos = self.last_pos + 1
        out = P.model(input_ids=tok[:, None], attention_mask=self.full[:, :self.cur], position_ids=self.last_pos[:, None],
                      past_key_values=self.cache, use_cache=True, logits_to_keep=1)
        self.logits = out.logits[:, -1].float()

@torch.no_grad()
def compare(P, idx, q, a_kind):
    jids = P.judger_ids(q)
    built = [P.build(c, idx, q) for c in sp.CONDITIONS]
    if a_kind == "old8":
        A = [State(P, built, "dyn", jids, 0)]
    else:
        A = [State(P, built[s:s + 4], "dyn", jids, s) for s in (0, 4)]
    B = [State(P, built[s:s + 4], "pre", jids, s) for s in (0, 4)]
    u = torch.rand(STEPS, generator=torch.Generator().manual_seed(100003 + idx)).tolist()
    stat = {r: {"kl_max": 0.0, "dlogit_max": 0.0, "flips": 0, "steps": 0} for r in range(8)}
    for step in range(STEPS):
        la = {r: s.logits[i] for s in A for i, r in enumerate(s.rows)}
        lb = {r: s.logits[i] for s in B for i, r in enumerate(s.rows)}
        if not la:
            break
        forced = {}
        for r in la:
            pa, pb = la[r].log_softmax(-1), lb[r].log_softmax(-1)
            stat[r]["kl_max"] = max(stat[r]["kl_max"], (pa.exp() * (pa - pb)).sum().item())
            top = torch.topk(la[r], 20).indices
            stat[r]["dlogit_max"] = max(stat[r]["dlogit_max"], (la[r][top] - lb[r][top]).abs().max().item())
            ta = P.sample(la[r][None], u[step]).item()
            stat[r]["flips"] += int(P.sample(lb[r][None], u[step]).item() != ta)
            stat[r]["steps"] += 1
            forced[r] = None if ta in P.eos else ta
        for s in A + B:
            if s.rows:
                s.step(P, forced)
    tot = sum(v["steps"] for v in stat.values())
    print(f"idx {idx} {a_kind} vs pre4: steps {tot} | max KL {max(v['kl_max'] for v in stat.values()):.2e} | "
          f"max |dlogit| top20 {max(v['dlogit_max'] for v in stat.values()):.4f} | "
          f"steps where sampling would differ {sum(v['flips'] for v in stat.values())}/{tot}", flush=True)

items = list(load_task("gsm8k", split="test"))
P = sp.Pilot("Qwen/Qwen3-0.6B")
for kind in ("dyn4", "old8"):
    compare(P, 23, items[23]["question"], kind)
    torch.cuda.empty_cache()
