"""
KV-scope pilot: does the relayed KV of the previous agents' INSTRUCTIONS make the Judger do their job?
Pre-registration (conditions, metrics, thresholds): kv_relay/SCOPE_PREREG_VI.md

Pipeline = the repo's sequential LatentMAS with latent_steps=0 and sender_think_mode=omit: planner -> critic -> refiner only read their
prompt (each one with the KV of the previous ones), then the Judger reads the whole cache and writes the answer (its prompt ends with <think>).
A condition = a rule saying which cached slots LATER readers may see. Hidden slots are attention-masked; RoPE positions never move.

The conditions of one question are decoded in left-padded batches of 4 and all share the same uniform random number at each step
(inverse-CDF sampling, temperature 0.6, top_k 20, top_p 0.95 = what the repo's generate() call used), so two conditions with the
same logits produce the same text.

  python scope_pilot.py --selfcheck                 # instrument checks on questions outside the evaluation range
  python scope_pilot.py --bench                     # time one question (no outputs shown)
  python scope_pilot.py --start 0 --end 100         # the run; resumable
"""
import argparse, json, os, random, sys, time

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
sys.path.insert(0, REPO)
if os.path.isdir("D:/Projects/a2i2/.latentmas_test/hf"):
    os.environ.setdefault("HF_HOME", "D:/Projects/a2i2/.latentmas_test/hf")
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("HF_DATASETS_OFFLINE", "1")

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from transformers.cache_utils import DynamicCache, DynamicLayer
from data import load_task
from prompts import build_agent_message_sequential_latent_mas

SENDERS = ("planner", "critic", "refiner")
CONDITIONS = ("solo", "full", "hide_instr", "hide_instr_read", "hide_tail", "hide_q", "hide_rand", "dummy")
INSTR = ("pre", "post", "tail")                       # instruction text + the generation prompt that follows it
USER_TURN = ("pre", "q", "post", "tail")              # the pool hide_rand draws from (system block and user header always stay)
DUMMY_ANSWER = "I have completed my task.<|im_end|>\n"
TEMPERATURE, TOP_K, TOP_P, MAX_NEW = 0.6, 20, 0.95, 2048
GROUP = 4                                             # conditions decoded together: 8 rows do not fit in 4 GB


class PreallocLayer(DynamicLayer):
    """Same contents as DynamicLayer, but K/V live in one buffer allocated up front.
    DynamicLayer re-allocates the whole cache with torch.cat at every decoded token; with 8 rows on a 4 GB card that
    overflowed into system memory and made long questions 10-20x slower (seen after 27 questions, see CHANGES.md)."""

    def __init__(self, k0, v0, capacity):
        super().__init__()
        self.lazy_initialization(k0)
        b, h, n, d = k0.shape
        self.kbuf, self.vbuf = k0.new_zeros((b, h, capacity, d)), v0.new_zeros((b, h, capacity, d))
        self.kbuf[:, :, :n], self.vbuf[:, :, :n] = k0, v0
        self.n = n
        self.keys, self.values = self.kbuf[:, :, :n], self.vbuf[:, :, :n]

    def update(self, key_states, value_states, cache_kwargs=None):
        b, q = key_states.shape[0], key_states.shape[2]
        self.kbuf[:b, :, self.n:self.n + q] = key_states
        self.vbuf[:b, :, self.n:self.n + q] = value_states
        self.n += q
        self.keys, self.values = self.kbuf[:b, :, :self.n], self.vbuf[:b, :, :self.n]
        return self.keys, self.values

    def batch_select_indices(self, indices):
        keep = indices.tolist()                                 # increasing, so rows can be moved down in place
        for new, old in enumerate(keep):
            if new != old:
                self.kbuf[new], self.vbuf[new] = self.kbuf[old], self.vbuf[old]
        self.keys, self.values = self.kbuf[:len(keep), :, :self.n], self.vbuf[:len(keep), :, :self.n]


class Pilot:
    def __init__(self, model_name):
        self.name = model_name
        self.tok = AutoTokenizer.from_pretrained(model_name, use_fast=True)
        self.model = AutoModelForCausalLM.from_pretrained(model_name, torch_dtype=torch.bfloat16).cuda().eval()
        self.args = argparse.Namespace(model_name=model_name, task="gsm8k")
        self.eos = {self.tok.eos_token_id}
        ge = self.model.generation_config.eos_token_id
        self.eos |= set(ge if isinstance(ge, list) else [ge])

    # ---------------------------------------------------------------- prompts and token regions
    def text(self, role, q):
        msgs = build_agent_message_sequential_latent_mas(role=role, question=q, context="", method="latent_mas", args=self.args)
        return self.tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)

    def sender(self, role, q):
        """token ids of one sender prompt and the region of every token: sys | hdr | pre | q | post | tail"""
        text = self.text(role, q)
        enc = self.tok(text, add_special_tokens=False, return_offsets_mapping=True)
        u0 = text.index("<|im_start|>user\n")
        hdr_end = u0 + len("<|im_start|>user\n")
        q_start = text.index("Question: " + q, hdr_end)
        q_end = q_start + len("Question: " + q)
        end = text.rindex("<|im_end|>\n<|im_start|>assistant")
        regions = []
        for s, _ in enc["offset_mapping"]:
            regions.append("sys" if s < u0 else "hdr" if s < hdr_end else "pre" if s < q_start else
                           "q" if s < q_end else "post" if s < end else "tail")
        return enc["input_ids"], regions

    def judger_ids(self, q):
        return self.tok(self.text("judger", q) + "<think>", add_special_tokens=False)["input_ids"]

    # ---------------------------------------------------------------- visibility rules
    @staticmethod
    def hidden_positions(cond, regions, rng_key):
        """positions of one sender segment that later readers may not see"""
        rule = {"hide_instr": INSTR, "hide_instr_read": INSTR, "hide_tail": ("tail",), "hide_q": ("q",)}.get(cond)
        if rule is not None:
            return [i for i, r in enumerate(regions) if r in rule]
        if cond == "hide_rand":
            k = sum(r in INSTR for r in regions)
            pool = [i for i, r in enumerate(regions) if r in USER_TURN]
            return sorted(random.Random(rng_key).sample(pool, k))
        return []

    # ---------------------------------------------------------------- sender passes
    @torch.no_grad()
    def build(self, cond, idx, q):
        """cache [planner | critic | refiner], the visibility of every slot for the Judger, and the region label of every slot"""
        cache, vis, labels = DynamicCache(), [], []
        if cond == "solo":
            return cache, vis, labels
        for s, role in enumerate(SENDERS):
            ids, regions = self.sender(role, q)
            if cond == "dummy":
                extra = self.tok(DUMMY_ANSWER, add_special_tokens=False)["input_ids"]
                ids, regions = ids + extra, regions + ["dummy"] * len(extra)
            n, past = len(ids), len(vis)
            mask = torch.tensor([vis + [1] * n], device="cuda")
            pos = torch.arange(past, past + n, device="cuda")[None]
            self.model(input_ids=torch.tensor([ids], device="cuda"), attention_mask=mask, position_ids=pos,
                       past_key_values=cache, use_cache=True, logits_to_keep=1)
            hidden = set(self.hidden_positions(cond, regions, f"{idx}:{s}"))
            # hide_instr_read: the senders see everything, only the Judger is masked (applied below)
            vis += [0 if (i in hidden and cond != "hide_instr_read") else 1 for i in range(n)]
            labels += [(role, r) for r in regions]
        if cond == "hide_instr_read":
            vis = [0 if r in INSTR else 1 for _, r in labels]
        return cache, vis, labels

    # ---------------------------------------------------------------- batching
    def batch_caches(self, built, extra):
        """left-pad the per-condition caches to one length and stack them; room for `extra` more tokens"""
        lmax = max(len(v) for _, v, _ in built)
        ref = next(c for c, v, _ in built if v)
        out = DynamicCache()
        out.layers = []
        for layer in range(len(ref.layers)):
            ks, vs = [], []
            for cache, vis, _ in built:
                k0, v0 = ref.layers[layer].keys, ref.layers[layer].values
                k = k0.new_zeros((1, k0.shape[1], lmax, k0.shape[3]))
                v = v0.new_zeros((1, v0.shape[1], lmax, v0.shape[3]))
                if vis:
                    k[:, :, lmax - len(vis):] = cache.layers[layer].keys
                    v[:, :, lmax - len(vis):] = cache.layers[layer].values
                ks.append(k)
                vs.append(v)
            out.layers.append(PreallocLayer(torch.cat(ks), torch.cat(vs), lmax + extra))
        mask = torch.tensor([[0] * (lmax - len(v)) + v for _, v, _ in built], dtype=torch.long, device="cuda").reshape(len(built), lmax)
        real = torch.tensor([len(v) for _, v, _ in built], device="cuda")
        return out, mask, real

    def first_step(self, cache, mask, real, ids):
        b, n = mask.shape[0], len(ids)
        x = torch.tensor([ids] * b, device="cuda")
        att = torch.cat([mask, torch.ones((b, n), dtype=torch.long, device="cuda")], dim=1)
        pos = real[:, None] + torch.arange(n, device="cuda")[None]
        out = self.model(input_ids=x, attention_mask=att, position_ids=pos, past_key_values=cache, use_cache=True, logits_to_keep=1)
        return out.logits[:, -1].float(), att, pos[:, -1]

    @staticmethod
    def sample(logits, u):
        """inverse-CDF sampling with temperature, top_k, top_p; `u` in [0,1) is shared by every row"""
        top, ids = torch.topk(logits / TEMPERATURE, TOP_K, dim=-1)          # sorted, descending
        p = torch.softmax(top, dim=-1)
        keep = (p.cumsum(-1) - p) < TOP_P
        p = p * keep
        p = p / p.sum(-1, keepdim=True)
        cdf = p.cumsum(-1)
        j = (cdf <= u).sum(-1).clamp(max=TOP_K - 1)
        j = torch.minimum(j, keep.sum(-1) - 1)
        return ids.gather(1, j[:, None])[:, 0]

    @torch.no_grad()
    def generate(self, cache, mask, real, ids, seed, max_new=MAX_NEW):
        logits, att, last_pos = self.first_step(cache, mask, real, ids)
        b = att.shape[0]
        gen = torch.Generator().manual_seed(seed)
        u = torch.rand(max_new, generator=gen).tolist()
        full = torch.zeros((b, att.shape[1] + max_new), dtype=torch.long, device="cuda")
        full[:, :att.shape[1]] = att
        cur = att.shape[1]
        rows = list(range(b))                                   # batch row -> condition index
        out_ids = [[] for _ in range(b)]
        done = [False] * b
        for step in range(max_new):
            tok = self.sample(logits, u[step])
            keep = []
            for i, t in enumerate(tok.tolist()):
                if t in self.eos:
                    done[rows[i]] = True
                else:
                    out_ids[rows[i]].append(t)
                    keep.append(i)
            if not keep or step == max_new - 1:
                break
            if len(keep) < len(rows):                           # drop finished rows from the batch
                k = torch.tensor(keep, device="cuda")
                cache.batch_select_indices(k)
                full, tok, last_pos = full[k], tok[k], last_pos[k]
                rows = [rows[i] for i in keep]
            full[:, cur] = 1
            cur += 1
            last_pos = last_pos + 1
            out = self.model(input_ids=tok[:, None], attention_mask=full[:, :cur], position_ids=last_pos[:, None],
                             past_key_values=cache, use_cache=True, logits_to_keep=1)
            logits = out.logits[:, -1].float()
        return out_ids, done

    def run_question(self, idx, q, seed, max_new=MAX_NEW):
        """decode the conditions GROUP at a time (GPU memory); every group gets the same random number at each step"""
        jids = self.judger_ids(q)
        res = {}
        for start in range(0, len(CONDITIONS), GROUP):
            group = CONDITIONS[start:start + GROUP]
            built = [self.build(c, idx, q) for c in group]
            cache, mask, real = self.batch_caches(built, len(jids) + max_new)
            built = [(None, vis, labels) for _, vis, labels in built]      # free the per-condition copies
            out_ids, done = self.generate(cache, mask, real, jids, seed * 100003 + idx, max_new)
            del cache
            torch.cuda.empty_cache()
            for c, (_, vis, labels), o, d in zip(group, built, out_ids, done):
                res[c] = {"past_len": len(vis), "hidden": len(vis) - sum(vis), "n_new": len(o), "finished": d,
                          "text": self.tok.decode(o, skip_special_tokens=True).strip()}
        return res


# -------------------------------------------------------------------- instrument checks
@torch.no_grad()
def selfcheck(P, items, idxs):
    from models import ModelWrapper
    mw = ModelWrapper.__new__(ModelWrapper)          # the repo's own sender pass, on the model already loaded
    mw.model, mw.tokenizer, mw.device, mw.latent_space_realign = P.model, P.tok, torch.device("cuda"), False
    rep = {}
    for idx in idxs:
        q = items[idx]["question"]
        past = None
        for role in SENDERS:                         # latent_steps=0, chained exactly as LatentMASMethod does
            ids = torch.tensor([P.tok(P.text(role, q), add_special_tokens=False)["input_ids"]], device="cuda")
            past = mw.generate_latent_batch(ids, attention_mask=torch.ones_like(ids), latent_steps=0, past_key_values=past)
        cache, vis, labels = P.build("full", idx, q)
        kv = max(max((a.keys - b.keys).abs().max().item(), (a.values - b.values).abs().max().item())
                 for a, b in zip(past.layers, cache.layers))
        built = [P.build(c, idx, q) for c in CONDITIONS]
        jids = P.judger_ids(q)
        bc, mask, real = P.batch_caches(built, len(jids) + 8)
        batched, _, _ = P.first_step(bc, mask, real, jids)
        diffs, argmax_same = [], 0
        for i, c in enumerate(CONDITIONS):
            one = [P.build(c, idx, q)]
            if c == "solo":
                x = torch.tensor([jids], device="cuda")
                single = P.model(input_ids=x, logits_to_keep=1).logits[:, -1].float()
            else:
                sc, sm, sr = P.batch_caches(one, len(jids) + 8)
                single, _, _ = P.first_step(sc, sm, sr, jids)
            lp_a, lp_b = single.log_softmax(-1), batched[i:i + 1].log_softmax(-1)
            diffs.append((lp_a.exp() * (lp_a - lp_b)).sum().item())
            argmax_same += int(lp_a.argmax() == lp_b.argmax())
        # hidden slots must be invisible: overwrite their K/V with noise and nothing may change
        hc, hv, hl = P.build("hide_instr", idx, q)
        sc, sm, sr = P.batch_caches([(hc, hv, hl)], len(jids) + 8)
        before, _, _ = P.first_step(sc, sm, sr, jids)
        hc, hv, hl = P.build("hide_instr", idx, q)
        hidden = [i for i, v in enumerate(hv) if not v]
        for layer in hc.layers:
            layer.keys[:, :, hidden] = torch.randn_like(layer.keys[:, :, hidden]) * 5
            layer.values[:, :, hidden] = torch.randn_like(layer.values[:, :, hidden]) * 5
        sc, sm, sr = P.batch_caches([(hc, hv, hl)], len(jids) + 8)
        after, _, _ = P.first_step(sc, sm, sr, jids)
        region_counts = {}
        for role, r in labels:
            region_counts[f"{role}.{r}"] = region_counts.get(f"{role}.{r}", 0) + 1
        rep[idx] = {"cache_vs_repo_maxabs": kv, "batched_vs_single_kl_max": max(diffs), "batched_vs_single_argmax_same": f"{argmax_same}/{len(CONDITIONS)}",
                    "hidden_noise_logit_maxabs": (before - after).abs().max().item(), "n_hidden": len(hidden), "regions": region_counts,
                    "hide_rand_count_ok": sum(1 for v in P.build("hide_rand", idx, q)[1] if not v) == len(hidden)}
        for role in SENDERS:
            ids, regions = P.sender(role, q)
            for name in ("pre", "q", "post", "tail"):
                seg = P.tok.decode([t for t, r in zip(ids, regions) if r == name])
                print(f"[{idx} {role}.{name}] {seg!r}"[:220])
    print(json.dumps(rep, indent=1))
    return rep


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen3-0.6B")
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--end", type=int, default=30)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--out", default=os.path.join(HERE, "runs", "scope", "main"))
    ap.add_argument("--selfcheck", action="store_true")
    ap.add_argument("--bench", action="store_true")
    a = ap.parse_args()
    items = list(load_task("gsm8k", split="test"))
    P = Pilot(a.model)
    if a.selfcheck:
        rep = selfcheck(P, items, [1000, 1001])
        os.makedirs(a.out, exist_ok=True)
        with open(os.path.join(a.out, "selfcheck.json"), "w", encoding="utf-8") as f:
            json.dump(rep, f, indent=1)
        return
    if a.bench:
        torch.cuda.reset_peak_memory_stats()
        t = time.time()
        res = P.run_question(1002, items[1002]["question"], a.seed)
        print(f"one question, {len(CONDITIONS)} conditions: {time.time() - t:.0f}s | peak GPU {torch.cuda.max_memory_allocated() / 2**30:.2f} GiB | "
              f"new tokens {[r['n_new'] for r in res.values()]}")
        return
    os.makedirs(a.out, exist_ok=True)
    path = os.path.join(a.out, "records.jsonl")
    have = set()
    if os.path.exists(path):
        with open(path, encoding="utf-8") as f:
            have = {json.loads(l)["idx"] for l in f if l.endswith("\n")}
    with open(os.path.join(a.out, "config.json"), "w", encoding="utf-8") as f:
        json.dump({"model": a.model, "seed": a.seed, "conditions": CONDITIONS, "dummy_answer": DUMMY_ANSWER, "temperature": TEMPERATURE,
                   "top_k": TOP_K, "top_p": TOP_P, "max_new_tokens": MAX_NEW, "torch": torch.__version__}, f, indent=1)
    for idx in range(a.start, a.end):
        if idx in have:
            continue
        t = time.time()
        res = P.run_question(idx, items[idx]["question"], a.seed)
        rec = {"idx": idx, "question": items[idx]["question"], "gold": items[idx]["gold"], "sec": round(time.time() - t, 1), "cond": res}
        with open(path, "a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        print(f"idx {idx} done in {rec['sec']}s | new tokens {[r['n_new'] for r in res.values()]}"
              f" | peak reserved {torch.cuda.max_memory_reserved() / 2**30:.2f} GiB", flush=True)
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
