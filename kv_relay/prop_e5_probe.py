"""E5 -- what do the sender's latent K/V encode, and does later = more?  (H4)  Extraction part (the ridge probes run on CPU in prop_stats.py).

Sender = the asymmetric "Reader" agent of run_asym.py: it reads  Database + Question  (synthetic eq_linear: "g(x) = a*x + b" for 3 functions, question "What is g(x0)?")
and runs m latent steps.  For every item we save, at layers {9, 18, 27, 35}, the K and the V vector (all 8 KV heads concatenated = 1024 numbers) at
   last   last prompt token (the position that, in an ordinary transformer, reads out the whole prompt)
   z1 z2 z5 z10 z20 z30 z40   latent steps j
   tok_a  tok_b   the database tokens that literally hold the coefficients a, b of the QUERIED function (positive control: should be readable)
Targets (in meta of the data file): a, b, x0, func, and y = a*x0 + b (the answer).
Writes <out>/feats.npz (+ targets.json), resumable.
"""
import argparse, os, time

from prop_common import *       # noqa: F401,F403
from run_asym import p_agent1_read      # noqa: E402

LAYERS = [9, 18, 27, 35]
LAT = [1, 2, 5, 10, 20, 30, 40]


def find_tok(enc, txt, char_pos):
    for t, (s0, e0) in enumerate(enc["offset_mapping"]):
        if s0 <= char_pos < e0:
            return t
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen3-4B")
    ap.add_argument("--quant", default="nf4", choices=["nf4", "none"])
    ap.add_argument("--data", default=os.path.join(HERE, "data", "eq_linear_n512.jsonl"))
    ap.add_argument("--n", type=int, default=300)
    ap.add_argument("--m", type=int, default=40)
    ap.add_argument("--out", default=os.path.join(HERE, "runs", "prop", "e5_probe"))
    a = ap.parse_args()
    for s_ in (sys.stdout, sys.stderr):
        s_.reconfigure(encoding="utf-8", errors="replace")
    os.makedirs(a.out, exist_ok=True)
    items = [json.loads(l) for l in open(a.data, encoding="utf-8")][: a.n]
    zp = os.path.join(a.out, "feats.npz")
    names = ["last"] + [f"z{j}" for j in LAT] + ["tok_a", "tok_b"]
    store = {}
    done = 0
    if os.path.exists(zp):
        z = np.load(zp)
        store = {k: z[k] for k in z.files}
        done = int(store["_done"][0])
        print(f"[resume] {done} items", flush=True)
    P = Probe(a.model, a.quant, thinking=False)
    t0 = time.time()
    buf = {f"{kind}|{l}|{n}": [] for kind in "KV" for l in LAYERS for n in names}
    if done:
        for k in buf:
            buf[k] = list(store[k][:done])
    for i, it in enumerate(items):
        if i < done:
            continue
        user = p_agent1_read(it["question"], it["database"])
        text = P.tok.apply_chat_template([{"role": "system", "content": SYSTEM}, {"role": "user", "content": user}],
                                         tokenize=False, add_generation_prompt=True, enable_thinking=False)
        enc = P.tok(text, add_special_tokens=False, return_offsets_mapping=True)
        ids = torch.tensor([enc["input_ids"]], device=P.device)
        n1 = ids.shape[1]
        # positions of the coefficient tokens of the queried function in the database
        db0 = text.index("Database:\n" + it["database"]) + len("Database:\n")
        line = [ln for ln in it["database"].split("\n") if ln.startswith(it["meta"]["func"] + "(x)")][0]
        ls = db0 + it["database"].index(line)
        pa = find_tok(enc, text, ls + line.index("=") + 2)                 # digit a
        pb = find_tok(enc, text, ls + len(line) - 1)                        # last char of the line = digit b (b is a single digit in this data)
        past = P.mw.generate_latent_batch(ids, attention_mask=torch.ones_like(ids), latent_steps=a.m, past_key_values=None)
        pos = {"last": n1 - 1, "tok_a": pa, "tok_b": pb}
        for j in LAT:
            pos[f"z{j}"] = n1 + j - 1
        for l in LAYERS:
            for kind, attr in (("K", "keys"), ("V", "values")):
                x = getattr(past.layers[l], attr)[0]                       # [Hkv, T, hd]
                for n, p in pos.items():
                    buf[f"{kind}|{l}|{n}"].append(x[:, p, :].reshape(-1).float().cpu().numpy().astype(np.float16))
        del past
        torch.cuda.empty_cache()
        if (i + 1) % 25 == 0 or i + 1 == len(items):
            np.savez(zp, _done=np.array([i + 1]), **{k: np.stack(v) for k, v in buf.items()})
            print(f"[{i+1}/{len(items)}] {time.time()-t0:.0f}s  n1={n1} tok_a={pa} tok_b={pb}", flush=True)
    meta = [it["meta"] for it in items]
    json.dump(dict(meta=meta, layers=LAYERS, positions=names, m=a.m), open(os.path.join(a.out, "targets.json"), "w"))
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
