"""Low-rank compression of the planner's latent KV (Z_P) -- the second maths-based method (EXPLORATORY, not in the pre-registered family).
Motivation (prop_latent_explain.py / fig6): the 40 x 1024 K and V matrices of Z_P have an effective rank of 8-15, about half that of 40 prompt tokens.
Method: for every layer, replace the K matrix and the V matrix of Z_P (shape [40, Hkv*d]) by its best rank-r approximation (truncated SVD, Eckart-Young:
minimal Frobenius error).  Storage per matrix: r*(40 + 1024) numbers  ~  r token-equivalents (a token costs 1024 per K or V and layer).
Judger view, Z_C / Z_R untouched, KL on the Judger's first 40 answer tokens vs. the uncompressed cache (same protocol as G1 keep-top-k).
Variants: both K,V at r in RANKS; V-only and K-only at r = 8.  Writes <out>/records.jsonl (resumable).
"""
import argparse, itertools, os, time

from prop_common import *       # noqa: F401,F403
from models import _past_length
from data import load_task

M = 40
RANKS = [1, 2, 4, 8, 12, 16, 24, 32]


@torch.no_grad()
def factors(past, a, b):
    out = []
    for lay in past.layers:
        f = {}
        for key in ("keys", "values"):
            x = getattr(lay, key)[0, :, a:b, :]                                  # [Hkv, 40, d]
            Hkv, m, d = x.shape
            mat = x.permute(1, 0, 2).reshape(m, Hkv * d).float()
            U, S, Vh = torch.linalg.svd(mat, full_matrices=False)
            f[key] = (U, S, Vh, (Hkv, m, d), x.dtype)
        out.append(f)
    return out


@torch.no_grad()
def set_rank(past, fac, a, b, r, which=("keys", "values")):
    for lay, f in zip(past.layers, fac):
        for key in which:
            U, S, Vh, (Hkv, m, d), dt = f[key]
            rec = (U[:, :r] * S[:r]) @ Vh[:r]
            getattr(lay, key)[0, :, a:b, :] = rec.reshape(m, Hkv, d).permute(1, 0, 2).to(dt)


@torch.no_grad()
def run_question(P, q, m, resp_len, g1, rec):
    t0 = time.time()
    dev = P.device
    past, seg, s = P.build(q, m)
    T3 = _past_length(past)
    ids_r = P.encode("judger", q)[1]
    base = vis_view(T3, T3, dev)
    resp = P.greedy(past, ids_r, base, T3, resp_len)
    if len(resp) < 4:
        rec["skipped"] = "short"
        return
    lp_full, _ = P.resp_logprobs(past, ids_r, resp, base, T3)
    a, b = seg["Z_P"]
    orig = [(lay.keys[0, :, a:b, :].clone(), lay.values[0, :, a:b, :].clone()) for lay in past.layers]
    fac = factors(past, a, b)
    rec["spec_energy"] = {}
    rec["rank"] = {}

    def restore():
        for lay, (k0, v0) in zip(past.layers, orig):
            lay.keys[0, :, a:b, :] = k0
            lay.values[0, :, a:b, :] = v0

    for r in RANKS:
        set_rank(past, fac, a, b, r)
        kl, fl = kl_of(P, past, ids_r, resp, lp_full, base, T3)
        # relative Frobenius error of the compressed K and V (mean over layers)
        ek = np.mean([float(1 - (f["keys"][1][:r] ** 2).sum() / (f["keys"][1] ** 2).sum()) for f in fac])
        ev = np.mean([float(1 - (f["values"][1][:r] ** 2).sum() / (f["values"][1] ** 2).sum()) for f in fac])
        rec["rank"][f"KV{r}"] = dict(kl=kl, flip=fl, err_k=ek, err_v=ev)
        restore()
    for tag, which in (("V8", ("values",)), ("K8", ("keys",))):
        set_rank(past, fac, a, b, 8, which)
        kl, fl = kl_of(P, past, ids_r, resp, lp_full, base, T3)
        rec["rank"][tag] = dict(kl=kl, flip=fl)
        restore()
    kl0, _ = kl_of(P, past, ids_r, resp, lp_full, base, T3)           # restore sanity: must be ~0
    rec["restore_kl"] = kl0
    rec["total_s"] = time.time() - t0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen3-4B")
    ap.add_argument("--quant", default="nf4", choices=["nf4", "none"])
    ap.add_argument("--n", type=int, default=48)
    ap.add_argument("--m", type=int, default=M)
    ap.add_argument("--resp_len", type=int, default=40)
    ap.add_argument("--out", default=os.path.join(HERE, "runs", "prop", "explain_lowrank"))
    a = ap.parse_args()
    for s_ in (sys.stdout, sys.stderr):
        s_.reconfigure(encoding="utf-8", errors="replace")
    os.makedirs(a.out, exist_ok=True)
    jp = os.path.join(a.out, "records.jsonl")
    done = load_jsonl(jp)
    print(f"[config] n={a.n}; {len(done)} done", flush=True)
    P = Probe(a.model, a.quant, thinking=False)
    items = list(itertools.islice(load_task("gsm8k", "test"), a.n))
    with open(jp, "a", encoding="utf-8") as jl:
        for i, it in enumerate(items):
            if i < len(done):
                continue
            rec = dict(idx=i, gold=it["gold"])
            try:
                run_question(P, it["question"], a.m, a.resp_len, None, rec)
            except Exception:
                import traceback
                rec["error"] = traceback.format_exc()[-800:]
                print(f"[q{i}] ERROR\n{rec['error']}", flush=True)
                torch.cuda.empty_cache()
            jl.write(json.dumps(rec, ensure_ascii=False) + "\n")
            jl.flush()
            rk = rec.get("rank", {})
            print(f"[q{i}] {rec.get('total_s', 0):.0f}s KV4={rk.get('KV4', {}).get('kl', float('nan')):.3f} KV8={rk.get('KV8', {}).get('kl', float('nan')):.3f} "
                  f"KV16={rk.get('KV16', {}).get('kl', float('nan')):.3f} restore={rec.get('restore_kl', float('nan')):.4f} peak={torch.cuda.max_memory_allocated()/2**30:.2f}GiB", flush=True)
            torch.cuda.empty_cache()
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
