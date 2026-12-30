"""G1 -- mechanism of the relayed latent KV on GSM8K (Qwen3-4B nf4), tests H0 / H1 (and the raw material for H3, H4).
See PROPOSAL_PREREG_VI.md.  Per question, on the repo's sequential pipeline (planner -> critic -> refiner -> judger), m latent steps each:

  E1  for every edge S -> receiver (P->C, P->R, C->R, P->J, C->J, R->J) cut {Z_S, P_S, both, 40 random tokens of P_S}; KL + argmax flips
  E2  attention of every receiver on every visible latent position (mean over layers/heads/query tokens), region shares
  E3  Judger leave-one-out Delta_j for ALL 120 latent slots (Z_P, Z_C, Z_R);
      keep-top-k curves on Z_P (k = 1, 4, 10, 20) for rules top_delta / top_attn / last_k / first_k / stride / random
  E5a swap of the VALUE vector of z_j (Z_P) with the one from the previous question (content vs. mere presence), Judger
  E5c-lite similarity of the planner's latent steps (centred cosine of K and V)

KL = KL(p_full || p_ablated) per token over the first --resp_len tokens of the receiver's own greedy answer (teacher forced).
Ablation = attention mask on cache slots, RoPE positions untouched, the 24-token system prefix is never cut.
Writes <out>/records.jsonl (resumable).
"""
import argparse, itertools, os, time

from prop_common import *       # noqa: F401,F403
from models import _past_length
from data import load_task

M = 40
KS_KEEP = [1, 4, 10, 20]
EDGES = {"critic": [("P->C", "P_P", "Z_P")],
         "refiner": [("P->R", "P_P", "Z_P"), ("C->R", "P_C", "Z_C")],
         "judger": [("P->J", "P_P", "Z_P"), ("C->J", "P_C", "Z_C"), ("R->J", "P_R", "Z_R")]}
VISIBLE_Z = {"critic": ["Z_P"], "refiner": ["Z_P", "Z_C"], "judger": ["Z_P", "Z_C", "Z_R"]}


def latent_sim(P, past, seg, m):
    sim = {}
    L = P.cfg.num_hidden_layers
    for tag, key in (("V", "values"), ("K", "keys")):
        for l in (L // 4, L // 2, 3 * L // 4):
            x = getattr(past.layers[l], key)[0, :, seg["Z_P"][0]:seg["Z_P"][1], :].float()
            x = x.permute(1, 0, 2).reshape(m, -1)
            x = torch.nn.functional.normalize(x - x.mean(0, keepdim=True), dim=-1)
            c = x @ x.T
            th = m // 3
            adj = torch.diagonal(c, 1)
            sim[f"{tag}{l}"] = dict(adjacent_early=adj[:th].mean().item(), adjacent_late=adj[-th:].mean().item(),
                                    early_vs_late=c[:th, -th:].mean().item(),
                                    mean_offdiag=((c.sum() - c.diag().sum()) / (m * (m - 1))).item())
    return sim


def run_question(P, q, m, resp_len, rng, prev_v, rec):
    t0 = time.time()
    dev = P.device
    past, seg, s = P.build(q, m)
    T3 = _past_length(past)
    tview = {"critic": seg["Z_P"][1], "refiner": seg["Z_C"][1], "judger": T3}
    rec["lens"] = {k: list(v) for k, v in seg.items()}
    rec["prefix"], rec["T3"], rec["build_s"] = s, T3, time.time() - t0
    rec["sim"] = latent_sim(P, past, seg, m)
    rec["recv"] = {}
    L = P.cfg.num_hidden_layers
    for rname in ("critic", "refiner", "judger"):
        t1 = time.time()
        ids_r = P.encode(rname, q)[1]
        tv = tview[rname]
        base = vis_view(T3, tv, dev)
        resp = P.greedy(past, ids_r, base, tv, resp_len)
        if len(resp) < 4:
            rec["recv"][rname] = dict(skipped="response shorter than 4 tokens", resp_len=len(resp))
            continue
        lp_full, atts = P.resp_logprobs(past, ids_r, resp, base, tv, attn=True)
        agree = (lp_full.argmax(-1) == torch.tensor(resp, device=dev)).float().mean().item()
        prof = attn_profile(atts, T3, ids_r.shape[1] + len(resp))
        del atts
        V = dict(resp_len=len(resp), tf_top1_agree=agree, resp_text=P.tok.decode(resp))
        V["share"] = {"self": prof[:, T3:].sum(-1).mean().item(), "prefix": prof[:, :s].sum(-1).mean().item()}
        V["att"] = {}
        for r in list(seg):
            a, b = seg[r]
            if b <= tv:
                V["share"][r] = prof[:, a:b].sum(-1).mean().item()
        for z in VISIBLE_Z[rname]:
            a, b = seg[z]
            V["att"][z] = prof[:, a:b].mean(0).numpy().tolist()
        if rname == "judger":
            a, b = seg["Z_P"]
            V["att_band_Z_P"] = {f"L{lo}-{hi}": prof[lo:hi + 1, a:b].mean(0).numpy().tolist()
                                 for lo, hi in ((0, L // 3 - 1), (L // 3, 2 * L // 3 - 1), (2 * L // 3, L - 1))}
        del prof
        # ---------------------------------------------------------------- E1
        V["edges"] = {}
        for ename, preg, zreg in EDGES[rname]:
            zi, pi = region_idx(seg, zreg), region_idx(seg, preg)
            conds = {"Z": zi, "P": pi, "both": zi + pi, "randP": rng.sample(pi, min(len(zi), len(pi)))}
            res = {}
            for cn, idx in conds.items():
                kl, fl = kl_of(P, past, ids_r, resp, lp_full, cut(base, idx), tv)
                res[cn] = dict(n=len(idx), kl=kl, flip=fl)
            V["edges"][ename] = res
        if rname == "judger":
            # ---------------------------------------------------------------- E3: Delta_j for all latent slots of the Judger's view
            V["delta"] = {}
            for z in ("Z_P", "Z_C", "Z_R"):
                a, b = seg[z]
                V["delta"][z] = [kl_of(P, past, ids_r, resp, lp_full, cut(base, [j]), tv)[0] for j in range(a, b)]
            # keep-top-k curves on Z_P (cut every other Z_P slot)
            a, b = seg["Z_P"]
            dz, az = np.asarray(V["delta"]["Z_P"]), np.asarray(V["att"]["Z_P"])
            orders = {"top_delta": list(np.argsort(-dz, kind="stable")), "top_attn": list(np.argsort(-az, kind="stable")),
                      "last_k": list(range(m - 1, -1, -1)), "first_k": list(range(m)), "stride": None, "random": None}
            curves = {}
            for rule, od in orders.items():
                curves[rule] = {}
                for k in KS_KEEP:
                    draws = [pick(rule, od, k, m, rng) for _ in range(2 if rule == "random" else 1)]
                    vals = []
                    for keep in draws:
                        kl, fl = kl_of(P, past, ids_r, resp, lp_full, cut(base, [a + j for j in range(m) if j not in keep]), tv)
                        vals.append((kl, fl))
                    curves[rule][str(k)] = dict(kl=mean([v[0] for v in vals]), flip=mean([v[1] for v in vals]))
            V["keep_curves_Z_P"] = curves
            # ---------------------------------------------------------------- E5a: swap the value vector of z_j with the previous question's z_j
            if prev_v is not None:
                orig = [lay.values[:, :, a:b, :].clone() for lay in past.layers]
                sw = []
                for j in range(m):
                    for l, lay in enumerate(past.layers):
                        lay.values[:, :, a + j, :] = prev_v[l][:, :, j, :]
                    sw.append(kl_of(P, past, ids_r, resp, lp_full, base, tv)[0])
                    for l, lay in enumerate(past.layers):
                        lay.values[:, :, a + j, :] = orig[l][:, :, j, :]
                V["swapV_Z_P"] = sw
                del orig
        V["secs"] = time.time() - t1
        rec["recv"][rname] = V
        del lp_full
        torch.cuda.empty_cache()
    a, b = seg["Z_P"]
    new_prev = [lay.values[:, :, a:b, :].clone() for lay in past.layers]
    rec["total_s"] = time.time() - t0
    return new_prev


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen3-4B")
    ap.add_argument("--quant", default="nf4", choices=["nf4", "none"])
    ap.add_argument("--n", type=int, default=48)
    ap.add_argument("--m", type=int, default=M)
    ap.add_argument("--resp_len", type=int, default=40)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=os.path.join(HERE, "runs", "prop", "g1_gsm_mech"))
    a = ap.parse_args()
    for s_ in (sys.stdout, sys.stderr):
        s_.reconfigure(encoding="utf-8", errors="replace")
    os.makedirs(a.out, exist_ok=True)
    jp = os.path.join(a.out, "records.jsonl")
    cfg = {k: v for k, v in vars(a).items() if k not in ("out", "n")}
    cp = os.path.join(a.out, "config.json")
    if os.path.exists(cp) and json.load(open(cp, encoding="utf-8")) != cfg:
        ap.error("--out already holds a different configuration")
    json.dump(cfg, open(cp, "w", encoding="utf-8"), indent=2)
    done = load_jsonl(jp)
    print(f"[config] {cfg} n={a.n}; {len(done)} done", flush=True)
    P = Probe(a.model, a.quant, thinking=False)
    items = list(itertools.islice(load_task("gsm8k", "test"), a.n))
    prev_v = None
    with open(jp, "a", encoding="utf-8") as jl:
        for i, it in enumerate(items):
            if i < len(done):
                continue
            rec = dict(idx=i, question=it["question"], gold=it["gold"])
            rng = random.Random(10_000 * a.seed + i)
            try:
                prev_v = run_question(P, it["question"], a.m, a.resp_len, rng, prev_v, rec)
            except Exception:
                import traceback
                rec["error"] = traceback.format_exc()[-800:]
                print(f"[q{i}] ERROR\n{rec['error']}", flush=True)
                prev_v = None
                torch.cuda.empty_cache()
            jl.write(json.dumps(rec, ensure_ascii=False) + "\n")
            jl.flush()
            j = rec.get("recv", {}).get("judger", {})
            print(f"[q{i}] {rec.get('total_s', 0):.0f}s  judger P->J: Z={j.get('edges', {}).get('P->J', {}).get('Z', {}).get('kl', float('nan')):.3f} "
                  f"randP={j.get('edges', {}).get('P->J', {}).get('randP', {}).get('kl', float('nan')):.3f}  peak={torch.cuda.max_memory_allocated()/2**30:.2f}GiB", flush=True)
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
