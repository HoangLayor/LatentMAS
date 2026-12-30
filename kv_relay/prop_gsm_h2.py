"""G2 -- does the useful part of the latent KV depend on the receiver's ROLE (H2) and on the QUESTION (H3)?  GSM8K, Qwen3-4B nf4.
See PROPOSAL_PREREG_VI.md.

Same cache for every receiver:  [P_planner | Z_planner]  (the critic's view).  Five receivers read it with different prompts:
   critic, refiner, judger (the repo's prompts), neutral (no role words), critic_para (a paraphrase of the critic prompt = noise floor).
For each receiver prompt: its own greedy answer (40 tokens) and
   att_j   attention it pays to each of the m latent positions (mean over layers/heads/query tokens)
   Delta_j leave-one-out: KL(full || cut z_j) for each of the m positions  (m forwards per receiver)
E4(iii) mask transfer: for target receivers critic and judger keep ONLY the top-k latent positions (k = 10 = 25 %, and 4) chosen from
   own / other receivers / previous question's own Delta / running prior of the same receiver / last-k / random, and report KL to the full cache.
Writes <out>/records.jsonl (resumable; the running prior is rebuilt from the file).
"""
import argparse, itertools, os, time

from prop_common import *       # noqa: F401,F403
from models import _past_length
from data import load_task

RECEIVERS = ["critic", "refiner", "judger", "neutral", "critic_para"]
TARGETS = ["critic", "judger"]
KT = [10, 4]


def run_question(P, q, m, resp_len, rng, state, rec):
    t0 = time.time()
    dev = P.device
    past, prefix, (pa, pb), (za, zb) = build_planner(P, q, m)
    T = _past_length(past)
    base = vis_ones(T, dev)
    rec["lens"] = dict(prefix=prefix, P=[pa, pb], Z=[za, zb], T=T)
    rec["build_s"] = time.time() - t0
    R = {}
    for name in RECEIVERS:
        ids_r = receiver_ids(P, name, q)
        resp = P.greedy(past, ids_r, base, T, resp_len)
        if len(resp) < 4:
            R[name] = dict(skipped=True, resp_len=len(resp))
            continue
        lp_full, atts = P.resp_logprobs(past, ids_r, resp, base, T, attn=True)
        prof = attn_profile(atts, T, ids_r.shape[1] + len(resp))
        del atts
        att = prof[:, za:zb].mean(0).numpy()
        share = dict(Z=prof[:, za:zb].sum(-1).mean().item(), P=prof[:, pa:pb].sum(-1).mean().item(), prefix=prof[:, :prefix].sum(-1).mean().item())
        del prof
        delta = [kl_of(P, past, ids_r, resp, lp_full, cut(base, [za + j]), T)[0] for j in range(m)]
        kl_all, _ = kl_of(P, past, ids_r, resp, lp_full, cut(base, list(range(za, zb))), T)
        R[name] = dict(resp_len=len(resp), resp_text=P.tok.decode(resp), att=att.tolist(), share=share, delta=delta, kl_cut_Z=kl_all,
                       _ids=ids_r, _resp=resp, _lp=lp_full)
        torch.cuda.empty_cache()
    # ---- E4(iii): mask transfer. orders come from Delta of other receivers / previous question / running prior
    rec["transfer"] = {}
    for tgt in TARGETS:
        if tgt not in R or R[tgt].get("skipped"):
            continue
        t = R[tgt]
        res = {}
        sources = {"own": R[tgt]["delta"]}
        for o in RECEIVERS:
            if o != tgt and o in R and not R[o].get("skipped"):
                sources["from_" + o] = R[o]["delta"]
        if state["prev_delta"].get(tgt) is not None:
            sources["prev_question"] = state["prev_delta"][tgt]
        if len(state["hist"].get(tgt, [])) >= 5:
            sources["prior"] = list(np.mean(state["hist"][tgt], axis=0))
        for k in KT:
            for sname, vec in sources.items():
                keep = set(int(j) for j in np.argsort(-np.asarray(vec), kind="stable")[:k])
                kl, fl = kl_of(P, past, t["_ids"], t["_resp"], t["_lp"], cut(base, [za + j for j in range(m) if j not in keep]), T)
                res[f"{sname}@{k}"] = dict(kl=kl, flip=fl)
            for name, keepf in (("last_k", lambda k: set(range(m - k, m))), ("first_k", lambda k: set(range(k)))):
                keep = keepf(k)
                kl, fl = kl_of(P, past, t["_ids"], t["_resp"], t["_lp"], cut(base, [za + j for j in range(m) if j not in keep]), T)
                res[f"{name}@{k}"] = dict(kl=kl, flip=fl)
            rv = []
            for _ in range(2):
                keep = set(rng.sample(range(m), k))
                rv.append(kl_of(P, past, t["_ids"], t["_resp"], t["_lp"], cut(base, [za + j for j in range(m) if j not in keep]), T))
            res[f"random@{k}"] = dict(kl=mean([x[0] for x in rv]), flip=mean([x[1] for x in rv]))
        rec["transfer"][tgt] = res
    for tgt in TARGETS:
        if tgt in R and not R[tgt].get("skipped"):
            state["prev_delta"][tgt] = R[tgt]["delta"]
            state["hist"].setdefault(tgt, []).append(R[tgt]["delta"])
    rec["recv"] = {n: {k: v for k, v in r.items() if not k.startswith("_")} for n, r in R.items()}
    rec["total_s"] = time.time() - t0
    del past, R


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen3-4B")
    ap.add_argument("--quant", default="nf4", choices=["nf4", "none"])
    ap.add_argument("--n", type=int, default=30)
    ap.add_argument("--m", type=int, default=40)
    ap.add_argument("--resp_len", type=int, default=40)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=os.path.join(HERE, "runs", "prop", "g2_gsm_h2"))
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
    state = {"prev_delta": {}, "hist": {}}
    for d in done:                                           # rebuild the running prior / previous-question state from the file
        for tgt in TARGETS:
            r = d.get("recv", {}).get(tgt)
            if r and "delta" in r:
                state["prev_delta"][tgt] = r["delta"]
                state["hist"].setdefault(tgt, []).append(r["delta"])
    print(f"[config] {cfg} n={a.n}; {len(done)} done", flush=True)
    P = Probe(a.model, a.quant, thinking=False)
    items = list(itertools.islice(load_task("gsm8k", "test"), a.n))
    with open(jp, "a", encoding="utf-8") as jl:
        for i, it in enumerate(items):
            if i < len(done):
                continue
            rec = dict(idx=i, question=it["question"], gold=it["gold"])
            rng = random.Random(10_000 * a.seed + i)
            try:
                run_question(P, it["question"], a.m, a.resp_len, rng, state, rec)
            except Exception:
                import traceback
                rec["error"] = traceback.format_exc()[-800:]
                print(f"[q{i}] ERROR\n{rec['error']}", flush=True)
                torch.cuda.empty_cache()
            jl.write(json.dumps(rec, ensure_ascii=False) + "\n")
            jl.flush()
            r = rec.get("recv", {})
            print(f"[q{i}] {rec.get('total_s', 0):.0f}s  sumDelta " + " ".join(f"{n}={sum(v['delta']):.2f}" for n, v in r.items() if 'delta' in v)
                  + f"  peak={torch.cuda.max_memory_allocated()/2**30:.2f}GiB", flush=True)
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
