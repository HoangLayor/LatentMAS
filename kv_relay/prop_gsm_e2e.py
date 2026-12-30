"""G3 -- end-to-end test of the proposed method on GSM8K (Qwen3-4B nf4, non-thinking, greedy): does adaptive pruning of the relayed latents keep accuracy?
See PROPOSAL_PREREG_VI.md (hypothesis M).  Needs the records of G1 (prop_gsm_mech.py): its attention profiles and leave-one-out Delta_j are the selectors.

The cache is built once per question with FULL information (planner -> critic -> refiner, m = 40 latents each); only the Judger's view is masked
(prompt KV always fully visible, RoPE kept).  Each of the three latent regions Z_P, Z_C, Z_R keeps k of its 40 positions chosen by a rule:

  last_k / first_k / random           fixed, question-blind
  prior                               top-k of the MEAN Judger attention over the other questions (leave-one-out): one fixed mask per role
  attn_own                            top-k of this question's Judger attention (role- and question-adaptive)
  attn_hop                            Z_P by the CRITIC's attention, Z_C by the REFINER's, Z_R by the JUDGER's (each region chosen by its own next receiver)
  attn_prev                           top-k of the previous question's Judger attention (role-right, question-wrong)
  bottom_attn                         the k LEAST attended positions (anti-selection control)
  delta_top                           top-k of this question's leave-one-out Delta (oracle for the KL criterion)
References: full (all latents), m0 (no latent step at all: prompts only), solo (Judger alone, no cache), cutZ (full cache, every latent hidden).
k = 10 (25 %) for all rules; k = 4 and 20 for last_k, random, attn_own.
Score = last \\boxed{} (else last number) == gold, as the repo does.  Writes <out>/records.jsonl (resumable).
"""
import argparse, itertools, os, time

from prop_common import *       # noqa: F401,F403
from models import _past_length
from data import load_task
from transformers import DynamicCache
from utils import extract_gsm8k_answer, normalize_answer

REGIONS = ("Z_P", "Z_C", "Z_R")


def distinct_ratio(text):
    w = text.split()
    b = list(zip(w, w[1:]))
    return len(set(b)) / max(1, len(b))


def keep_sets(rule, k, g1, i, pool, m, rng):
    """{region: set(kept positions)} or None if the rule cannot be evaluated for this question"""
    me = g1[i]["recv"]
    def att(rec, who, z):
        r = rec["recv"].get(who, {})
        return r.get("att", {}).get(z)
    out = {}
    for z in REGIONS:
        if rule == "last_k":
            out[z] = set(range(m - k, m))
        elif rule == "first_k":
            out[z] = set(range(k))
        elif rule == "random":
            out[z] = set(rng.sample(range(m), k))
        elif rule in ("attn_own", "bottom_attn"):
            v = att(g1[i], "judger", z)
            if v is None:
                return None
            o = np.argsort(-np.asarray(v), kind="stable")
            out[z] = set(int(j) for j in (o[:k] if rule == "attn_own" else o[::-1][:k]))
        elif rule == "attn_hop":
            who = {"Z_P": "critic", "Z_C": "refiner", "Z_R": "judger"}[z]
            v = att(g1[i], who, z)
            if v is None:
                return None
            out[z] = set(int(j) for j in np.argsort(-np.asarray(v), kind="stable")[:k])
        elif rule == "attn_prev":
            prev = pool[(pool.index(i) - 1) % len(pool)]
            v = att(g1[prev], "judger", z)
            if v is None:
                return None
            out[z] = set(int(j) for j in np.argsort(-np.asarray(v), kind="stable")[:k])
        elif rule == "prior":
            vs = [att(g1[j], "judger", z) for j in pool if j != i]
            vs = [v for v in vs if v is not None]
            if len(vs) < 5:
                return None
            out[z] = set(int(j) for j in np.argsort(-np.mean(vs, axis=0), kind="stable")[:k])
        elif rule == "delta_top":
            d = me.get("judger", {}).get("delta", {}).get(z)
            if d is None:
                return None
            out[z] = set(int(j) for j in np.argsort(-np.asarray(d), kind="stable")[:k])
        else:
            raise ValueError(rule)
    return out


CONDS = [("k10", "last_k", 10), ("k10", "first_k", 10), ("k10", "random", 10), ("k10", "attn_own", 10), ("k10", "attn_hop", 10),
         ("k10", "attn_prev", 10), ("k10", "prior", 10), ("k10", "bottom_attn", 10), ("k10", "delta_top", 10),
         ("k4", "last_k", 4), ("k4", "random", 4), ("k4", "attn_own", 4), ("k20", "last_k", 20), ("k20", "random", 20), ("k20", "attn_own", 20)]


def run_question(P, q, gold, m, max_new, g1, i, pool, rng, rec):
    t0 = time.time()
    dev = P.device
    gold_n = normalize_answer(gold)

    def score(ids):
        text = P.tok.decode(ids)
        pred = normalize_answer(extract_gsm8k_answer(text))
        return dict(ok=bool(pred is not None and pred == gold_n), pred=pred, n=len(ids), finished=len(ids) < max_new,
                    boxed="\\boxed{" in text, distinct=distinct_ratio(text), text=text)

    past, seg, s = P.build(q, m)
    T3 = _past_length(past)
    rec["lens"] = {k: list(v) for k, v in seg.items()}
    ids_j = P.encode("judger", q)[1]
    ones = vis_ones(T3, dev)
    e2e, skipped = {}, []

    def run(name, vis):
        t = time.time()
        e2e[name] = score(P.greedy(past, ids_j, vis, T3, max_new))
        e2e[name]["secs"] = time.time() - t

    run("full", ones)
    run("cutZ", cut(ones, region_idx(seg, *REGIONS)))
    for tag, rule, k in CONDS:
        ks = keep_sets(rule, k, g1, i, pool, m, rng)
        name = f"{rule}@{k}"
        if ks is None:
            skipped.append(name)
            continue
        hide = [seg[z][0] + j for z in REGIONS for j in range(m) if j not in ks[z]]
        run(name, cut(ones, hide))
        e2e[name]["kept"] = {z: sorted(v) for z, v in ks.items()}
    del past
    torch.cuda.empty_cache()
    solo = DynamicCache()
    e2e["solo"] = score(P.greedy(solo, ids_j, torch.zeros(0, dtype=torch.long, device=dev), 0, max_new))
    del solo
    p0, _, _ = P.build(q, 0)
    T0 = _past_length(p0)
    e2e["m0"] = score(P.greedy(p0, ids_j, vis_ones(T0, dev), T0, max_new))
    del p0
    torch.cuda.empty_cache()
    rec["e2e"], rec["skipped"], rec["total_s"] = e2e, skipped, time.time() - t0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen3-4B")
    ap.add_argument("--quant", default="nf4", choices=["nf4", "none"])
    ap.add_argument("--g1", default=os.path.join(HERE, "runs", "prop", "g1_gsm_mech", "records.jsonl"))
    ap.add_argument("--n", type=int, default=40)
    ap.add_argument("--m", type=int, default=40)
    ap.add_argument("--max_new", type=int, default=384)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=os.path.join(HERE, "runs", "prop", "g3_gsm_e2e"))
    a = ap.parse_args()
    for s_ in (sys.stdout, sys.stderr):
        s_.reconfigure(encoding="utf-8", errors="replace")
    os.makedirs(a.out, exist_ok=True)
    jp = os.path.join(a.out, "records.jsonl")
    cfg = {k: v for k, v in vars(a).items() if k not in ("out", "n", "g1")}
    cp = os.path.join(a.out, "config.json")
    if os.path.exists(cp) and json.load(open(cp, encoding="utf-8")) != cfg:
        ap.error("--out already holds a different configuration")
    json.dump(cfg, open(cp, "w", encoding="utf-8"), indent=2)
    g1 = {r["idx"]: r for r in load_jsonl(a.g1) if "recv" in r and "judger" in r["recv"] and "att" in r["recv"]["judger"]}
    pool = sorted(g1)
    print(f"[G1] {len(pool)} usable questions in {a.g1}", flush=True)
    done = load_jsonl(jp)
    print(f"[config] {cfg} n={a.n}; {len(done)} done", flush=True)
    P = Probe(a.model, a.quant, thinking=False)
    items = list(itertools.islice(load_task("gsm8k", "test"), a.n))
    with open(jp, "a", encoding="utf-8") as jl:
        for i, it in enumerate(items):
            if i < len(done):
                continue
            if i not in g1:
                print(f"[q{i}] no usable G1 record -> skipped", flush=True)
                jl.write(json.dumps(dict(idx=i, skipped_no_g1=True)) + "\n")
                continue
            rec = dict(idx=i, question=it["question"], gold=it["gold"])
            rng = random.Random(20_000 * a.seed + i)
            try:
                run_question(P, it["question"], it["gold"], a.m, a.max_new, g1, i, pool, rng, rec)
            except Exception:
                import traceback
                rec["error"] = traceback.format_exc()[-800:]
                print(f"[q{i}] ERROR\n{rec['error']}", flush=True)
                torch.cuda.empty_cache()
            jl.write(json.dumps(rec, ensure_ascii=False) + "\n")
            jl.flush()
            e = rec.get("e2e", {})
            print(f"[q{i}] {rec.get('total_s', 0):.0f}s gold={rec['gold']} " + " ".join(f"{k}={'Y' if v['ok'] else 'n'}" for k, v in e.items()), flush=True)
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
