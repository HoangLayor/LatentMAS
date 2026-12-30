"""LOC, development split: which score puts the answer sentence first?  (CPU only; rules in LOC_PREREG_VI.md)
usage: python loc_stats.py [--run runs/loc/dev] [--write_heads]      prints tables; --write_heads freezes the chosen heads in runs/loc/heads.json
"""
import argparse, json, os, sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
BUDGETS = (0.10, 0.15, 0.25, 0.40)
NAMES = {"squad_n512": "SQuAD", "hotpot_n512": "HotpotQA", "musique_n512": "MuSiQue"}
SIZES = (5, 10, 20, 50, 100)
GROUPS = {"all": 0, "question": 1, "last": 2}


def load(run):
    out = []
    for line in open(os.path.join(run, "records.jsonl"), encoding="utf-8"):
        r = json.loads(line)
        with np.load(os.path.join(run, "arr", f"{r['dataset']}_{r['idx']}.npz")) as z:
            r["H"] = z["H"]                                  # [tail 0 neutral, 1 question, 2 +s1, 3 +s1+s2][group][layer][head][sentence]
        r["L"] = np.array(r["lens"], float)
        r["ans"] = np.array(r["is_ans"], bool)
        out.append(r)
    return out


# ---------------------------------------------------------------- orders
def by(score):
    return [int(i) for i in np.argsort(-np.asarray(score, float), kind="stable")]


def s_e1(r, tail=1):
    return (r["H"][tail, 0] - r["H"][0, 0]).mean((0, 1)) / r["L"]


def o_iter(r):
    p = list(dict.fromkeys(r["picked"][:2]))
    return p + [i for i in by(s_e1(r, 3)) if i not in p]


def head_scores(r, group, contrast, tail=1):
    """[1152, sentences]: per-token attention of every head"""
    h = r["H"][tail, group] - (r["H"][0, group] if contrast else 0.0)
    return h.reshape(-1, h.shape[-1]) / r["L"]


def combine(S, heads, norm):
    S = S[heads]
    if norm == "z":
        S = (S - S.mean(1, keepdims=True)) / (S.std(1, keepdims=True) + 1e-12)
    return S.mean(0)


# ---------------------------------------------------------------- metrics
def kept(order, L, b):
    k, tot, out = max(1, int(np.ceil(b * L.sum()))), 0, []
    for i in order:
        out.append(i); tot += L[i]
        if tot >= k:
            break
    return out


def recall(r, order, b):
    return float(r["ans"][kept(order, r["L"], b)].any())


def rr(r, order):
    return 1.0 / (1 + min(order.index(i) for i in np.flatnonzero(r["ans"])))


def reach(r, order):
    """share of the passage tokens sent when the answer sentence arrives"""
    n = 0.0
    for i in order:
        n += r["L"][i]
        if r["ans"][i]:
            return n / r["L"].sum()


def binom_p(k, n):
    from math import comb
    return 1.0 if n == 0 else min(1.0, 2 * sum(comb(n, i) for i in range(min(k, n - k) + 1)) / 2 ** n)


def rr_heads(S, ans):
    """reciprocal rank of the best answer sentence, for every head at once"""
    best = np.where(ans, S, -np.inf).max(1, keepdims=True)
    return 1.0 / (1 + (S > best).sum(1))


def folds(items, k=5):
    """by passage, so that two questions on one passage never sit on both sides"""
    keys = sorted({r["db"] for r in items})
    perm = np.random.default_rng(0).permutation(len(keys))
    f = {keys[j]: int(i % k) for i, j in enumerate(perm)}
    return np.array([f[r["db"]] for r in items])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default=os.path.join(HERE, "runs", "loc", "dev"))
    ap.add_argument("--write_heads", action="store_true")
    a = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    every = load(a.run)
    items = [r for r in every if r["ans"].any()]
    ds = np.array([r["dataset"] for r in items])
    print(f"{len(every)} questions, {len(items)} with an answer sentence:", {NAMES[d]: int((ds == d).sum()) for d in NAMES})
    w = np.array([1.0 / (ds == d).sum() for d in ds])        # datasets weigh the same when heads are ranked
    fold = folds(items)

    orders = {"E1": [by(s_e1(r)) for r in items], "iter": [o_iter(r) for r in items], "lex": [by(r["lex"]) for r in items],
              "attention (no contrast)": [by(r["H"][1, 0].mean((0, 1)) / r["L"]) for r in items]}

    # ---- head subsets, everything chosen by 5-fold cross-validation
    cv = []
    for g, gi in GROUPS.items():
        for contrast in (True, False):
            S = [head_scores(r, gi, contrast) for r in items]
            R = np.stack([rr_heads(s, r["ans"]) for s, r in zip(S, items)])             # items x heads
            top = {f: np.argsort(-(R[fold != f] * w[fold != f, None]).sum(0), kind="stable") for f in range(5)}
            for n in SIZES:
                for norm in ("raw", "z"):
                    o = [by(combine(S[i], top[fold[i]][:n], norm)) for i in range(len(items))]
                    cv.append((np.mean([recall(r, x, 0.10) for r, x in zip(items, o)]), np.mean([rr(r, x) for r, x in zip(items, o)]), (g, contrast, n, norm), o))
    cv.sort(key=lambda t: (-t[0], -t[1]))
    print("\nbest head settings (5-fold CV, pooled recall@10%, MRR):")
    for c in cv[:6] + cv[-2:]:
        print(f"   {c[0]*100:5.1f}  {c[1]:.3f}  query tokens={c[2][0]}, contrast={c[2][1]}, heads={c[2][2]}, {c[2][3]}")
    g, contrast, n, norm = cv[0][2]
    orders["heads"] = cv[0][3]

    # ---- the same heads, asked again with question + s1
    S1, S2 = [head_scores(r, GROUPS[g], contrast) for r in items], [head_scores(r, GROUPS[g], contrast, 2) for r in items]
    R = np.stack([rr_heads(s, r["ans"]) for s, r in zip(S1, items)])
    top = {f: np.argsort(-(R[fold != f] * w[fold != f, None]).sum(0), kind="stable")[:n] for f in range(5)}
    orders["heads + iter"] = [by(combine(S1[i], top[fold[i]], "z") + combine(S2[i], top[fold[i]], "z")) for i in range(len(items))]

    sub = [i for i, r in enumerate(items) if "kl_full" in r]
    ref = {"surprise": [by(items[i]["kl_prior"][:items[i]["n_sent"]]) for i in sub], "self": [by(-np.array(items[i]["kl_full"][:items[i]["n_sent"]])) for i in sub]}

    def table(which, idx, title):
        print(f"\n{title}\n{'':26s}" + "".join(f"{NAMES[d]:>10s}" for d in NAMES) + f"{'all':>8s}   | recall@15 @25 @40 (all) | MRR   | tokens until answer: median, 75%, 90%")
        for name, o in which.items():
            its = [items[i] for i in idx]
            o = o if len(o) == len(idx) else [o[i] for i in idx]
            d = np.array([r["dataset"] for r in its])
            r10 = np.array([recall(r, x, 0.10) for r, x in zip(its, o)])
            more = [np.mean([recall(r, x, b) for r, x in zip(its, o)]) * 100 for b in BUDGETS[1:]]
            q = np.percentile([reach(r, x) for r, x in zip(its, o)], [50, 75, 90]) * 100
            print(f"{name:26s}" + "".join(f"{r10[d == k].mean()*100:10.1f}" if (d == k).any() else f"{'-':>10s}" for k in NAMES) + f"{r10.mean()*100:8.1f}   |  {more[0]:5.1f} {more[1]:5.1f} {more[2]:5.1f}      | "
                  f"{np.mean([rr(r, x) for r, x in zip(its, o)]):.3f} | {q[0]:.0f}% {q[1]:.0f}% {q[2]:.0f}%")

    table(orders, range(len(items)), "recall@10%: is the answer sentence inside the first 10% of the passage tokens that are sent?")
    if sub:
        table({**orders, **ref}, sub, f"same, on the {len(sub)} questions that also have the one-sentence test")
    base = np.array([recall(r, x, 0.10) for r, x in zip(items, orders["E1"])])
    print("\npaired with E1 at 10%:")
    for name in orders:
        if name != "E1":
            v = np.array([recall(r, x, 0.10) for r, x in zip(items, orders[name])])
            win, loss = int(((v == 1) & (base == 0)).sum()), int(((v == 0) & (base == 1)).sum())
            per = "  ".join(f"{NAMES[d]} {100*(v-base)[ds == d].mean():+.1f}" for d in NAMES if (ds == d).any())
            print(f"   {name:26s} {100*(v-base).mean():+5.1f} points, {win}:{loss}, p={binom_p(win, win+loss):.4f}   {per}")

    if a.write_heads:
        full = np.argsort(-(R * w[:, None]).sum(0), kind="stable")[:n]
        nh = items[0]["H"].shape[3]
        out = dict(query_tokens=g, contrast=contrast, norm=norm, heads=[[int(h // nh), int(h % nh)] for h in full], mrr=[round(float((R[:, h] * w).sum() / w.sum()), 3) for h in full],
                   dev_questions=len(items), cv_recall10=round(float(cv[0][0]), 4))
        json.dump(out, open(os.path.join(HERE, "runs", "loc", "heads.json"), "w"), indent=1)
        print("\nwrote runs/loc/heads.json:", out["heads"])


if __name__ == "__main__":
    main()
