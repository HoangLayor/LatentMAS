"""BENCH: choose heads on the finding set (--select), evaluate on the test set (default), check the code on made-up data (--selftest).   CPU only.   Rules: BENCH_PREREG_VI.md"""
import argparse, json, os, sys

import numpy as np

import loc_stats as LS

HERE = LS.HERE
RUN = os.path.join(HERE, "runs", "bench")
BUDGETS = (0.10, 0.25)
N_HEADS = 20                                                 # fixed by LOC, not tuned again
DS = {"hotpot": "HotpotQA", "musique": "MuSiQue"}


# ---------------------------------------------------------------- scores
def orders(H, L, hd):
    """H [neutral|question][group][layer][head][sentence]"""
    r = dict(H=H, L=np.asarray(L, float))
    S = LS.head_scores(r, 1, True)                           # question tokens only, neutral subtracted, per token
    out = {"E1": LS.by(LS.s_e1(r))}
    for m, heads in hd.items():
        out[m] = LS.by(LS.combine(S, [l * H.shape[3] + h for l, h in heads], "z"))
    out["ALL"] = LS.by(LS.combine(S, np.arange(len(S)), "z"))
    return out


def ap_heads(S, pos):
    """average precision of the positive sentences, for every head (= reciprocal rank when there is one positive)"""
    o = np.argsort(-S, 1, kind="stable")
    hit = np.asarray(pos, bool)[o]
    return (np.cumsum(hit, 1) / np.arange(1, S.shape[1] + 1) * hit).sum(1) / hit.sum(1)


def load(split):
    from bench_labels import labels
    items = {i["id"]: i for i in map(json.loads, open(os.path.join(HERE, "data", f"bench_{split}.jsonl"), encoding="utf-8"))}
    out = []
    for l in open(os.path.join(RUN, split, "records.jsonl"), encoding="utf-8"):
        r = json.loads(l)
        r["H"] = np.load(os.path.join(RUN, split, "arr", r["id"] + ".npz"))["H"]
        r["L"] = np.array(r["lens"], float)
        r["lab"] = labels(items[r["id"]], r["sents"])
        out.append(r)
    return out


def choose(rows, label, rule):
    """mean score of every head over the questions that have the label; both datasets weigh the same"""
    f = LS.rr_heads if rule == "rr" else ap_heads
    per = {d: [f(LS.head_scores(r, 1, True), np.array(r["lab"][label])) for r in rows if r["dataset"] == d and any(r["lab"][label])] for d in DS}
    score = np.mean([np.mean(v, 0) for v in per.values()], 0)
    return score, {d: len(v) for d, v in per.items()}


def select():
    rows = load("find")
    assert len(rows) == 300, len(rows)
    nh = rows[0]["H"].shape[3]
    hd, info = {}, {}
    for m, label, rule in (("A", "string", "rr"), ("B", "evidence", "rr"), ("C", "evidence", "ap")):
        s, n = choose(rows, label, rule)
        top = np.argsort(-s, kind="stable")[:N_HEADS]
        hd[m] = [[int(h // nh), int(h % nh)] for h in top]
        info[m] = dict(label=label, rule=rule, questions=n, score_first=round(float(s[top[0]]), 3), score_last=round(float(s[top[-1]]), 3), median_all_heads=round(float(np.median(s)), 3))
    json.dump(hd, open(os.path.join(RUN, "heads.json"), "w"))
    old = [tuple(h) for h in json.load(open(os.path.join(HERE, "runs", "loc", "heads.json")))["heads"]]
    S = {m: {tuple(h) for h in v} for m, v in hd.items()}; S["LOC"] = set(old)
    print("heads chosen on 300 finding questions"); [print(m, info[m], "\n   ", " ".join(f"L{l}H{h}" for l, h in hd[m])) for m in hd]
    print("shared heads:", {f"{a}&{b}": len(S[a] & S[b]) for a in S for b in S if a < b})


# ---------------------------------------------------------------- metrics
def cover(r, sent):
    return np.mean([any(i in sent for i in f) for f in r["lab"]["facts"]])


def all_facts(r, sent):
    return float(all(any(i in sent for i in f) for f in r["lab"]["facts"]))


def hit(r, sent, label):
    p = r["lab"][label]
    return float(any(p[i] for i in sent)) if any(p) else np.nan


def flip_p(d, B=100000, seed=0):
    d = d[d != 0]
    if not len(d):
        return 1.0
    rng = np.random.default_rng(seed)
    s = np.concatenate([(rng.integers(0, 2, (B // 10, len(d))) * 2 - 1) @ d for _ in range(10)])
    return (1 + (np.abs(s) >= abs(d.sum()) - 1e-9).sum()) / (B + 1)


def ci(d, ds, B=10000, seed=0):
    rng = np.random.default_rng(seed)
    parts = [d[ds == k] for k in np.unique(ds)]
    m = sum(p[rng.integers(0, len(p), (B, len(p)))].sum(1) for p in parts) / len(d)
    return np.percentile(m, [2.5, 97.5]) * 100


def paired(x, y, ds, exact):
    ok = ~np.isnan(x) & ~np.isnan(y)
    d = x[ok] - y[ok]
    w, l = int((d > 0).sum()), int((d < 0).sum())
    return 100 * d.mean(), ci(d, ds[ok]), w, l, LS.binom_p(w, w + l) if exact else flip_p(d)


def holm(p):
    o, out, m = np.argsort(p), [0.0] * len(p), 0.0
    for k, i in enumerate(o):
        m = max(m, min(1.0, (len(p) - k) * p[i])); out[i] = m
    return out


def evaluate():
    rows, hd = load("test"), json.load(open(os.path.join(RUN, "heads.json")))
    ds = np.array([r["dataset"] for r in rows])
    print(f"{len(rows)} test questions", {DS[d]: int((ds == d).sum()) for d in DS}, "| with string label", sum(any(r["lab"]["string"]) for r in rows), "| verified", sum(any(r["lab"]["verified"]) for r in rows))
    for r in rows:                                           # the logged order must equal the order recomputed from the saved attention
        assert orders(r["H"], r["L"], hd) == r["orders"], r["id"]
    conds = list(rows[0]["cond"])
    V = {}
    for c in conds:
        s = [set(r["cond"][c]["sent"]) for r in rows]
        V[c] = dict(kv=np.array([(r["n_prefix"] + r["cond"][c]["tokens"]) / (r["n_prefix"] + r["db_tokens"]) for r in rows]), EM=np.array([r["cond"][c]["em"] for r in rows]),
                    cover=np.array([cover(r, x) for r, x in zip(rows, s)]), all=np.array([all_facts(r, x) for r, x in zip(rows, s)]),
                    verified=np.array([hit(r, x, "verified") for r, x in zip(rows, s)]), string=np.array([hit(r, x, "string") for r, x in zip(rows, s)]))
    names = ("kv", "cover", "all", "verified", "string", "EM")
    for d in [None, *DS]:
        k = np.ones(len(rows), bool) if d is None else ds == d
        print(f"\n{'ALL' if d is None else DS[d]} (%)\n{'':8s}" + "".join(f"{n:>10s}" for n in names))
        for c in conds:
            print(f"{c:8s}" + "".join(f"{100*np.nanmean(V[c][n][k]):10.1f}" for n in names))
    H = [("H1a", "A@10", "E1@10", "cover"), ("H1b", "B@10", "E1@10", "cover"), ("H2", "B@10", "A@10", "cover"), ("H3a", "A@10", "E1@10", "EM"), ("H3b", "B@10", "E1@10", "EM")]
    T = [paired(V[x][m], V[y][m], ds, m == "EM") for _, x, y, m in H]
    print("\nhypotheses (Holm over 5)")
    for (n, x, y, m), t, q in zip(H, T, holm([t[4] for t in T])):
        good = q < .05 and (t[0] > 0 or n == "H2")
        print(f"  {n:4s} {x} vs {y} {m:6s} {t[0]:+.1f} [{t[1][0]:+.1f}, {t[1][1]:+.1f}]  {t[2]}:{t[3]}  p={t[4]:.4f}  Holm={q:.4f}  {'SUPPORTED' if good else 'not supported'}")
    print("\nreported only: difference, 95% interval, wins:losses, p (not corrected)")
    for x, y in [("A@10", "E1@10"), ("B@10", "E1@10"), ("C@10", "E1@10"), ("ALL@10", "E1@10"), ("A@10", "ALL@10"), ("B@10", "ALL@10"), ("C@10", "ALL@10"), ("B@10", "A@10"), ("C@10", "A@10"), ("C@10", "B@10"),
                 ("A@25", "E1@25"), ("B@25", "E1@25"), ("C@25", "E1@25"), ("A@25", "ALL@25"), ("B@25", "ALL@25"), ("B@25", "A@25"), ("C@25", "A@25"), *[(f"{m}@{b}", "full") for b in (10, 25) for m in ("E1", "A", "B", "C")], ("gold", "full")]:
        for k_name, k in [("all", np.ones(len(rows), bool))] + [(DS[d], ds == d) for d in DS]:
            out = []
            for m in ("cover", "verified", "EM"):
                if y == "full" and m != "EM":
                    continue
                t = paired(V[x][m][k], V[y][m][k], ds[k], m != "cover")
                out.append(f"{m} {t[0]:+5.1f} [{t[1][0]:+.1f},{t[1][1]:+.1f}] {t[2]}:{t[3]} p={t[4]:.3f}")
            print(f"  {x+' - '+y:16s} {k_name:9s}" + "  | ".join(out))
    print("\nEM by evidence kept (all / part / none of the benchmark evidence)")
    for c in ("E1@10", "A@10", "B@10", "C@10", "E1@25", "A@25", "B@25", "C@25"):
        g = [V[c]["cover"] == 1, (V[c]["cover"] > 0) & (V[c]["cover"] < 1), V[c]["cover"] == 0]
        print(f"  {c:6s}" + "   ".join(f"{100*V[c]['EM'][k].mean() if k.any() else float('nan'):5.1f}% of {k.sum():3d}" for k in g))
    # ---- score variants without a receiver run
    nh, rng = rows[0]["H"].shape[3], np.random.default_rng(0)
    S = [LS.head_scores(r, 1, True) for r in rows]
    test = lambda heads: [np.mean([[cover(r, LS.kept(LS.by(LS.combine(s, heads, "z")), r["L"], b)), hit(r, LS.kept(LS.by(LS.combine(s, heads, "z")), r["L"], b), "verified")] for r, s in zip(rows, S)] , 0)[0] * 100 for b in BUDGETS]
    print("\nother head sets, evidence coverage % at 10 / 25 %")
    find = load("find")
    sAp, _ = choose(find, "string", "ap")
    old = json.load(open(os.path.join(HERE, "runs", "loc", "heads.json")))["heads"]
    for n, heads in (("LOC heads (earlier study)", [l * nh + h for l, h in old]), ("L21H11 alone", [21 * nh + 11]), ("string label, AP rule", list(np.argsort(-sAp, kind="stable")[:N_HEADS]))):
        print(f"  {n:28s}" + " / ".join(f"{v:.1f}" for v in test(heads)))
    rnd = np.array([test(rng.choice(len(S[0]), N_HEADS, replace=False)) for _ in range(30)])
    print(f"  20 random heads (30 draws)  {rnd[:,0].mean():.1f} (best {rnd[:,0].max():.1f}) / {rnd[:,1].mean():.1f} (best {rnd[:,1].max():.1f})")


def selftest():
    S = np.array([[.9, .1, .5, .3], [.1, .9, .5, .3]]); pos = [True, False, False, True]
    assert np.allclose(ap_heads(S, pos), [(1 + 2 / 3) / 2, (1 / 3 + 2 / 4) / 2]) and np.allclose(LS.rr_heads(S, np.array(pos)), [1, 1 / 3])
    one = [False, False, True, False]
    assert np.allclose(ap_heads(S, one), LS.rr_heads(S, np.array(one)))
    assert np.allclose(holm([.01, .04, .03]), [.03, .06, .06])
    rng = np.random.default_rng(1)
    p = np.array([flip_p(rng.choice([-1, 0, 0, 1], 200) / 2, 2000, i) for i in range(400)])
    assert .02 < (p < .05).mean() < .09, (p < .05).mean()    # right error rate when nothing differs
    r = dict(lab=dict(facts=[[0], [2, 3]], string=[0, 0, 1, 0]))
    assert cover(r, {3}) == .5 and all_facts(r, {0, 2}) == 1 and hit(r, {2}, "string") == 1
    print("selftest passed; false-positive rate", (p < .05).mean())


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--select", action="store_true"); ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    selftest() if a.selftest else select() if a.select else evaluate()
