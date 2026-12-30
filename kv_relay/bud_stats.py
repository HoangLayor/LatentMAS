"""BUD, test split: hypotheses H1-H3 of LOC_PREREG_VI.md (sections 6 and 8).  CPU only.
usage: python bud_stats.py [--run runs/loc/bud_test]        python bud_stats.py --simulate      (checks the H3 estimator on made-up data)
"""
import argparse, json, os, sys

import numpy as np

from loc_stats import NAMES, HERE, binom_p, folds

LV = ["X@10", "X@15", "X@25", "X@40", "full"]                # levels of the adaptive receiver
GRID = np.r_[np.arange(0.05, 0.951, 0.05), 0.975, 0.99, 0.999]


def kv(r, c):
    return (r["n_prefix"] + r["cond"][c]["tokens"]) / (r["n_prefix"] + r["db_tokens"])


def has(r, c):
    return any(r["is_ans"][i] for i in r["cond"][c]["sent"])


def mcnemar(x, y):
    """x, y: 0/1 arrays.  difference in points, wins, losses, exact two-sided p"""
    w, l = int(((x == 1) & (y == 0)).sum()), int(((x == 0) & (y == 1)).sum())
    return 100 * (x.mean() - y.mean()), w, l, binom_p(w, w + l)


# ---------------------------------------------------------------- H3
def stop(conf, tau):
    """first level whose lowest token probability is >= tau, else the last level (everything)"""
    ok = np.c_[conf >= tau, np.ones(len(conf), bool)]
    return ok.argmax(1)


def gain(EM, KV, at):
    """EM of the per-question budget, its mean KV, and EM of the fixed budget with the same mean KV (interpolated between the two nearest levels)"""
    i = np.arange(len(EM))
    k = KV[i, at].mean()
    return EM[i, at].mean(), k, np.interp(k, KV.mean(0), EM.mean(0))


def crossfit(EM, KV, conf, fold):
    """tau maximises the gain on the other four folds (ties: smallest tau)"""
    at, taus = np.zeros(len(EM), int), []
    for f in range(5):
        tr = fold != f
        g = [np.subtract(*gain(EM[tr], KV[tr], stop(conf[tr], t))[::2]) for t in GRID]
        taus.append(float(GRID[int(np.argmax(np.round(g, 9)))]))
        at[~tr] = stop(conf[~tr], taus[-1])
    return at, taus


def boot(EM, KV, at, cluster, B, seed=0):
    """percentile interval of the gain; passages are resampled, tau stays as chosen"""
    rng = np.random.default_rng(seed)
    _, c = np.unique(cluster, return_inverse=True)
    i, m = np.arange(len(EM)), c.max() + 1
    cols = np.c_[np.ones(len(EM)), EM[i, at], KV[i, at], EM, KV]
    S = np.zeros((m, cols.shape[1])); np.add.at(S, c, cols)
    out = []
    for _ in range(B):
        t = S[rng.integers(0, m, m)].sum(0); t = t / t[0]
        out.append(t[1] - np.interp(t[2], t[3 + EM.shape[1]:], t[3:3 + EM.shape[1]]))
    return np.percentile(out, [2.5, 97.5])


def simulate(runs=200, n=375):
    """confidence without information: random stopping is truly worse than a fixed budget (the EM curve is concave), so the gain is below 0, and the interval may lie
    above 0 in at most ~2.5 % of the runs.  Informative confidence: the interval should usually lie above 0"""
    rng = np.random.default_rng(1)
    for name, info in (("confidence is noise", 0.0), ("confidence knows", 1.0)):
        up, g = 0, []
        for _ in range(runs):
            u = rng.random(n)                                # how hard the question is; one level is enough for easy ones
            need = np.searchsorted([0.35, 0.42, 0.50, 0.56, 0.62], u)
            EM = (np.arange(5)[None] >= need[:, None]).astype(float)
            KV = np.clip(np.array([.25, .29, .38, .52, 1.0]) + np.c_[rng.normal(0, .05, (n, 4)), np.zeros(n)], .05, 1); KV = np.sort(KV, 1)
            conf = np.clip(rng.random((n, 4)) * (1 - 0.5 * info) + 0.5 * info * EM[:, :4], 0, 1)
            fold = rng.permutation(n) % 5
            at, _ = crossfit(EM, KV, conf, fold)
            a, _, b = gain(EM, KV, at); lo, hi = boot(EM, KV, at, np.arange(n), 300, int(rng.integers(1e9)))
            g.append(100 * (a - b)); up += lo > 0
        print(f"{name:22s} mean gain {np.mean(g):+.1f} points, H3 would be called supported in {100*up/runs:.0f}% of {runs} runs")


# ---------------------------------------------------------------- report
def auc(s, y):
    y = np.asarray(y, bool)
    if y.all() or not y.any():
        return float("nan")
    r = np.asarray(s)[:, None]
    return float(((r[y] > r[~y].T).mean() + 0.5 * (r[y] == r[~y].T).mean()))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default=os.path.join(HERE, "runs", "loc", "bud_test"))
    ap.add_argument("--simulate", action="store_true")
    ap.add_argument("--boot", type=int, default=10000)
    a = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    if a.simulate:
        return simulate()
    R = [json.loads(l) for l in open(os.path.join(a.run, "records.jsonl"), encoding="utf-8")]
    ds = np.array([r["dataset"] for r in R])
    A = np.array([any(r["is_ans"]) for r in R])
    print(f"{len(R)} questions {({NAMES[d]: int((ds == d).sum()) for d in NAMES})}, {A.sum()} with an answer sentence")

    print("\nEM (%) and KV sent (%, 24-token system prefix included)\n" + " " * 8 + "".join(f"{NAMES[d]:>18s}" for d in NAMES) + f"{'all':>18s}")
    for c in ("none", "E1@10", "X@10", "X@15", "E1@25", "X@25", "X@40", "full", "ans"):
        cells = []
        for m in [ds == d for d in NAMES] + [np.ones(len(R), bool)]:
            q = [r for r, k in zip(R, m) if k and c in r["cond"]]
            cells.append(f"{100*np.mean([r['cond'][c]['em'] for r in q]):9.1f} |{100*np.mean([kv(r, c) for r in q]):6.1f}" if q else " " * 17)
        print(f"{c:8s}" + "".join(f"{x:>18s}" for x in cells) + ("   (questions with an answer sentence only)" if c == "ans" else ""))

    def em(c, m=slice(None)):
        return np.array([r["cond"][c]["em"] for r in R])[m]

    res = {}
    print("\nH1  answer sentence kept at 10%, X against E1")
    hx, he = (np.array([float(has(r, c)) for r in R]) for c in ("X@10", "E1@10"))
    for name, m in [("all", A)] + [(NAMES[d], A & (ds == d)) for d in NAMES]:
        d, w, l, p = mcnemar(hx[m], he[m])
        print(f"    {name:9s} {100*he[m].mean():5.1f} -> {100*hx[m].mean():5.1f}   {d:+5.1f} points, {w}:{l}, p={p:.4f}")
        res.setdefault("H1", (d, p))
    print("H2  EM at 10%, X against E1")
    for name, m in [("all", np.ones(len(R), bool))] + [(NAMES[d], ds == d) for d in NAMES]:
        d, w, l, p = mcnemar(em("X@10", m), em("E1@10", m))
        print(f"    {name:9s} {100*em('E1@10', m).mean():5.1f} -> {100*em('X@10', m).mean():5.1f}   {d:+5.1f} points, {w}:{l}, p={p:.4f}")
        res.setdefault("H2", (d, p))
    p1, p2 = sorted((res["H1"][1], res["H2"][1])); adj = {p1: min(1, 2 * p1), p2: max(min(1, 2 * p1), p2)}
    for h in ("H1", "H2"):
        print(f"{h}: Holm p={adj[res[h][1]]:.4f} -> {'SUPPORTED' if res[h][0] > 0 and adj[res[h][1]] < 0.05 else 'not supported'}")

    EM = np.array([[r["cond"][c]["em"] for c in LV] for r in R]); KV = np.array([[kv(r, c) for c in LV] for r in R])
    conf = np.array([[min(r["cond"][c]["p"]) for c in LV] for r in R])
    db = np.array([r["db"] for r in R]); fold = folds(R)
    at, taus = crossfit(EM, KV, conf[:, :4], fold)
    e, k, f = gain(EM, KV, at); lo, hi = boot(EM, KV, at, db, a.boot)
    print(f"\nH3  per-question budget: EM {100*e:.1f} at {100*k:.1f}% KV; fixed budget with the same KV: {100*f:.1f}; difference {100*(e-f):+.1f} points [{100*lo:+.1f}, {100*hi:+.1f}] -> {'SUPPORTED' if lo > 0 else 'not supported'}")
    print(f"    thresholds of the five folds {[round(t, 3) for t in taus]}; stops at", {c: int((at == j).sum()) for j, c in enumerate(LV)})
    for d in NAMES:
        m = ds == d
        e1, k1, f1 = gain(EM[m], KV[m], at[m]); l1, h1 = boot(EM[m], KV[m], at[m], db[m], a.boot)
        print(f"    {NAMES[d]:9s} {100*e1:.1f} at {100*k1:.1f}% KV, fixed {100*f1:.1f}, {100*(e1-f1):+.1f} [{100*l1:+.1f}, {100*h1:+.1f}]")

    print("\nreported only, no hypothesis\n  threshold sweep (all data): tau, KV %, EM, EM of the fixed budget with the same KV")
    for t in GRID[[1, 5, 9, 11, 13, 15, 17, 18, 19, 20, 21]]:
        e1, k1, f1 = gain(EM, KV, stop(conf[:, :4], t)); print(f"    {t:5.3f}  {100*k1:5.1f}  {100*e1:5.1f}  {100*f1:5.1f}  {100*(e1-f1):+5.1f}")
    best = np.where(EM.max(1) > 0, EM.argmax(1), 0); e1, k1, f1 = gain(EM, KV, best)
    print(f"  stopping rule that sees the right answer: EM {100*e1:.1f} at {100*k1:.1f}% KV (fixed budget with the same KV: {100*f1:.1f})")
    print("  can the lowest token probability tell ...            " + "".join(f"{c:>8s}" for c in LV))
    print("     a right answer from a wrong one?   AUC           " + "".join(f"{auc(conf[:, j], EM[:, j]):8.2f}" for j in range(5)))
    print("     whether the answer sentence was sent?  AUC       " + "".join(f"{auc(conf[A, j], [has(r, c) for r, q in zip(R, A) if q]):8.2f}" for j, c in enumerate(LV[:4])))
    print("  EM when the answer sentence was sent / was not sent:")
    for c in ("E1@10", "X@10", "X@25", "X@40"):
        h = np.array([has(r, c) for r in R])
        print(f"     {c:6s} " + "   ".join(f"{n}: " + (f"{100*em(c, m & h).mean():.0f}% of {int((m & h).sum())} / " if (m & h).any() else "- / ") + (f"{100*em(c, m & ~h).mean():.0f}% of {int((m & ~h).sum())}" if (m & ~h).any() else "-") for n, m in [("all", A)] + [(NAMES[d], A & (ds == d)) for d in NAMES]))
    print("  paired EM against full KV (points, wins:losses, p):")
    for c in ("X@10", "X@15", "E1@25", "X@25", "X@40"):
        d, w, l, p = mcnemar(em(c), em("full")); print(f"     {c:6s} {d:+5.1f}, {w}:{l}, p={p:.3f}")
    d, w, l, p = mcnemar(em("X@25"), em("E1@25")); print(f"     X@25 against E1@25: {d:+.1f}, {w}:{l}, p={p:.3f}")
    dev = os.path.join(HERE, "runs", "loc", "dev", "records.jsonl")
    if os.path.exists(dev):
        seen = {json.loads(l)["db"] for l in open(dev, encoding="utf-8")}
        m = A & np.array([r["db"] not in seen for r in R]); d, w, l, p = mcnemar(hx[m], he[m])
        print(f"  H1 without passages that also occur in dev ({int((A & ~m).sum())} questions removed): {d:+.1f}, {w}:{l}, p={p:.4f}")
    win = [f"{NAMES[r['dataset']]} {r['idx']}" for r in R if r["cond"]["X@10"]["em"] > r["cond"]["E1@10"]["em"]]
    loss = [f"{NAMES[r['dataset']]} {r['idx']}" for r in R if r["cond"]["X@10"]["em"] < r["cond"]["E1@10"]["em"]]
    print("  only X right at 10%:", ", ".join(win)); print("  only E1 right at 10%:", ", ".join(loss))


if __name__ == "__main__":
    main()
