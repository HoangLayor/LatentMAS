"""Section 9 of LOC_PREREG_VI.md: simpler versions of the head score, heads taken from ALL dev questions, recall measured on the test questions.  CPU only.
usage: python bud_extra.py [--run runs/loc/bud_test]"""
import argparse, os, sys

import numpy as np

import loc_stats as LS

VARIANTS = {"X: 20 heads, contrast (= heads.json)": ("question", True, 20, "z", 35), "20 heads, NO neutral question": ("all", False, 20, "raw", 35),
            "3 heads, contrast": ("question", True, 3, "z", 35), "1 head, contrast": ("question", True, 1, "z", 35), "20 heads from layers 0-21, contrast": ("question", True, 20, "z", 21)}


def pick(dev, group, contrast, n, layers):
    ds = np.array([r["dataset"] for r in dev]); w = np.array([1.0 / (ds == d).sum() for d in ds])
    R = np.stack([LS.rr_heads(LS.head_scores(r, LS.GROUPS[group], contrast), r["ans"]) for r in dev])
    R[:, [h for h in range(R.shape[1]) if h // 32 > layers]] = -1
    return np.argsort(-(R * w[:, None]).sum(0), kind="stable")[:n]


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--run", default=os.path.join(LS.HERE, "runs", "loc", "bud_test")); a = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    dev, test = ([r for r in LS.load(p) if r["ans"].any()] for p in (os.path.join(LS.HERE, "runs", "loc", "dev"), a.run))
    ds = np.array([r["dataset"] for r in test])
    orders = {"E1: 1152 heads, contrast": [LS.by(LS.s_e1(r)) for r in test], "lex": [LS.by(r["lex"]) for r in test]}
    for name, (g, c, n, norm, layers) in VARIANTS.items():
        top = pick(dev, g, c, n, layers)
        orders[name] = [LS.by(LS.combine(LS.head_scores(r, LS.GROUPS[g], c), top, norm)) for r in test]
    ref = {b: np.array([LS.recall(r, x, b) for r, x in zip(test, orders["E1: 1152 heads, contrast"])]) for b in LS.BUDGETS}
    print(f"{len(test)} test questions with an answer sentence\nrecall@10%{'':32s}" + "".join(f"{LS.NAMES[d]:>10s}" for d in LS.NAMES if (ds == d).any()) + "     all | @15  @25  @40 | against E1 at 10%")
    for name, o in orders.items():
        v = {b: np.array([LS.recall(r, x, b) for r, x in zip(test, o)]) for b in LS.BUDGETS}
        win, loss = int((v[.1] > ref[.1]).sum()), int((v[.1] < ref[.1]).sum())
        print(f"{name:42s}" + "".join(f"{100*v[.1][ds == d].mean():10.1f}" for d in LS.NAMES if (ds == d).any()) + f"{100*v[.1].mean():8.1f} | " + " ".join(f"{100*v[b].mean():4.1f}" for b in LS.BUDGETS[1:]) +
              f" | {100*(v[.1]-ref[.1]).mean():+5.1f}, {win}:{loss}, p={LS.binom_p(win, win+loss):.4f}")
    o = orders["X: 20 heads, contrast (= heads.json)"]
    F = lambda r, s: (r["n_prefix"] + sum(r["L"][i] for i in s)) / (r["n_prefix"] + r["L"].sum())
    need = np.array([F(r, x[:1 + min(x.index(i) for i in np.flatnonzero(r["ans"]))]) for r, x in zip(test, o)])
    print(f"KV needed until the answer sentence has arrived (X order): mean {100*need.mean():.0f}%, median {100*np.median(need):.0f}%, 90% of the questions within {100*np.percentile(need, 90):.0f}%")
    for b in LS.BUDGETS:
        print(f"   fixed {int(round(100*b))}% budget: sends {100*np.mean([F(r, LS.kept(x, r['L'], b)) for r, x in zip(test, o)]):.0f}% KV, answer sentence included in {100*np.mean([LS.recall(r, x, b) for r, x in zip(test, o)]):.0f}%")


if __name__ == "__main__":
    main()
