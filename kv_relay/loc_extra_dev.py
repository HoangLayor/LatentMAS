"""LOC dev, extra analysis (CPU): variants of the head score, headroom of a per-question budget, and whether the sender's own scores tell how much to send.
usage: python loc_extra_dev.py"""
import sys, os, json, numpy as np
os.chdir(os.path.dirname(os.path.abspath(__file__)))
import loc_stats as LS
sys.stdout.reconfigure(encoding="utf-8")
D = [r for r in LS.load("runs/loc/dev") if r["ans"].any()]
ds = np.array([r["dataset"] for r in D]); w = np.array([1 / (ds == d).sum() for d in ds]); fold = LS.folds(D)
F = lambda r, sent: (24 + sum(r["L"][i] for i in sent)) / (24 + r["L"].sum())
base = np.array([LS.recall(r, LS.by(LS.s_e1(r)), .1) for r in D])

def cv(group, contrast, n, norm, layers=None):
    S = [LS.head_scores(r, LS.GROUPS[group], contrast) for r in D]
    R = np.stack([LS.rr_heads(s, r["ans"]) for s, r in zip(S, D)])
    if layers is not None:
        R = R.copy(); R[:, [h for h in range(1152) if h // 32 > layers]] = -1
    out = []
    for i in range(len(D)):
        top = TOP[(group, contrast, layers, fold[i])] if (group, contrast, layers, fold[i]) in TOP else TOP.setdefault((group, contrast, layers, fold[i]), np.argsort(-(R[fold != fold[i]] * w[fold != fold[i], None]).sum(0), kind="stable"))
        out.append(LS.combine(S[i], top[:n], norm))
    return out
TOP = {}
def line(name, sc):
    o = [LS.by(s) for s in sc]
    v = np.array([LS.recall(r, x, .1) for r, x in zip(D, o)])
    win, loss = int(((v == 1) & (base == 0)).sum()), int(((v == 0) & (base == 1)).sum())
    print(f"{name:58s} " + " ".join(f"{100*v[ds==d].mean():5.1f}" for d in LS.NAMES) + f" | {100*v.mean():5.1f}  ({100*(v-base).mean():+.1f}, {win}:{loss})  @25 {100*np.mean([LS.recall(r, x, .25) for r, x in zip(D, o)]):.1f}")
    return o
print(f"{'recall@10% on dev (heads by 5-fold CV)':58s} SQuAD Hotpot MuSi |  all")
print(f"{'E1 (all heads, contrast)':58s} " + " ".join(f"{100*base[ds==d].mean():5.1f}" for d in LS.NAMES) + f" | {100*base.mean():5.1f}")
o_x = None
for name, a in [("20 heads, question tokens, contrast, z  (= X)", ("question", True, 20, "z")), ("20 heads, question tokens, NO contrast, z", ("question", False, 20, "z")), ("20 heads, question tokens, NO contrast, raw", ("question", False, 20, "raw")),
                ("20 heads, all tail tokens, NO contrast, raw", ("all", False, 20, "raw")), ("1 head,  question tokens, contrast", ("question", True, 1, "z")), ("3 heads, question tokens, contrast, z", ("question", True, 3, "z")),
                ("1152 heads, question tokens, contrast, z", ("question", True, 1152, "z")), ("20 heads from layers 0-21 only, question, contrast, z", ("question", True, 20, "z", 21))]:
    sc = cv(*a); o = line(name, sc)
    if o_x is None: o_x, s_x = o, sc
print("\nheadroom of a per-question budget (X order): KV needed until the answer sentence has arrived, system prefix included")
need = np.array([F(r, x[:1 + min(x.index(i) for i in np.flatnonzero(r["ans"]))]) for r, x in zip(D, o_x)])
for d in list(LS.NAMES) + [None]:
    m = ds == d if d else np.ones(len(D), bool)
    lv = [(np.mean([F(r, LS.kept(x, r["L"], b)) for r, x, k in zip(D, o_x, m) if k]), np.mean([LS.recall(r, x, b) for r, x, k in zip(D, o_x, m) if k])) for b in (.1, .15, .25, .4, .6, .8, 1.0)]
    print(f"   {LS.NAMES.get(d, 'all'):9s} perfect stop: 100% recall at {100*need[m].mean():.0f}% KV | fixed budgets (KV -> recall): " + "  ".join(f"{100*a:.0f}->{100*b:.0f}" for a, b in lv))
print("\nsender-side stop: send sentences until their softmax share of the X score reaches c (same mean KV as a fixed budget -> more recall?)")
K = np.array([[F(r, LS.kept(x, r["L"], b)) for b in (.02, .1, .15, .2, .25, .3, .4, .5, .6, .8, 1.0)] for r, x in zip(D, o_x)]); Q = np.array([[LS.recall(r, x, b) for b in (.02, .1, .15, .2, .25, .3, .4, .5, .6, .8, 1.0)] for r, x in zip(D, o_x)])
for T in (0.25, 0.5, 1.0):
    row = []
    for c in (.3, .5, .6, .7, .8, .9, .95):
        kv, rc = [], []
        for r, x, s in zip(D, o_x, s_x):
            p = np.exp((s - s.max()) / T); p /= p.sum(); n = int(np.searchsorted(np.cumsum(p[x]), c)) + 1
            kv.append(F(r, x[:n])); rc.append(float(r["ans"][x[:n]].any()))
        row.append(f"{100*np.mean(kv):.0f}%: {100*np.mean(rc):.0f} vs {100*np.interp(np.mean(kv), K.mean(0), Q.mean(0)):.0f}")
    print(f"   temperature {T}: KV: recall vs fixed  " + " | ".join(row))
