"""BENCH, added after the results (exploratory): MuSiQue has NO sentence labels, only supporting paragraphs and one answer per hop.
Re-scores with labels that come straight from the benchmark: HotpotQA supporting_facts; MuSiQue supporting PARAGRAPHS (reached = at least one sentence of it is kept).
Hot = 20 heads chosen from the HotpotQA finding questions only.   CPU only.   Output: runs/bench/LABEL_CHECK.txt"""
import json
import numpy as np
import bench_stats as B
from prop_h5_asym import sentence_spans
LS = B.LS
items = {i["id"]: i for i in map(json.loads, open("data/bench_test.jsonl", encoding="utf-8"))}
hd = json.load(open("runs/bench/heads.json"))
s = np.mean([LS.rr_heads(LS.head_scores(r, 1, True), np.array(r["lab"]["evidence"])) for r in B.load("find") if r["dataset"] == "hotpot"], 0)
sets = {**{m: [l * 32 + h for l, h in hd[m]] for m in "AB"}, "Hot": list(np.argsort(-s, kind="stable")[:20])}
print("Hot shares with B:", len(set(sets["Hot"]) & set(sets["B"])), "of 20 heads")


def para(r, kept):
    i = items[r["id"]]; sp = [sentence_spans(i["database"])[k] for k in r["sents"]]
    return np.mean([any(min(sp[k][1], p[1]) > max(sp[k][0], p[0]) for k in kept) for p in {tuple(f["span"]) for f in i["facts"]}])


T, V = B.load("test"), {}
ds = np.array([r["dataset"] for r in T])
for r in T:
    S = LS.head_scores(r, 1, True)
    for m, o in {"E1": LS.by(LS.s_e1(r)), **{m: LS.by(LS.combine(S, h, "z")) for m, h in sets.items()}}.items():
        for b in B.BUDGETS:
            k = set(LS.kept(o, r["L"], b))
            V.setdefault((m, b), []).append(B.cover(r, k) if r["dataset"] == "hotpot" else para(r, k))
for b in B.BUDGETS:
    for d, n in (("hotpot", "HotpotQA supporting sentences kept"), ("musique", "MuSiQue supporting paragraphs reached")):
        k = ds == d
        print(f"\nbudget {b:.0%}  {n}: E1 {100*np.mean(np.array(V['E1', b])[k]):.1f}")
        for m in sets:
            x, y = np.array(V[m, b])[k], np.array(V["E1", b])[k]
            t = B.paired(x, y, ds[k], False)
            print(f"  {m:4s}{100*x.mean():5.1f}  minus E1 {t[0]:+.1f} [{t[1][0]:+.1f}, {t[1][1]:+.1f}]  {t[2]}:{t[3]}  p={t[4]:.4f}")
