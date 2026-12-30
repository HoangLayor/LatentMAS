"""WIDE: --select chooses the 20 heads on the wide finding set (bench_find + wide_find); default = evaluate the test set.   CPU only.   Rules: WIDE_PREREG_VI.md"""
import argparse, json, os, sys
import numpy as np
import bench_stats as B
from bench_labels import labels
from prop_h5_asym import sentence_spans

LS, HERE = B.LS, B.HERE
RUN = os.path.join(HERE, "runs", "wide")
BUDGETS, DS = B.BUDGETS, B.DS
lines = lambda p: [json.loads(l) for l in open(os.path.join(HERE, p), encoding="utf-8")]


def heads(allow_missing=False):
    hd = {"LOC": lines_json("runs/loc/heads.json")["heads"], "B": lines_json("runs/bench/heads.json")["B"]}
    p = os.path.join(RUN, "heads.json")
    hd["W"] = hd["LOC"] if allow_missing and not os.path.exists(p) else json.load(open(p))["W"]
    return hd


def lines_json(p):
    return json.load(open(os.path.join(HERE, p)))


def orders(H, L, hd):
    r = dict(H=H, L=np.asarray(L, float)); S = LS.head_scores(r, 1, True)
    return {"E1": LS.by(LS.s_e1(r)), **{m: LS.by(LS.combine(S, [l * H.shape[3] + h for l, h in v], "z")) for m, v in hd.items()}}


def rows(run, data):
    """one row at a time, so that all attention never sits in RAM together"""
    items = {i["id"]: i for i in lines(data)}
    for r in lines(f"{run}/records.jsonl"):
        r["H"] = np.load(os.path.join(HERE, run, "arr", r["id"] + ".npz"))["H"]; r["L"] = np.array(r["lens"], float)
        r["item"] = items[r["id"]]; r["lab"] = labels(r["item"], r["sents"])
        yield r


def head_table(sources):
    """per dataset: matrix question x head of 1/rank of the best evidence sentence"""
    out = {d: [] for d in DS}
    for run, data in sources:
        for r in rows(run, data):
            if any(r["lab"]["evidence"]):
                out[r["dataset"]].append(LS.rr_heads(LS.head_scores(r, 1, True), np.array(r["lab"]["evidence"])))
    return {d: np.array(v) for d, v in out.items()}


mean2 = lambda T: np.mean([v.mean(0) for v in T.values()], 0)
top = lambda s: [int(h) for h in np.argsort(-s, kind="stable")[:20]]
nm = lambda h: f"L{h//32}H{h%32}"


def select():
    T = head_table([("runs/bench/find", "data/bench_find.jsonl"), ("runs/wide/find", "data/wide_find.jsonl")])
    assert all(len(v) == 500 for v in T.values()), {d: len(v) for d, v in T.items()}
    s = mean2(T); W = top(s)
    json.dump({"W": [[h // 32, h % 32] for h in W]}, open(os.path.join(RUN, "heads.json"), "w"))
    np.save(os.path.join(RUN, "head_scores_find.npy"), s)
    hd = {k: {l * 32 + h for l, h in v} for k, v in heads().items()}
    print("W, 20 heads from", {d: len(v) for d, v in T.items()}, "questions:", " ".join(f"{nm(h)}({s[h]:.3f})" for h in W))
    print("shared:", {f"{a}&{b}": len(hd[a] & hd[b]) for a, b in (("W", "B"), ("W", "LOC"), ("B", "LOC"))}, "all three:", [nm(h) for h in sorted(hd["W"] & hd["B"] & hd["LOC"])])


def para(r, kept):
    sp = [sentence_spans(r["item"]["database"])[k] for k in r["sents"]]
    return np.mean([any(min(sp[k][1], p[1]) > max(sp[k][0], p[0]) for k in kept) for p in {tuple(f["span"]) for f in r["item"]["facts"]}])


def evaluate():
    hd, V, ds, hop, RR = heads(), {}, [], [], {d: [] for d in DS}
    for r in rows("runs/wide/test", "data/wide_test.jsonl"):
        assert orders(r["H"], r["L"], hd) == r["orders"], r["id"]
        ds.append(r["dataset"]); hop.append(r["item"]["meta"]["type"][:4] if r["dataset"] == "musique" else "hotpot")
        RR[r["dataset"]].append(LS.rr_heads(LS.head_scores(r, 1, True), np.array(r["lab"]["evidence"])) if any(r["lab"]["evidence"]) else np.full(1152, np.nan))
        for c, v in r["cond"].items():
            u = set(v["sent"])
            V.setdefault(c, []).append(((r["n_prefix"] + v["tokens"]) / (r["n_prefix"] + r["db_tokens"]), B.cover(r, u), para(r, u), v["em"]))
    V = {c: np.array(v, float) for c, v in V.items()}; ds, hop = np.array(ds), np.array(hop); K = dict(kv=0, cover=1, para=2, EM=3)
    print(len(ds), "test questions", {d: int((ds == d).sum()) for d in DS})
    groups = [("both", ds != "")] + [(DS[d], ds == d) for d in DS] + [(h, hop == h) for h in ("2hop", "3hop", "4hop")]
    for g, k in groups:
        print(f"\n{g}  n={k.sum()}\n{'':8s}{'KV':>8s}{'cover':>8s}{'para':>8s}{'EM':>8s}")
        for c in V:
            print(f"{c:8s}" + "".join(f"{x:8.1f}" for x in 100 * V[c][k].mean(0)))
    pair = lambda x, y, m, k: B.paired(V[x][k, K[m]], V[y][k, K[m]], ds[k], m == "EM")
    A, Hp = ds != "", ds == "hotpot"
    H = [("H1", "B@10", "E1@10", "EM", A), ("H2", "W@10", "E1@10", "EM", A), ("H3", "B@10", "E1@10", "cover", Hp), ("H4", "W@10", "E1@10", "cover", Hp), ("H5", "W@10", "B@10", "EM", A)]
    T = [pair(x, y, m, k) for _, x, y, m, k in H]
    show = lambda t: f"{t[0]:+.1f} [{t[1][0]:+.1f}, {t[1][1]:+.1f}] {t[2]}:{t[3]} p={t[4]:.5f}"
    print("\nhypotheses (Holm over 5)")
    for (n, x, y, m, k), t, q in zip(H, T, B.holm([t[4] for t in T])):
        print(f"  {n} {x} vs {y} {m:5s} n={k.sum()} {show(t)} Holm={q:.5f} {'SUPPORTED' if q < .05 and (t[0] > 0 or n == 'H5') else 'not supported'}")
    print("\nexploratory (p not corrected)")
    for b in (10, 25):
        for x, y in (("B", "E1"), ("W", "E1"), ("LOC", "E1"), ("W", "B"), ("W", "LOC"), ("E1", "full"), ("B", "full"), ("W", "full")):
            y_ = y if y == "full" else f"{y}@{b}"
            for g, k in groups[:3]:
                ms = ["EM"] if y == "full" else ["cover", "EM"] + (["para"] if g == "MuSiQue" else [])
                print(f"  {x}@{b}-{y_:6s} {g:9s}" + " | ".join(f"{m} {show(pair(f'{x}@{b}', y_, m, k))}" for m in ms))
    s = np.mean([np.nanmean(v, 0) for v in RR.values()], 0); rank = np.empty(1152, int); rank[np.argsort(-s, kind="stable")] = np.arange(1, 1153)
    np.save(os.path.join(RUN, "head_scores_test.npy"), s)
    print("\nhow the chosen heads rank among 1152 on the new test questions (evidence label)")
    for m, v in hd.items():
        ix = [l * 32 + h for l, h in v]
        print(f"  {m:4s} in test top 20: {len(set(ix) & set(top(s)))}/20, top 50: {(rank[ix] <= 50).sum()}/20, worst rank {rank[ix].max()} | " + " ".join(f"{nm(h)}:{rank[h]}" for h in ix))
    print("  test top 20:", " ".join(nm(h) for h in top(s)))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--select", action="store_true"); a = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    select() if a.select else evaluate()
