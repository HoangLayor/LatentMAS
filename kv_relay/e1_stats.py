"""Tables and verdicts for E1 with the thresholds of E1_PREREG_VI.md.  Reads <root>/records.jsonl, writes <root>/E1_RESULTS_VI.md.
usage:  python e1_stats.py [--root runs/e1/main]
"""
import argparse, json, os, sys
from collections import defaultdict
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from followup_analysis import lenient      # noqa: E402  (soft match used by the earlier follow-up study; exploratory only)
MARGIN = 0.05
ORDER = ["C", "A", "db100", "tok_attn", "tok_cattn", "kv_attn", "kv_cattn", "kv_lex", "kv_comb", "kv_ans",
         "txt_attn", "txt_cattn", "txt_lex", "txt_comb", "txt_ans", "re_lex", "re_ans", "re_all"]
TESTS = [("U  đơn vị", "kv_attn", "tok_attn"), ("S1 cách chấm", "kv_attn", "kv_lex"), ("S2 trừ trung tính", "kv_cattn", "kv_attn"),
         ("X  ngữ cảnh", "kv_lex", "re_lex"), ("T  dạng gửi", "kv_lex", "txt_lex")]


def binom_two_sided(k, n):
    from math import comb
    if n == 0:
        return 1.0
    return min(1.0, 2 * sum(comb(n, i) for i in range(0, k + 1)) / 2 ** n)


def holm(p):
    idx = sorted(range(len(p)), key=lambda i: p[i])
    adj, run = [0.0] * len(p), 0.0
    for r, i in enumerate(idx):
        run = max(run, min(1.0, (len(p) - r) * p[i]))
        adj[i] = run
    return adj


def cluster_boot(diff, cluster, level, B=10000, seed=0):
    """percentile interval of the mean paired difference, resampling whole database passages"""
    sums, cnts = defaultdict(float), defaultdict(int)
    for d, c in zip(diff, cluster):
        sums[c] += d
        cnts[c] += 1
    keys = list(sums)
    s, n = np.array([sums[k] for k in keys]), np.array([cnts[k] for k in keys])
    pick = np.random.default_rng(seed).integers(0, len(keys), size=(B, len(keys)))
    boot = s[pick].sum(1) / n[pick].sum(1)
    return float(np.quantile(boot, (1 - level) / 2)), float(np.quantile(boot, 1 - (1 - level) / 2))


def table(head, rows):
    return "\n".join(["| " + " | ".join(head) + " |", "|" + "|".join("---" for _ in head) + "|"]
                     + ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]) + "\n"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=os.path.join(HERE, "runs", "e1", "main"))
    a = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    rows = [json.loads(l) for l in open(os.path.join(a.root, "records.jsonl"), encoding="utf-8") if l.strip()]
    out = ["# Kết quả E1 (tự sinh bởi `e1_stats.py`; ngưỡng theo `E1_PREREG_VI.md`)\n"]
    results = []
    for ds in sorted({r["dataset"] for r in rows}):
        by = defaultdict(dict)
        for r in rows:
            if r["dataset"] == ds:
                by[r["setting"]][r["idx"]] = r
        t = []
        for s in [o for o in ORDER if o in by]:
            v = list(by[s].values())
            drift = [x["drift"] for x in v if "drift" in x]
            t.append([s, len(v), f"{100*np.mean([x['em'] for x in v]):.1f}%", f"{100*np.mean([lenient(x['pred'], x['gold']) for x in v]):.1f}%", f"{np.mean([x['f1'] for x in v]):.2f}",
                      f"{100*np.mean([x['inc'] for x in v]):.1f}%", f"{np.mean([x['kept_db']/x['db_tokens'] for x in v]):.0%}",
                      f"{np.mean(drift):.3f}" if drift else "—"])
        out += [f"## {ds}\n", table(["điều kiện", "n", "EM", "khớp mềm (thăm dò)", "F1", "chứa đáp án", "token database giữ", "độ lệch V"], t)]
        for name, x, y in TESTS:
            if x not in by or y not in by:
                continue
            ids = sorted(set(by[x]) & set(by[y]))
            ex = [by[x][i]["em"] for i in ids]
            ey = [by[y][i]["em"] for i in ids]
            diff = [p - q for p, q in zip(ex, ey)]
            cl = [by[x][i]["db"] for i in ids]
            win, lose = sum(d > 0 for d in diff), sum(d < 0 for d in diff)
            results.append(dict(ds=ds, name=name, x=x, y=y, n=len(ids), diff=float(np.mean(diff)), win=win, lose=lose,
                                p=binom_two_sided(min(win, lose), win + lose), ci95=cluster_boot(diff, cl, 0.95), ci90=cluster_boot(diff, cl, 0.90)))
    # exploratory: X can only show up when something dropped precedes something kept (causal attention), i.e. when V actually moved
    for ds in sorted({r["dataset"] for r in rows}):
        kv = {r["idx"]: r for r in rows if r["dataset"] == ds and r["setting"] == "kv_lex"}
        re_ = {r["idx"]: r for r in rows if r["dataset"] == ds and r["setting"] == "re_lex"}
        ids = [i for i in sorted(set(kv) & set(re_)) if re_[i]["drift"] > 1e-4]
        if ids:
            d = [kv[i]["em"] - re_[i]["em"] for i in ids]
            out.append(f"**Thăm dò, {ds}:** X trên {len(ids)}/{len(set(kv) & set(re_))} mẫu có phần bị bỏ đứng trước phần được giữ: "
                       f"hiệu {100*np.mean(d):+.1f} điểm, {sum(v > 0 for v in d)}:{sum(v < 0 for v in d)}.\n")
    if results:
        for r, adj in zip(results, holm([r["p"] for r in results])):
            r["holm"] = adj
        t = []
        for r in results:
            if r["n"] < 200:                       # safeguard for a partial run: no verdict
                verdict = "chưa đủ mẫu (chạy chưa xong)"
            elif r["holm"] < 0.05:
                verdict = f"`{r['x']}` hơn" if r["diff"] > 0 else f"`{r['y']}` hơn"
            elif r["name"].startswith("T") and r["ci90"][0] >= -MARGIN and r["ci90"][1] <= MARGIN:
                verdict = f"tương đương (±{MARGIN*100:.0f} điểm)"
            else:
                verdict = "chưa kết luận được"
            t.append([r["ds"], r["name"], f"{r['x']} − {r['y']}", r["n"], f"{100*r['diff']:+.1f}", f"[{100*r['ci95'][0]:+.1f}, {100*r['ci95'][1]:+.1f}]",
                      f"{r['win']}:{r['lose']}", f"{r['p']:.4f}", f"{r['holm']:.4f}", verdict])
        out += ["## Kiểm định xác nhận (Holm trên toàn bộ)\n",
                table(["bộ", "giả thuyết", "so sánh", "n", "hiệu (điểm)", "CI 95% (theo đoạn)", "thắng:thua", "p", "p Holm", "kết luận"], t)]
    text = "\n".join(out)
    dest = os.path.join(a.root, "E1_RESULTS_VI.md")
    open(dest, "w", encoding="utf-8").write(text)
    print(text)
    print(f"[written] {dest}")


if __name__ == "__main__":
    main()
