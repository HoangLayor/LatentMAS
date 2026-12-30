"""COST tables and pre-registered tests (rules: COST_PREREG_VI.md).   CPU only.
usage: python cost_stats.py [--selftest]      reads runs/cost/{e0,e1,e3,e3_06b,e4}/records.jsonl; parts not run yet are skipped"""
import argparse, json, os, sys
from collections import defaultdict
from math import comb

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
RUN = os.path.join(HERE, "runs", "cost")
DS = {"hotpot": "HotpotQA", "musique": "MuSiQue"}
MARGIN_TIME, MARGIN_EM = 0.8, -3.0                            # H1: TTFT ratio KV/text below this; H2: EM difference above this
NETS = (1, 10, 100)                                           # Gbit/s, modelled, not measured


def rows(part):
    p = os.path.join(RUN, part, "records.jsonl")
    return [json.loads(l) for l in open(p, encoding="utf-8")] if os.path.exists(p) else []


def boot(x, ds, B=10000, seed=0):
    """95 % interval of the mean, resampling inside each dataset"""
    rng = np.random.default_rng(seed)
    parts = [x[ds == k] for k in np.unique(ds)]
    m = sum(p[rng.integers(0, len(p), (B, len(p)))].sum(1) for p in parts) / len(x)
    return np.percentile(m, [2.5, 97.5])


def binom_p(k, n):
    return 1.0 if n == 0 else min(1.0, 2 * sum(comb(n, i) for i in range(min(k, n - k) + 1)) / 2 ** n)


def ratio(a, b, ds):
    """geometric mean of the per-item ratios a/b with its 95 % interval"""
    r = np.log(a / b)
    lo, hi = boot(r, ds)
    return np.exp(r.mean()), np.exp(lo), np.exp(hi)


def diff(x, y, ds):
    d = 100 * (x - y)
    lo, hi = boot(d, ds)
    w, l = int((d > 0).sum()), int((d < 0).sum())
    return d.mean(), lo, hi, w, l, binom_p(w, w + l)


def e0():
    R = rows("e0")
    if not R:
        return
    n = 2 * len(R)
    same = sum(r[b]["mask"] == r[b]["cut"] for r in R for b in ("10", "25"))
    wide = sum(r[b]["wide_text"] == r[b]["cut_text"] for r in R for b in ("10", "25"))
    print(f"E0  cut cache vs mask, same output tokens: {same}/{n} = {100*same/n:.1f}%  ->  {'PASS' if same >= 0.98 * n else 'FAIL'}   (same text as the WIDE batch-of-8 run: {wide}/{n})")


def med(R, c, key):
    return np.array([np.median(r["cond"][c][key]) for r in R], float)


def e1():
    R = rows("e1")
    if not R:
        return
    ds = np.array([r["dataset"] for r in R])
    print(f"\nE1  {len(R)} questions, medians over questions (each question = median of its repeats)")
    print(f"{'':10s}{'tokens':>8s}{'payload':>12s}{'TTFT ms':>9s}{'cut ms':>8s}{'host ms':>8s}{'mem peak MiB':>14s}{'mem after MiB':>15s}")
    for c in R[0]["cond"]:
        kv = c.startswith("KV")
        pay = med(R, c, "payload")
        print(f"{c:10s}{np.median(med(R, c, 'tokens')):8.0f}" + (f"{np.median(pay)/2**20:8.1f} MiB" if kv else f"{np.median(pay):10.0f} B")
              + f"{1000*np.median(med(R, c, 'ttft')):9.0f}" + (f"{1000*np.median(med(R, c, 'slice')):8.1f}{1000*np.median(med(R, c, 'host')):8.1f}" if kv else f"{'-':>8s}{'-':>8s}")
              + f"{np.median(med(R, c, 'mem_peak'))/2**20:14.0f}{np.median(med(R, c, 'mem_after'))/2**20:15.0f}")
    print("\nTTFT ratio KV/text, geometric mean [95% CI]   (with cut: the sender's cutting time added to KV)")
    for b in ("10", "25", "full"):
        for t in ("TXT", "TITLE"):
            if f"{t}@{b}" not in R[0]["cond"]:
                continue
            k, x, s = med(R, f"KV@{b}", "ttft"), med(R, f"{t}@{b}", "ttft"), med(R, f"KV@{b}", "slice")
            for g, m in [("both", ds != "")] + [(DS[d], ds == d) for d in DS]:
                a, w = ratio(k[m], x[m], ds[m]), ratio((k + s)[m], x[m], ds[m])
                print(f"  KV@{b:4s} / {t}@{b:4s} {g:9s} {a[0]:.3f} [{a[1]:.3f}, {a[2]:.3f}]   with cut {w[0]:.3f} [{w[1]:.3f}, {w[2]:.3f}]   median saving {1000*np.median((x-k-s)[m]):.0f} ms")
    r = ratio(med(R, "KV@10", "ttft"), med(R, "TXT@10", "ttft"), ds)
    print(f"\n  H1  TTFT KV@10 / TXT@10 = {r[0]:.3f} [{r[1]:.3f}, {r[2]:.3f}], needed: upper bound < {MARGIN_TIME}  ->  {'SUPPORTED' if r[2] < MARGIN_TIME else 'not supported'}")
    full_mem = np.array([r["reserved"] > 3.8 * 2 ** 30 for r in R])
    if full_mem.any():
        m = ~full_mem
        q = ratio(med(R, "KV@10", "ttft")[m], med(R, "TXT@10", "ttft")[m], ds[m])
        print(f"  H1 without the {int(full_mem.sum())} questions above 3.8 GiB reserved: {q[0]:.3f} [{q[1]:.3f}, {q[2]:.3f}]")
    print("\nbreak-even bandwidth (KV wins only on a faster link) and modelled end-to-end time = cut + transfer + TTFT")
    for b in ("10", "25", "full"):
        k, x, s = med(R, f"KV@{b}", "ttft"), med(R, f"TXT@{b}", "ttft"), med(R, f"KV@{b}", "slice")
        P, T = med(R, f"KV@{b}", "payload"), med(R, f"TXT@{b}", "payload")
        save = x - k - s
        ok = save > 0
        bw = np.median(8 * (P - T)[ok] / save[ok]) / 1e9 if ok.any() else float("nan")
        line = f"  @{b:4s} break-even {bw:8.2f} Gbit/s (questions with no saving at all: {int((~ok).sum())}/{len(R)})"
        for g in NETS:
            tk, tx = k + s + 8 * P / (g * 1e9), x + 8 * T / (g * 1e9)
            line += f" | {g} Gbit/s: KV {1000*np.median(tk):.0f} ms, text {1000*np.median(tx):.0f} ms, KV faster on {100*np.mean(tk < tx):.0f}%"
        print(line)
    k, x, s, h = med(R, "KV@10", "ttft"), med(R, "TXT@10", "ttft"), med(R, "KV@10", "slice"), med(R, "KV@10", "host")
    print(f"  through host RAM @10: KV {1000*np.median(k+s+h):.0f} ms, text {1000*np.median(x):.0f} ms, KV faster on {100*np.mean(k+s+h < x):.0f}%")
    res = max(r["reserved"] for r in R) / 2 ** 30
    clocks = np.array([float(r["gpu"].split(",")[0]) for r in R])
    print(f"  checks: largest reserved GPU memory {res:.2f} GiB; SM clock at the end of items {clocks.min():.0f}-{clocks.max():.0f} MHz (median {np.median(clocks):.0f})")


def e3(part, label):
    R = rows(part)
    if not R:
        return
    print(f"\nE3  length sweep, {label} (median of 5 documents per length)")
    print(f"{'db tokens':>10s}{'payload MiB':>13s}{'TTFT text':>11s}{'TTFT KV':>9s}{'cut':>7s}{'saving ms':>11s}{'break-even Gbit/s':>19s}{'host KV ms':>12s}{'reserved GiB':>14s}")
    for n in sorted({r["n"] for r in R}):
        g = [r for r in R if r["n"] == n]
        k, x, s, h = med(g, "KV@full", "ttft"), med(g, "TXT@full", "ttft"), med(g, "KV@full", "slice"), med(g, "KV@full", "host")
        P = med(g, "KV@full", "payload")
        save = np.median(x - k - s)
        mem = max(r["reserved"] for r in g) / 2 ** 30
        bw = 8 * np.median(P) / save / 1e9 if save > 0 else float("nan")
        print(f"{n:10d}{np.median(P)/2**20:13.1f}{1000*np.median(x):11.0f}{1000*np.median(k):9.0f}{1000*np.median(s):7.1f}{1000*save:11.0f}{bw:19.2f}{1000*np.median(k+s+h):12.0f}{mem:14.2f}" + ("  <- spilled, not usable" if mem > 3.8 else ""))


def e4():
    R = rows("e4")
    if not R:
        return
    got = defaultdict(dict)
    for r in R:
        for c in r["conds"]:
            got[r["id"]][c] = r
    wide = {r["id"]: r for r in (json.loads(l) for l in open(os.path.join(HERE, "runs", "wide", "test", "records.jsonl"), encoding="utf-8"))}
    conds = [f"{k}@{b}" for b in ("10", "25") for k in ("KV", "TXT", "TITLE")] + ["KV@full", "TXT@full"]
    full = [i for i in wide if len(got[i]) == len(conds)]
    if len(full) < len(wide):
        print(f"\nE4 is not finished: {len(full)}/{len(wide)} questions have all conditions; no test is run")
        return
    R = [dict(id=i, dataset=wide[i]["dataset"], cond=got[i]) for i in full]
    ds = np.array([r["dataset"] for r in R])
    V = {c: np.array([r["cond"][c]["em"] for r in R], float) for c in conds}
    print(f"\nE4  EM on {len(R)} questions")
    for c, key in (("KV@10", "B@10"), ("KV@25", "B@25"), ("KV@full", "full")):
        same = sum(r["cond"][c]["output"] == wide[r["id"]]["cond"][key]["output"] for r in R)
        print(f"  {c}: same text as the WIDE run (mask, batch 8) {same}/{len(R)}; WIDE EM {100*np.mean([wide[r['id']]['cond'][key]['em'] for r in R]):.1f}")
    print(f"{'':10s}{'KV/prompt tokens':>18s}{'payload':>12s}{'EM both':>9s}{'HotpotQA':>10s}{'MuSiQue':>9s}")
    for c, v in V.items():
        pay = np.median([r["cond"][c]["payload"] for r in R])
        print(f"{c:10s}{np.median([r['cond'][c]['tokens'] for r in R]):18.0f}" + (f"{pay/2**20:8.1f} MiB" if c.startswith("KV") else f"{pay:10.0f} B")
              + f"{100*v.mean():9.1f}" + "".join(f"{100*v[ds==d].mean():{w}.1f}" for d, w in (("hotpot", 10), ("musique", 9))))
    print("\nEM difference in points [95% CI], wins:losses, McNemar p (not corrected)")
    for x, y in [(f"KV@{b}", f"{t}@{b}") for b in ("10", "25", "full") for t in ("TITLE", "TXT") if f"{t}@{b}" in V] + [(f"TITLE@{b}", f"TXT@{b}") for b in ("10", "25")] + [("TXT@10", "TXT@full"), ("KV@10", "KV@full")]:
        for g, m in [("both", ds != "")] + [(DS[d], ds == d) for d in DS]:
            d = diff(V[x][m], V[y][m], ds[m])
            print(f"  {x:9s} - {y:9s} {g:9s} {d[0]:+5.1f} [{d[1]:+.1f}, {d[2]:+.1f}]  {d[3]}:{d[4]}  p={d[5]:.5f}")
    d = diff(V["KV@10"], V["TITLE@10"], ds)
    h2 = d[1] > MARGIN_EM
    print(f"\n  H2  EM KV@10 - TITLE@10 = {d[0]:+.1f} [{d[1]:+.1f}, {d[2]:+.1f}], needed: lower bound > {MARGIN_EM}  ->  {'SUPPORTED' if h2 else 'not supported'}")
    print("  H3  " + (f"KV@10 higher than TITLE@10: p={d[5]:.5f}  ->  {'SUPPORTED' if d[5] < .05 and d[0] > 0 else 'not supported'}" if h2 else "not tested, because H2 is not supported"))


def selftest():
    rng = np.random.default_rng(1)
    ds = np.array(["hotpot"] * 100 + ["musique"] * 100)
    x = rng.lognormal(0, .2, 200)
    r = ratio(.5 * x * rng.lognormal(0, .05, 200), x, ds)
    assert r[1] < .5 < r[2] and r[2] < MARGIN_TIME, r
    hit = 0
    for i in range(300):
        lo, hi = boot(rng.normal(0, 1, 200), ds, 1000, i)
        hit += lo <= 0 <= hi
    assert .91 < hit / 300 < .98, hit / 300                  # the interval covers the truth about 95 % of the time
    d = diff(np.r_[np.ones(10), np.zeros(190)], np.zeros(200), ds)
    assert abs(d[0] - 5) < 1e-9 and d[3:5] == (10, 0) and d[5] < .01
    print("selftest passed; interval coverage", hit / 300)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--selftest", action="store_true"); a = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    if a.selftest:
        selftest()
    else:
        e0(); e1(); e3("e3", "Qwen3-4B nf4"); e3("e3_06b", "Qwen3-0.6B bf16"); e4()
