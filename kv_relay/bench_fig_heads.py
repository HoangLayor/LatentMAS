"""Figures 7 and 8: same style as figure 3, for the heads found in BENCH.   CPU only.   writes figures/fig7_heads_evidence, fig8_heads_string (.pdf .png)"""
import json, os, sys
from collections import Counter

import numpy as np
from matplotlib.patches import Rectangle

import bench_stats as B
from make_figures import ATT, BLUE as BLUE0, INK, HERE, plt, save

RED, BLUE = "#ff2a1a", BLUE0
NOTE = ("Evidence labels used to find the heads (300 questions: 150 HotpotQA + 150 MuSiQue, equal weight)\n"
        "HotpotQA: sentences in the benchmark's supporting_facts.\n"
        "MuSiQue (no sentence labels, derived by us): sentences with the answer of a step, inside the paragraph the benchmark assigns to that step.\n"
        "Head score: 1/rank of the highest-ranked evidence sentence, averaged over questions; the top 20 of 1152 heads are kept.\n"
        "Earlier experiment: 222 other questions (SQuAD, HotpotQA, MuSiQue); a sentence was labelled when it contained the answer string.")
rows = B.load("find")
hd = json.load(open(os.path.join(HERE, "runs", "bench", "heads.json")))
for m, label, name, what in (("B", "evidence", "fig7_heads_evidence", "Mean 1/rank of the best evidence sentence"), ("A", "string", "fig8_heads_string", "Mean 1/rank of the answer sentence")):
    if sys.argv[1:] and m not in sys.argv[1:]:                # python bench_fig_heads.py B   draws figure 7 only
        continue
    s, n = B.choose(rows, label, "rr")
    s = s.reshape(36, 32)
    heads = [tuple(h) for h in hd[m]]
    assert {(int(i // 32), int(i % 32)) for i in np.argsort(-s.ravel(), kind="stable")[:20]} == set(heads)
    c = Counter(l for l, _ in heads); lo, hi = min(c), max(c); core = sum(v for l, v in c.items() if l >= 20)
    both = {tuple(h) for h in json.load(open(os.path.join(HERE, "runs", "loc", "heads.json")))["heads"]} & {tuple(h) for h in hd["B"]} if m == "B" else set()
    H = 5.25 if both else 4.1; up = H - 4.1                    # extra room for the note
    box = lambda x, y, w, h: [x, (y * 4.1 + up) / H, w, h * 4.1 / H]
    fig = plt.figure(figsize=(7.2, H))
    ax = fig.add_axes(box(.07, .11, .8, .755))
    im = ax.pcolormesh(np.arange(37) - .5, np.arange(33) - .5, s.T, cmap=ATT, edgecolors="white", linewidth=.8)
    for l, h in heads:
        ax.add_patch(Rectangle((l - .5, h - .5), 1, 1, fill=False, ec=RED if (l, h) in both else BLUE, lw=2, zorder=5 if (l, h) in both else 4))
    ax.plot([lo - .5, hi + .5], [32.15] * 2, color=BLUE, lw=2.2, clip_on=False, solid_capstyle="butt")
    ax.text((lo + hi) / 2, 32.6, f"20 selected heads in layers {lo}–{hi}, {core} of them in layers 20–24", ha="center", va="bottom", fontsize=8.5, fontweight="bold")
    l, h = heads[0]
    ax.annotate(f"L{l}H{h}: {s[l, h]:.2f}", (l + .6, h), (28.2, h), va="center", fontsize=8.5, fontweight="bold", color=INK, zorder=6,
                bbox=dict(fc="white", ec="none", pad=2), arrowprops=dict(arrowstyle="-", color=INK, lw=.8))
    ax.set(xlim=(-.5, 35.5), ylim=(-.5, 31.5), xlabel="Layer", ylabel="Head", xticks=range(0, 36, 5), yticks=range(0, 31, 5))
    [sp.set_visible(False) for sp in ax.spines.values()]
    cb = fig.colorbar(im, cax=fig.add_axes(box(.893, .11, .018, .755))); cb.outline.set_visible(False); cb.set_label(what)
    if both:
        fig.legend([Rectangle((0, 0), 1, 1, fill=False, ec=c_, lw=2) for c_ in (RED, BLUE)], [f"Also selected in the earlier experiment (Figure 3): {len(both)} heads", f"Selected only in this experiment: {20 - len(both)} heads"],
                   loc="upper left", bbox_to_anchor=(.06, (up + .12) / H), ncol=2, frameon=False, fontsize=8, handlelength=1.3, handleheight=.9)
        fig.text(.07, .035, NOTE, fontsize=7, va="bottom", linespacing=1.45)
        print("shared", sorted(both))
    save(fig, name)
    print(name, n, dict(sorted(c.items())), "best", heads[0], round(float(s[l, h]), 3), "range", s.min().round(3), s.max().round(3))
