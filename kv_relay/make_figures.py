"""Six figures for the sentence-selection method (CPU only).  Every number is read from runs/loc and checked against the write-up.
usage: python make_figures.py [1 4 ...]        writes figures/fig1..fig6 (or only the given ones) as .pdf and .png
Sentences are numbered from 1 here (S5 = sentence index 4 in the logs)."""
import json, os, sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap, Normalize
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle

import loc_stats as LS

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "figures")
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"        # 20 heads (ours) | all 1152 heads | answer sentence
INK, INK2, GRID = "#191919", "#666666", "#e4e4e4"
KV, INSTR, HID, PREFIX = "#b4b4b4", "#d6d6d6", "#efefef", "#4a4a4a"
ATT = LinearSegmentedColormap.from_list("att", ["#fbf1f5", "#eeb3cb", "#d3699a", "#b0316e", "#6d1240"])
ATT1 = "#b0316e"                                            # attention
plt.rcParams.update({"font.family": "Arial", "font.size": 8, "pdf.fonttype": 42, "ps.fonttype": 42, "axes.edgecolor": "#bdbdbd", "axes.linewidth": .7,
                     "axes.spines.top": False, "axes.spines.right": False, "xtick.color": INK2, "ytick.color": INK2, "text.color": INK, "axes.labelcolor": INK2,
                     "xtick.major.size": 0, "ytick.major.size": 0, "axes.titlesize": 8.5, "axes.titleweight": "bold", "axes.titlelocation": "left", "axes.axisbelow": True})


def save(fig, name):
    for e in ("pdf", "png"):
        fig.savefig(os.path.join(OUT, f"{name}.{e}"), dpi=300, facecolor="white")
    plt.close(fig)


def near(x, y, tol=.006):
    assert abs(x - y) <= tol, (x, y)


# ------------------------------------------------------------------ data
HD = json.load(open(os.path.join(HERE, "runs", "loc", "heads.json")))
TEST = LS.load(os.path.join(HERE, "runs", "loc", "bud_test"))
DEV = [r for r in LS.load(os.path.join(HERE, "runs", "loc", "dev")) if r["ans"].any()]
NH = TEST[0]["H"].shape[3]
HEADS = [l * NH + h for l, h in HD["heads"]]
EX = next(r for r in TEST if r["dataset"] == "hotpot_n512" and r["idx"] == 400)
PRE, INS = 24, 41
LEN = EX["L"].astype(int)
START = PRE + INS + np.concatenate([[0], np.cumsum(LEN)[:-1]])
TOTAL = PRE + INS + LEN.sum()
Q = EX["H"][1, 1].reshape(-1, len(LEN)) / EX["L"] * 1e4      # question tokens only, per passage token
N = EX["H"][0, 1].reshape(-1, len(LEN)) / EX["L"] * 1e4
FINAL = LS.combine(LS.head_scores(EX, 1, True), HEADS, "z")
K = 21 * NH + 11
S5, S11, S17 = 4, 10, 16
assert TOTAL == 621 and EX["cond"]["X@10"]["sent"] == [S5, S17] and EX["cond"]["X@10"]["tokens"] == 65
for got, want in ((Q[K, S17], 60.30), (N[K, S17], 37.91), (Q[K, S5], 43.69), (N[K, S5], 5.01), (Q[K, S11], 42.98), (N[K, S11], 11.66), (FINAL[S17], 2.21), (FINAL[S5], 1.53), (FINAL[S11], 1.04)):
    near(got, want)


# ------------------------------------------------------------------ figure 1
def fig1():
    W, H = 7.2, 5.35
    fig = plt.figure(figsize=(W, H))
    ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, W); ax.set_ylim(0, H); ax.axis("off")
    x0, x1, xr = 1.32, 5.28, 5.52
    X = lambda t: x0 + (x1 - x0) * t / TOTAL
    gap = .012

    def block(a, n, y, h, c, z=3):
        g = gap if n > 3 else .003                            # a two-token sentence must stay visible
        ax.add_patch(Rectangle((X(a) + g / 2, y), X(a + n) - X(a) - g, h, fc=c, ec="none", zorder=z))

    def stage(y, k, head, sub):
        ax.text(.2, y, str(k), fontsize=8, fontweight="bold", color="white", ha="center", va="center", zorder=5,
                bbox=dict(boxstyle="circle,pad=.22", fc=INK, ec="none"))
        ax.text(.36, y, head, fontsize=8.5, fontweight="bold", va="center")
        ax.text(.36, y - .12, sub, fontsize=6.8, color=INK2, va="top", linespacing=1.25)

    def box(x, y, w, h, s, fc="white", ec="#9a9a9a", **k):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=.05", fc=fc, ec=ec, lw=.8, zorder=3))
        ax.text(x + w / 2, y + h / 2, s, ha="center", va="center", zorder=4, **{"fontsize": 7, "linespacing": 1.25, **k})

    def arrow(p, q, c=INK2, lw=1., m=8):
        ax.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=m, lw=lw, color=c, shrinkA=0, shrinkB=0, zorder=4))

    # panels
    ax.add_patch(FancyBboxPatch((.05, 1.72), W - .1, H - 1.79, boxstyle="round,pad=0,rounding_size=.08", fc="#f8f8f7", ec="none", zorder=0))
    ax.add_patch(FancyBboxPatch((.05, .3), W - .1, 1.12, boxstyle="round,pad=0,rounding_size=.08", fc="#eef5fd", ec="none", zorder=0))
    ax.text(.12, H - .2, "SENDER", fontsize=7.5, fontweight="bold", color=INK2, va="center")
    ax.text(.7, H - .2, "has the passage and the question", fontsize=7, color=INK2, va="center")
    ax.text(.12, 1.27, "RECEIVER", fontsize=7.5, fontweight="bold", color=INK2, va="center")
    ax.text(.82, 1.27, "has only the question", fontsize=7, color=INK2, va="center")

    # columns that follow the two sent sentences down to the receiver
    yR = .74
    for s in (S5, S17):
        ax.add_patch(Rectangle((X(START[s]) + gap / 2, yR + .24), X(LEN[s]) - X(0) - gap, 4.42 - yR - .24, fc=BLUE, alpha=.13, ec="none", zorder=1))

    # 1 prefill
    y = 4.42
    stage(y + .13, 1, "Read once", "store the KV\nof every token")
    block(0, PRE, y, .24, PREFIX); block(PRE, INS, y, .24, INSTR)
    for a, n in zip(START, LEN):
        block(a, n, y, .24, KV)
    ty = y + .32
    ax.text(X(PRE / 2) - .1, ty, "Prefix\n24", fontsize=6.6, color=INK2, va="bottom", ha="center", linespacing=1.1)
    ax.text(X(PRE + INS / 2) + .12, ty, "Instruction\n41", fontsize=6.6, color=INK2, va="bottom", ha="center", linespacing=1.1)
    ax.text(X(PRE + INS + 278), ty, "Passage: 20 sentences, 556 tokens\n(block width = number of tokens)", fontsize=6.6, color=INK2, va="bottom", ha="center", linespacing=1.1)
    ax.text(xr, y + .12, "KV cache, 621 tokens", fontsize=7, va="center")

    # 2 two passes
    qm, nm = Q[HEADS].mean(0), N[HEADS].mean(0)
    norm = Normalize(0, max(qm.max(), nm.max()))
    yn, yq = 3.80, 3.37
    stage(yn + .1, 2, "Ask twice", "two separate\npasses; record\nattention on\nthe passage")
    for yy, v, name, txt in ((yn, nm, "Neutral question", "“What is this text about?”"), (yq, qm, "Real question", "“The band who released …\nfirst performance in what city?”")):
        for a, n, t in zip(START, LEN, v):
            block(a, n, yy, .2, ATT(norm(t)))
        ax.text(X(START[0]) - .06, yy + .1, "neutral" if yy == yn else "real", fontsize=7, color=INK2, ha="right", va="center")
        h = .26 if yy == yn else .34
        box(xr, yy + .1 - h / 2, W - xr - .15, h, txt, fontsize=6.8)
        arrow((xr - .02, yy + .1), (x1 + .03, yy + .1), ATT1)
    # 3 score
    yb, u = 2.42, .245
    stage(2.9, 3, "Score and pick", "real − neutral,\nas a z-score,\nmean of 20 heads;\ntake the top until\n10% of passage")
    ax.plot([X(START[0]), x1], [yb, yb], color="#a8a8a8", lw=.7, zorder=2)
    for i, (a, n, v) in enumerate(zip(START, LEN, FINAL)):
        block(a, n, yb if v > 0 else yb + v * u, abs(v) * u, BLUE if i in (S5, S17) else KV)
    mid = lambda s: X(START[s] + LEN[s] / 2)
    for s, k in ((S17, "1st"), (S5, "2nd"), (S11, "3rd")):
        ax.text(mid(s), yb + FINAL[s] * u + .04, f"{k}: {FINAL[s]:.2f}", fontsize=6.8, ha="center", va="bottom", fontweight="bold" if s != S11 else "normal", color=INK if s != S11 else INK2, zorder=5)
    ax.text(xr, 2.76, "29 + 36 = 65 tokens", fontsize=7.2, fontweight="bold", va="center")
    ax.text(xr, 2.66, "1st + 2nd reach the target\nof 56 tokens; the 3rd is\nnot needed", fontsize=6.8, color=INK2, va="top", linespacing=1.25)

    # send
    for s in (S5, S17):
        arrow((mid(s), 1.84), (mid(s), 1.36), BLUE, 1.8, 11)
    ax.text((mid(S5) + mid(S17)) / 2, 1.57, "send KV of 65 + 24 prefix = 89 tokens\n(whole passage: 580)", fontsize=7.2, fontweight="bold", ha="center", va="center", linespacing=1.25,)

    arrow((X(PRE / 2), 1.84), (X(PRE / 2), 1.42), PREFIX, 1.8, 11)

    # 4 receiver
    stage(yR + .22, 4, "Answer", "sent KV keeps\nits positions")
    block(0, PRE, yR, .24, PREFIX); block(PRE, INS, yR, .24, "#dfe5ec")
    for i, (a, n) in enumerate(zip(START, LEN)):
        block(a, n, yR, .24, BLUE if i in (S5, S17) else "#dfe5ec")
    ax.text(mid(S5) - .12, yR - .06, "“The first performance by the band\nwas … in Tulsa, Oklahoma …”", fontsize=6.8, va="top", ha="center", linespacing=1.2)
    ax.text(mid(S17), yR - .06, "“Tinted Windows is the\neponymous debut album …”", fontsize=6.8, va="top", ha="center", linespacing=1.2)
    ax.plot([mid(S5) - .93], [yR - .115], "o", ms=5, color=AQUA, zorder=5)
    box(xr, yR - .01, .78, .26, "+ real question", fontsize=6.8)
    arrow((xr + .8, yR + .12), (xr + .98, yR + .12))
    box(xr + 1.0, yR - .01, W - xr - 1.15, .26, "Tulsa", fc=AQUA, ec="none", fontsize=8.5, fontweight="bold")

    # key
    kx, ky = .16, .11
    for c, t, w in ((BLUE, "sent", .42), (PREFIX, "prefix, always sent", 1.12), ("#dfe5ec", "not sent (hidden)", .98)):
        ax.add_patch(Rectangle((kx, ky), .11, .11, fc=c, ec="none")); ax.text(kx + .16, ky + .05, t, fontsize=6.8, color=INK2, va="center"); kx += w + .12
    ax.plot([kx + .05], [ky + .055], "o", ms=5, color=AQUA); ax.text(kx + .16, ky + .05, "contains the answer", fontsize=6.8, color=INK2, va="center"); kx += 1.28
    ax.imshow(np.linspace(0, 1, 100)[None], extent=(kx, kx + .5, ky, ky + .11), cmap=ATT, aspect="auto", zorder=3)
    ax.text(kx + .55, ky + .05, "attention per token (low to high)", fontsize=6.8, color=INK2, va="center")
    ax.set_xlim(0, W); ax.set_ylim(0, H)
    save(fig, "fig1_overview")


# ------------------------------------------------------------------ figure 2
def fig2():
    fig, axs = plt.subplots(1, 4, figsize=(7.2, 1.95), sharey=True, gridspec_kw=dict(left=.25, right=.985, top=.86, bottom=.17, wspace=.16))
    rows = [S17, S5, S11]
    lab = ["S17  “Tinted Windows is the\neponymous debut album …”", "S5  “The first performance by\nthe band was … in Tulsa …”", "S11  “Their first performance …\nin Birmingham …”"]
    D = Q - N
    for ax, v, t, c, f in ((axs[0], Q[K], "Real question", ATT1, "{:.1f}"), (axs[1], N[K], "− Neutral question", ATT1, "{:.1f}"), (axs[2], D[K], "= Difference", ATT1, "{:.1f}"), (axs[3], FINAL, "Mean z, 20 heads", BLUE, "{:.2f}")):
        x = np.array([v[s] for s in rows]); m = 74 if ax is not axs[3] else 2.72
        ax.barh(range(3), x, .5, color=[c] * 3)
        for i, a in enumerate(x):
            ax.text(a + m * .025, i, f.format(a), va="center", fontsize=8, fontweight="bold" if a == x.max() else "normal")
        ax.set_xlim(0, m); ax.set_ylim(2.55, -.55); ax.set_xticks([]); ax.spines["bottom"].set_visible(False)
        ax.set_title(t, pad=5)
    axs[0].set_yticks([])
    for i, t in enumerate(lab):
        k, t = t.split("  ")
        yy = fig.transFigure.inverted().transform(axs[0].transData.transform((0, i)))[1]
        fig.text(.03, yy, k, fontsize=7.5, fontweight="bold", va="center"); fig.text(.064, yy, t, fontsize=7.1, va="center")
        if k == "S5":
            fig.text(.012, yy, "●", color=AQUA, fontsize=8, va="center")
    p = [a.get_position() for a in axs]
    fig.text((p[0].x0 + p[2].x1) / 2, .06, "one head (L21H11): attention per passage token × 10,000", ha="center", fontsize=7.3, color=INK2)
    fig.text((p[3].x0 + p[3].x1) / 2, .06, "final score", ha="center", fontsize=7.3, color=INK2)
    fig.text(.012, .06, "●", color=AQUA, fontsize=8); fig.text(.03, .06, "answer sentence", fontsize=7.3, color=INK2)
    save(fig, "fig2_scoring")


# ------------------------------------------------------------------ figure 3
def fig3():
    ds = np.array([r["dataset"] for r in DEV]); w = np.array([1. / (ds == d).sum() for d in ds])
    R = np.stack([LS.rr_heads(LS.head_scores(r, 1, True), r["ans"]) for r in DEV])
    m = (R * w[:, None]).sum(0) / w.sum()
    top = np.argsort(-m, kind="stable")[:20]
    assert len(DEV) == 222 and sorted(top) == sorted(HEADS), "heads do not reproduce heads.json"
    near(m[K], .702, .001)
    M = m.reshape(-1, NH).T
    fig = plt.figure(figsize=(7.2, 4.1)); ax = fig.add_axes([.07, .11, .80, .81])
    im = ax.imshow(M, cmap=ATT, aspect="auto", origin="lower", interpolation="nearest")
    ax.set_xticks(np.arange(-.5, M.shape[1]), minor=True); ax.set_yticks(np.arange(-.5, NH), minor=True)
    ax.grid(which="minor", color="white", lw=.8); ax.tick_params(which="both", length=0)
    for l, h in HD["heads"]:
        ax.add_patch(Rectangle((l - .5, h - .5), 1, 1, fill=False, ec=BLUE, lw=1.8, zorder=4))
    ax.set_xticks(range(0, 36, 5)); ax.set_yticks(range(0, 32, 5)); ax.set_xlabel("Layer"); ax.set_ylabel("Head")
    for s in ax.spines.values():
        s.set_visible(False)
    ax.annotate("L21H11: 0.70", (21.5, 11), (27.0, 11), fontsize=8, va="center", fontweight="bold", arrowprops=dict(arrowstyle="-", color=INK, lw=.8),
                bbox=dict(fc="white", ec="none", pad=2), zorder=6)
    ax.plot([16.5, 24.5], [32.1, 32.1], color=BLUE, lw=2, clip_on=False, solid_capstyle="butt")
    ax.text(20.5, 32.6, "20 selected heads, all in layers 17–24", ha="center", va="bottom", fontsize=8.5, fontweight="bold")
    c = fig.colorbar(im, cax=fig.add_axes([.895, .11, .018, .81])); c.outline.set_visible(False)
    c.set_label("Mean 1/rank of the answer sentence", fontsize=8)
    save(fig, "fig3_heads")
    return m


# ------------------------------------------------------------------ figure 4
def fig4():
    names = [None, "squad_n512", "hotpot_n512", "musique_n512"]
    fig, axs = plt.subplots(1, 4, figsize=(7.2, 2.55), sharey=True, gridspec_kw=dict(left=.065, right=.99, top=.80, bottom=.17, wspace=.10))
    kv = lambda R, c: 100 * np.mean([(PRE + r["cond"][c]["tokens"]) / (PRE + r["db_tokens"]) for r in R])
    em = lambda R, c: 100 * np.mean([r["cond"][c]["em"] for r in R])
    for ax, d in zip(axs, names):
        R = [r for r in TEST if d is None or r["dataset"] == d]
        if d is None:
            for c, k, e in (("X@10", 25.8, 44.3), ("E1@10", 25.8, 40.3), ("X@25", 39.0, 52.0), ("full", 100, 55.2)):
                near(kv(R, c), k, .06); near(em(R, c), e, .06)
        ax.set_ylim(0, 74); ax.set_xlim(8, 72); ax.set_xticks([20, 40, 60], ["20%", "40%", "60%"]); ax.set_yticks(range(0, 71, 10))
        ax.grid(axis="y", color=GRID, lw=.6)
        for c, t in (("full", "Full KV"), ("none", "No passage KV")):
            e = em(R, c); ax.axhline(e, color=INK2, lw=1.1, ls=(0, (5, 3)), zorder=2)
            left = d == "squad_n512" and c == "full"
            ax.text(10 if left else 71, e + 1.2, f"{t} {e:.1f}", ha="left" if left else "right", va="bottom", fontsize=7, color=INK2)
        for m, cs, col in (("E1", ("E1@10", "E1@25"), ORANGE), ("X", ("X@10", "X@15", "X@25", "X@40"), BLUE)):
            x, y = [kv(R, c) for c in cs], [em(R, c) for c in cs]
            ax.plot(x, y, color=col, lw=1.8, marker="o" if m == "X" else "s", ms=6, mec="white", mew=1.1, zorder=4 if m == "X" else 3, solid_capstyle="round")
            if d != "squad_n512":
                ax.text(x[0] - (1 if m == "X" else -2), y[0] + (2.8 if m == "X" else -2.2), f"{y[0]:.1f}", ha="right" if m == "X" else "left", va="bottom" if m == "X" else "top", fontsize=7.5, fontweight="bold" if m == "X" else "normal", zorder=6)
        if d == "squad_n512":
            ax.text(39, 57.5, f"at 10% budget:\nours {em(R, 'X@10'):.1f}, all heads {em(R, 'E1@10'):.1f}", fontsize=7, va="top", ha="center", color=INK, linespacing=1.25, bbox=dict(fc="white", ec="none", pad=1))
        ax.set_title(f"All ({len(R)} questions)" if d is None else f"{LS.NAMES[d]} ({len(R)})", pad=4)
    axs[0].set_ylabel("Exact match (%)")
    fig.text(.53, .025, "KV sent, share of tokens (system prefix included)", ha="center", fontsize=8, color=INK2)
    h = [plt.Line2D([], [], color=BLUE, lw=1.8, marker="o", ms=6, mec="white"), plt.Line2D([], [], color=ORANGE, lw=1.8, marker="s", ms=6, mec="white")]
    fig.legend(h, ["20 selected heads (ours): budget 10, 15, 25, 40%", "All 1152 heads: budget 10, 25%"], loc="upper left", bbox_to_anchor=(.055, 1.01), ncol=2, frameon=False, fontsize=8)
    save(fig, "fig4_em_vs_kv")


# ------------------------------------------------------------------ figure 5
def fig5():
    W, H = 7.2, 2.75
    fig = plt.figure(figsize=(W, H)); ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, W); ax.set_ylim(0, H); ax.axis("off")
    x0, x1 = 1.35, 5.75
    X = lambda t: x0 + (x1 - x0) * (t - PRE - INS) / LEN.sum()
    mid = lambda s: X(START[s] + LEN[s] / 2)
    ax.text(.1, H - .17, "Question: The band who released the debut album “Tinted Windows” had their first performance in what city?", fontsize=8, va="center")
    ax.add_patch(Rectangle((X(START[S5]), .78), X(START[S5] + LEN[S5]) - X(START[S5]), 1.36, fc=AQUA, alpha=.16, ec="none", zorder=0))
    ax.text(mid(S5), 2.2, "S5 contains the answer", fontsize=7.3, ha="center", va="bottom")
    for y, c, col, nm, sub in ((1.62, "E1@10", ORANGE, "All 1152 heads", "S11, S17, S19"), (.78, "X@10", BLUE, "20 heads (ours)", "S5, S17")):
        e = EX["cond"][c]
        for i, (a, n) in enumerate(zip(START, LEN)):
            g = .012 if n > 3 else 0
            ax.add_patch(Rectangle((X(a) + g / 2, y), X(a + n) - X(a) - g, .27, fc=col if i in e["sent"] else "#e2e2e2", ec="none", zorder=3))
        ax.text(.1, y + .19, nm, fontsize=8.5, fontweight="bold", va="center"); ax.text(.1, y + .03, f"{sub}: {e['tokens']} tokens", fontsize=7, color=INK2, va="center")
        ax.add_patch(FancyArrowPatch((x1 + .05, y + .135), (x1 + .27, y + .135), arrowstyle="-|>", mutation_scale=8, color=INK2, lw=1, shrinkA=0, shrinkB=0))
        ax.text(x1 + .33, y + .2, e["pred"], fontsize=9.5, fontweight="bold", va="center"); ax.text(x1 + .33, y + .03, "✓ correct" if e["em"] else "✗ wrong", fontsize=7.5, color=INK2, va="center", family=["Arial", "Segoe UI Symbol"])
    for s, y, t in ((S11, 1.56, "S11: “Their first performance …\nin Birmingham in 2008.”"), (S17, 1.56, "S17: “Tinted Windows is the\neponymous debut album …”"), (S5, .72, "S5: “The first performance by the band\nwas … in Tulsa, Oklahoma …”"), (S17, .72, "S17: the same album sentence")):
        ax.text(mid(s), y, t, fontsize=6.9, ha="center", va="top", linespacing=1.2, zorder=5)
    ax.add_patch(Rectangle((.1, .1), .11, .11, fc="#e2e2e2", ec="none")); ax.text(.26, .155, "not sent.  Block width = number of tokens. S19 is a two-token fragment (“Carlos.”). Budget: 10% of 556 tokens.", fontsize=6.9, color=INK2, va="center")
    save(fig, "fig5_example")


# ------------------------------------------------------------------ figure 6
def fig6():
    R = [r for r in TEST if r["ans"].any()]
    A = lambda r, c: bool(r["ans"][r["cond"][c]["sent"]].any())
    fig, (a, b) = plt.subplots(1, 2, figsize=(7.2, 2.7), gridspec_kw=dict(left=.07, right=.99, top=.77, bottom=.17, wspace=.2, width_ratios=[1, 1.9]))
    for ax in (a, b):
        ax.set_ylim(0, 84); ax.set_yticks(range(0, 81, 20)); ax.grid(axis="y", color=GRID, lw=.6)
    k = {c: 100 * np.mean([A(r, c) for r in R]) for c in ("E1@10", "X@10")}
    near(k["E1@10"], 62.1, .06); near(k["X@10"], 69.5, .06)
    for i, (c, col) in enumerate((("E1@10", ORANGE), ("X@10", BLUE))):
        a.bar(i, k[c], .42, color=col); a.text(i, k[c] + 1.5, f"{k[c]:.1f}", ha="center", fontsize=9, fontweight="bold")
        for j, s in enumerate((True, False)):
            v = [r["cond"][c]["em"] for r in R if A(r, c) == s]; x = j + (i - .5) * .34
            b.bar(x, 100 * np.mean(v), .32, color=col); b.text(x, 100 * np.mean(v) + 1.5, f"{100*np.mean(v):.0f}", ha="center", fontsize=9, fontweight="bold")
            b.text(x, -3, f"n = {len(v)}", ha="center", va="top", fontsize=7, color=INK2)
    a.set_xlim(-.6, 1.6); a.set_xticks([0, 1], ["All 1152 heads", "20 heads (ours)"], color=INK); a.set_ylabel(f"Share of {len(R)} questions (%)"); a.set_title("Answer sentence is sent", pad=5)
    b.set_xlim(-.55, 1.55); b.set_xticks([0, 1], ["Answer sentence sent", "Not sent"], color=INK); b.tick_params(axis="x", pad=13); b.set_ylabel("Exact match (%)"); b.set_title("Exact match, by whether it was sent", pad=5)
    h = [Rectangle((0, 0), 1, 1, fc=c) for c in (ORANGE, BLUE)]
    fig.legend(h, ["All 1152 heads", "20 selected heads (ours)"], loc="upper left", bbox_to_anchor=(.06, 1.01), ncol=2, frameon=False, fontsize=8, handlelength=1, handleheight=1)
    save(fig, "fig6_answer_sentence")


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    for f in (fig1, fig2, fig3, fig4, fig5, fig6):
        if not sys.argv[1:] or f.__name__[3:] in sys.argv[1:]:
            f(); print("ok", f.__name__)
