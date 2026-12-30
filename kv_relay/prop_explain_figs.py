"""Figures + numbers for 'what is inside a latent' (reads runs/prop/explain from prop_latent_explain.py and the G1 records).
Every figure is a function  fig_xxx(ctx) -> (matplotlib figure, [markdown lines])  so the notebook can call them one by one; `python prop_explain_figs.py`
writes <root>/figs/*.png and <root>/EXPLAIN_RESULTS_VI.md.  numpy + matplotlib only.  EXPLORATORY (not in the pre-registered family)."""
import argparse, json, math, os, re, sys
from collections import Counter

import numpy as np
import matplotlib
if __name__ == "__main__":
    matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, LogNorm
from matplotlib.patches import Rectangle

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from prop_common import boot_ci, wilcoxon_p, load_jsonl  # noqa: E402

INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
C = {"P": "#257de0", "C": "#f47230", "R": "#00b894"}           # slots 1-3 of the validated reference palette (all-pairs safe)
NAME = {"P": "Planner", "C": "Critic", "R": "Refiner"}
STYLE = {"font.family": ["Microsoft YaHei", "Segoe UI", "DejaVu Sans"], "font.size": 9.5, "axes.edgecolor": "#bbbbbb",
         "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2, "text.color": INK, "axes.spines.top": False,
         "axes.spines.right": False, "figure.dpi": 110, "savefig.dpi": 200, "axes.unicode_minus": False, "axes.grid": False}
SEQ = LinearSegmentedColormap.from_list("seq", ["#f2f7fd", "#9cc3ee", "#257de0", "#0d3f78"])
DIV = LinearSegmentedColormap.from_list("div", ["#f47230", "#ffffff", "#257de0"])
KS = [1, 4, 10, 20]


def sh(tok):
    t = tok.replace("\n", "↵").replace(" ", "·")
    return t if t else "∅"


def is_cjk(t):
    return any("\u4e00" <= ch <= "\u9fff" or "\u3000" <= ch <= "\u303f" or "\uff00" <= ch <= "\uffef" for ch in t)


CATS = ["từ tiếng Anh", "chữ Hán / dấu CJK", "ký hiệu / gạch dưới / mảnh từ", "khoảng trắng / xuống dòng"]


def cat(tok):
    t = tok.strip()
    if not t:
        return CATS[3]
    if is_cjk(t):
        return CATS[1]
    if any(ch.isdigit() for ch in t):
        return "chữ số"
    if re.fullmatch(r"[A-Za-z]+", t) and not tok.startswith("_"):
        return CATS[0]
    return CATS[2]


def ci_band(ax, x, mat, color, label):
    m = mat.mean(0)
    se = mat.std(0, ddof=1) / math.sqrt(len(mat)) if len(mat) > 1 else np.zeros_like(m)
    ax.plot(x, m, color=color, lw=2, label=label)
    ax.fill_between(x, m - 1.96 * se, m + 1.96 * se, color=color, alpha=0.15, lw=0)


def load(root, g1_path):
    """context shared by all figures"""
    recs = [r for r in load_jsonl(os.path.join(root, "records.jsonl")) if "lens" in r and "inf" in r]
    g1 = {r["idx"]: r for r in load_jsonl(g1_path)}
    kl_pj = np.array([g1[r["idx"]]["recv"]["judger"]["edges"]["P->J"]["Z"]["kl"] for r in recs])
    return dict(root=root, recs=recs, g1=g1, n=len(recs), m=40, kl_pj=kl_pj, aff=kl_pj > 0.1)


def header(ctx):
    return [f"# Diễn giải latent (khám phá, không thuộc họ xác nhận) — Qwen3-4B nf4, GSM8K, m = {ctx['m']}, n = {ctx['n']} câu\n",
            "Tự sinh bởi `prop_explain_figs.py` từ `runs/prop/explain/records.jsonl`. Ngưỡng, giả thuyết xác nhận: `PROPOSAL_PREREG_VI.md` (không đổi).\n",
            f"*Câu bị ảnh hưởng* = KL(bỏ Z_P) của Judger > 0,1: {int(ctx['aff'].sum())}/{ctx['n']}.\n"]


# ------------------------------------------------------------------ fig 1: logit lens table
def fig_lens_table(ctx, example=-1):
    recs, m = ctx["recs"], ctx["m"]
    ex = example
    if ex < 0:
        cand = [r["idx"] for r, k in zip(recs, ctx["kl_pj"]) if k > 1.0] or [recs[0]["idx"]]
        ex = cand[0]
    r0 = next(r for r in recs if r["idx"] == ex)
    rows = list(range(0, 12)) + [14, 19, 24, 29, 34, 39]
    fig, ax = plt.subplots(figsize=(8.6, 6.9))
    ax.set_xlim(0, 3.3)
    ax.set_ylim(len(rows) + 0.2, -1.15)
    ax.axis("off")
    for ci, ag in enumerate("PCR"):
        ax.text(ci + 1.03, -0.62, NAME[ag], ha="center", va="center", fontweight="bold", color=INK)
    ax.text(0.0, -0.62, "bước latent", ha="left", va="center", color=INK2)
    for ri, j in enumerate(rows):
        ax.text(0.0, ri + 0.5, f"{j + 1}", ha="left", va="center", color=INK2)
        for ci, ag in enumerate("PCR"):
            s = r0["lens"][ag][j]
            p = s["top"][0][1]
            ax.add_patch(Rectangle((ci + 0.55, ri + 0.04), 0.92, 0.92, facecolor=SEQ(0.08 + 0.55 * p), edgecolor="white", lw=1.2))
            ax.text(ci + 1.01, ri + 0.5, f"{sh(s['top'][0][0])}  {p:.2f}", ha="center", va="center", color=INK if p < 0.75 else "white", fontsize=9)
    q = r0["question"].replace("\n", " ")
    ax.set_title(f"Logit lens: token đứng đầu của mỗi bước latent (kèm xác suất)\ncâu {ex}: “{q[:92]}…”", loc="left", fontsize=10.5, color=INK)
    fig.text(0.02, 0.012, "Hidden state cuối của mỗi bước latent → LM head. Ô càng đậm = mô hình càng chắc. ·=dấu cách, ↵=xuống dòng.", fontsize=8, color=INK2)
    return fig, []


# ------------------------------------------------------------------ fig 3: lens statistics by step + thirds table
def fig_lens_stats(ctx):
    recs, m = ctx["recs"], ctx["m"]
    ent = {ag: np.array([[s["ent"] for s in r["lens"][ag]] for r in recs]) for ag in "PCR"}
    inq = {ag: np.array([[float(s["inq"]) for s in r["lens"][ag]] for r in recs]) for ag in "PCR"}
    num = {ag: np.array([[float(s["num"]) for s in r["lens"][ag]] for r in recs]) for ag in "PCR"}
    fig, axs = plt.subplots(1, 3, figsize=(11.6, 3.2), sharex=True)
    for ax, (title, dat, yl) in zip(axs, (("Entropy của phân phối token (nat)", ent, "nat"), ("Top-5 chứa từ có trong đề bài", inq, "tỉ lệ"),
                                           ("Token đứng đầu có chữ số", num, "tỉ lệ"))):
        for ag in "PCR":
            ci_band(ax, np.arange(1, m + 1), dat[ag], C[ag], NAME[ag])
        ax.set_title(title, loc="left", fontsize=10)
        ax.set_xlabel("bước latent j")
        ax.set_ylabel(yl)
        ax.grid(color=GRID, lw=0.7)
        ax.set_axisbelow(True)
    axs[0].legend(frameon=False, fontsize=8.5)
    axs[1].set_ylim(bottom=0)
    axs[2].set_ylim(bottom=0)
    fig.subplots_adjust(wspace=0.35)
    md = ["## Logit lens (fig1, fig3)\n",
          "Mỗi bước latent: hidden state cuối → LM head → phân phối token. Bảng: theo ba đoạn của 40 bước (1–13 / 14–27 / 28–40), trung bình trên mọi câu. *Top-1* chia theo loại token.\n",
          "| agent | đoạn | entropy | top-5 có từ trong đề | top-1 là chữ số | top-1: từ tiếng Anh | chữ Hán/CJK | ký hiệu/gạch dưới/mảnh từ | khoảng trắng/xuống dòng |",
          "|---|---|---|---|---|---|---|---|---|"]
    for ag in "PCR":
        for nm, (lo, hi) in (("đầu", (0, 13)), ("giữa", (13, 27)), ("cuối", (27, 40))):
            tops = [cat(r["lens"][ag][j]["top"][0][0]) for r in recs for j in range(lo, hi)]
            f = {c: tops.count(c) / len(tops) for c in CATS}
            md.append(f"| {NAME[ag]} | {nm} | {ent[ag][:, lo:hi].mean():.2f} | {inq[ag][:, lo:hi].mean():.0%} | {num[ag][:, lo:hi].mean():.1%} | "
                      f"{f[CATS[0]]:.0%} | {f[CATS[1]]:.0%} | {f[CATS[2]]:.0%} | {f[CATS[3]]:.0%} |")
    md.append("")
    nnc = {ag: np.mean([r["lens"][ag][j]["nn"][0][1] for r in recs for j in range(m)]) for ag in "PCR"}
    md.append("Cosine trung bình giữa vector latent đã realign và token embedding gần nhất: " + ", ".join(f"{NAME[ag]} {nnc[ag]:.2f}" for ag in "PCR")
              + " (vector latent nằm xa mọi token cụ thể: không phải một token ‘mềm’).\n")
    for ag in "PCR":
        cnt = Counter(sh(r["lens"][ag][j]["top"][0][0]) for r in recs for j in range(m))
        tot = sum(cnt.values())
        md.append(f"- {NAME[ag]}: token top-1 hay gặp nhất: " + ", ".join(f"`{t}` {c / tot:.0%}" for t, c in cnt.most_common(8)))
    md.append("")
    return fig, md


# ------------------------------------------------------------------ fig 2: geometry
def fig_geometry(ctx):
    recs, m, n = ctx["recs"], ctx["m"], ctx["n"]
    H = np.stack([np.load(os.path.join(ctx["root"], "hidden", f"q{r['idx']}.npy")).astype(np.float32) for r in recs])      # [n, 120, d]
    Hn = H / np.linalg.norm(H, axis=-1, keepdims=True)
    mu = Hn.reshape(-1, Hn.shape[-1]).mean(0)
    Xc = (Hn - mu).reshape(-1, Hn.shape[-1])
    w, V = np.linalg.eigh(Xc.T @ Xc / len(Xc))
    V = V[:, ::-1][:, :2]
    evr = w[::-1][:2] / w.sum()
    Z = (Xc @ V).reshape(n, 3 * m, 2)
    fig, axs = plt.subplots(1, 2, figsize=(11.2, 4.6), gridspec_kw=dict(width_ratios=[1.05, 1]))
    ax = axs[0]
    for gi, ag in enumerate("PCR"):
        zz = Z[:, gi * m:(gi + 1) * m]
        ax.scatter(zz[..., 0].ravel(), zz[..., 1].ravel(), s=4, color=C[ag], alpha=0.10, lw=0)
    for gi, ag in enumerate("PCR"):
        mt = Z[:, gi * m:(gi + 1) * m].mean(0)
        ax.plot(mt[:, 0], mt[:, 1], color=C[ag], lw=2, label=NAME[ag])
        for j in (0, 4, 9, 19, 39):
            ax.scatter(mt[j, 0], mt[j, 1], s=26, color=C[ag], edgecolor="white", lw=1.2, zorder=3)
            ax.annotate(str(j + 1), (mt[j, 0], mt[j, 1]), textcoords="offset points", xytext=(4, 4), fontsize=8, color=INK)
    ax.set_xlabel(f"PC1 ({evr[0]:.0%} phương sai)")
    ax.set_ylabel(f"PC2 ({evr[1]:.0%})")
    ax.set_title("Quỹ đạo 40 bước latent (đường = TB các câu)", loc="left", fontsize=10)
    ax.legend(frameon=False, fontsize=8.5)
    ax.grid(color=GRID, lw=0.7)
    ax.set_axisbelow(True)
    Hc = Hn - mu
    Hc = Hc / np.linalg.norm(Hc, axis=-1, keepdims=True)
    Cm = sum(Hc[k] @ Hc[k].T for k in range(n)) / n
    ax = axs[1]
    im = ax.imshow(Cm, cmap=DIV, vmin=-1, vmax=1, interpolation="nearest")
    for b in (m - 0.5, 2 * m - 0.5):
        ax.axhline(b, color=INK2, lw=0.8)
        ax.axvline(b, color=INK2, lw=0.8)
    ax.set_xticks([m / 2 - 0.5, 1.5 * m - 0.5, 2.5 * m - 0.5], [NAME[g] for g in "PCR"])
    ax.set_yticks([m / 2 - 0.5, 1.5 * m - 0.5, 2.5 * m - 0.5], [NAME[g] for g in "PCR"], rotation=90, va="center")
    ax.set_title("Cosine giữa 120 bước (đã trừ TB chung)", loc="left", fontsize=10)
    cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03)
    cb.outline.set_visible(False)
    fig.subplots_adjust(wspace=0.25)
    adj = {ag: [np.mean([Cm[gi * m + j, gi * m + j + 1] for j in range(lo, hi)]) for lo, hi in ((0, 12), (13, 26), (27, 39))] for gi, ag in enumerate("PCR")}
    cross = np.mean(Cm[:m, m:])
    md = ["## Hình học (fig2)\n",
          f"PCA 2 chiều trên vector đơn vị của {n * 3 * m} bước: PC1 {evr[0]:.0%}, PC2 {evr[1]:.0%} phương sai (phần lớn thông tin nằm ngoài 2 chiều này; hình chỉ để hình dung). "
          "Cosine giữa hai bước kề nhau (đoạn đầu / giữa / cuối): " + "; ".join(f"{NAME[ag]} {adj[ag][0]:+.2f} / {adj[ag][1]:+.2f} / {adj[ag][2]:+.2f}" for ag in "PCR")
          + f". Cosine trung bình giữa bước của Planner và bước của Critic/Refiner: {cross:+.2f}.\n"]
    return fig, md


# ------------------------------------------------------------------ fig 4: where the Judger reads
def fig_judger_reads(ctx):
    recs, m, aff, g1 = ctx["recs"], ctx["m"], ctx["aff"], ctx["g1"]
    D = np.array([g1[r["idx"]]["recv"]["judger"]["delta"]["Z_P"] for r in recs])
    order = np.argsort(-D.max(1))
    fig, axs = plt.subplots(1, 2, figsize=(11.2, 4.4), gridspec_kw=dict(width_ratios=[1.45, 1]))
    ax = axs[0]
    im = ax.imshow(np.clip(D[order], 1e-4, None), aspect="auto", cmap=SEQ, norm=LogNorm(vmin=1e-3, vmax=max(5.0, D.max())), interpolation="nearest")
    ax.set_xlabel("bước latent j của Planner (vị trí trong Z_P)")
    ax.set_ylabel("câu (xếp theo Δ lớn nhất)")
    ax.set_title("Judger đọc ở đâu: Δ_j = KL khi bỏ riêng bước j (thang log)", loc="left", fontsize=10)
    ax.set_xticks(np.arange(0, m, 5), [str(j + 1) for j in range(0, m, 5)])
    cb = fig.colorbar(im, ax=ax, fraction=0.04, pad=0.02)
    cb.outline.set_visible(False)
    cb.set_label("nat/token")
    ax = axs[1]
    fig.subplots_adjust(wspace=0.45)
    md = []
    if aff.any():
        share = (D[aff] / D[aff].sum(1, keepdims=True)).mean(0)
        ax.bar(np.arange(1, m + 1), share, color=C["P"], width=0.75)
        ax.set_xlabel("bước latent j")
        ax.set_ylabel("phần của ΣΔ")
        ax.set_title(f"Phần ảnh hưởng theo vị trí (TB trên {int(aff.sum())} câu bị ảnh hưởng)", loc="left", fontsize=10)
        ax.grid(axis="y", color=GRID, lw=0.7)
        ax.set_axisbelow(True)
        thirds = [share[:13].sum(), share[13:27].sum(), share[27:].sum()]
        topk = np.sort(D[aff], axis=1)[:, ::-1]
        md = ["## Judger đọc ở đâu (fig4)\n",
              f"Trên {int(aff.sum())} câu bị ảnh hưởng: ΣΔ nằm ở đoạn đầu / giữa / cuối của Z_P = {thirds[0]:.0%} / {thirds[1]:.0%} / {thirds[2]:.0%}; "
              f"top-1 vị trí chiếm trung vị {np.median(topk[:, 0] / topk.sum(1)):.0%} ΣΔ, top-4 chiếm {np.median(topk[:, :4].sum(1) / topk.sum(1)):.0%}, "
              f"top-10 chiếm {np.median(topk[:, :10].sum(1) / topk.sum(1)):.0%}.\n"]
    return fig, md


# ------------------------------------------------------------------ fig 5: closed-form influence score vs attention
def fig_influence(ctx):
    recs, aff, g1 = ctx["recs"], ctx["aff"], ctx["g1"]
    rho = {k: np.array([r["spearman"][k] for r in recs]) for k in ("inf", "att_resp", "att_g1")}
    p10 = {k: np.array([r["prec10"][k] for r in recs]) for k in ("inf", "att_resp", "att_g1")}
    md = ["## Điểm ảnh hưởng dạng đóng (fig5)\n",
          "Với một head và một query, o = Σ a_k v_k; bỏ vị trí j và chuẩn hoá lại cho o₋ⱼ − o = a_j/(1−a_j)·(o − v_j), nên "
          "**effect_j = a_j/(1−a_j)·‖v_j − o‖**, lấy trung bình trên head và 40 vị trí query dự đoán token trả lời, cộng trên 36 lớp. Một lượt forward, không leave-one-out. "
          "So với Δ_j thật (G1). Xấp xỉ theo từng lớp: bỏ qua việc sai lệch lan sang lớp sau.\n",
          f"| thước đo (trên câu bị ảnh hưởng, n = {int(aff.sum())}) | điểm ảnh hưởng | attention (cùng query) | attention (G1, mọi query) |", "|---|---|---|---|"]
    if aff.any():
        def fm(x):
            t = boot_ci(x, stat=np.median)
            return f"{t[0]:+.2f} [{t[1]:+.2f}, {t[2]:+.2f}]"
        md.append("| Spearman với Δ thật, trung vị [CI 95%] | " + " | ".join(fm(rho[k][aff]) for k in ("inf", "att_resp", "att_g1")) + " |")
        md.append("| precision@10 (trùng top-10 của Δ), trung vị [CI] | " + " | ".join(
            (lambda t: f"{t[0]:.2f} [{t[1]:.2f}, {t[2]:.2f}]")(boot_ci(p10[k][aff], stat=np.median)) for k in ("inf", "att_resp", "att_g1")) + " |")
    md.append("")
    keep = {rule: {k: np.array([r["keep"][rule][str(k)]["kl"] for r in recs]) for k in KS} for rule in ("inf", "att_resp")}
    g1c = {rule: {k: np.array([g1[r["idx"]]["recv"]["judger"]["keep_curves_Z_P"][rule][str(k)]["kl"] for r in recs]) for k in KS}
           for rule in ("top_delta", "random", "last_k", "top_attn")}
    md += ["KL trung bình khi chỉ giữ top-k vị trí của Z_P (các vị trí còn lại bị che), trên câu bị ảnh hưởng. `top_delta` = oracle (cần 120 lượt leave-one-out), `top_attn` = attention G1 (mọi query).\n",
           "| luật | k=1 | k=4 | k=10 | k=20 |", "|---|---|---|---|---|"]
    if aff.any():
        for nm, d in (("điểm ảnh hưởng", keep["inf"]), ("attention (cùng query)", keep["att_resp"]), ("top_attn (G1)", g1c["top_attn"]),
                      ("top_delta (oracle)", g1c["top_delta"]), ("last_k", g1c["last_k"]), ("random", g1c["random"])):
            md.append(f"| {nm} | " + " | ".join(f"{d[k][aff].mean():.3f}" for k in KS) + " |")
        md.append("")
        for k in (4, 10):
            d = keep["inf"][k][aff] - keep["att_resp"][k][aff]
            md.append(f"- k={k}: KL(điểm ảnh hưởng) − KL(attention cùng query), trung bình {d.mean():+.3f}, trung vị {np.median(d):+.4f}, "
                      f"p hoán vị đổi dấu = {wilcoxon_p(d):.3f} (chưa hiệu chỉnh, khám phá).")
        md.append("")
    fig, axs = plt.subplots(1, 3, figsize=(12.4, 3.7))
    ax = axs[0]
    for xi, (k, col) in enumerate([("inf", C["P"]), ("att_resp", C["C"]), ("att_g1", "#999999")]):
        v = rho[k][aff] if aff.any() else rho[k]
        jit = (np.random.default_rng(0).random(len(v)) - 0.5) * 0.25
        ax.scatter(xi + jit, v, s=16, color=col, alpha=0.75, lw=0)
        ax.hlines(np.median(v), xi - 0.25, xi + 0.25, color=INK, lw=2)
    ax.set_xticks([0, 1, 2], ["điểm ảnh\nhưởng", "attention\n(cùng query)", "attention\n(G1)"])
    ax.set_ylabel("Spearman với Δ thật")
    ax.axhline(0, color=INK2, lw=0.8)
    ax.set_title("Xếp hạng 40 vị trí (mỗi chấm = 1 câu)", loc="left", fontsize=10)
    ax.grid(axis="y", color=GRID, lw=0.7)
    ax.set_axisbelow(True)
    ax = axs[1]
    ax.set_title("KL còn lại khi giữ top-k (câu bị ảnh hưởng)", loc="left", fontsize=10)
    series = [("random", g1c["random"], "#999999", "--"), ("last_k", g1c["last_k"], "#999999", ":"), ("attention", keep["att_resp"], C["C"], "-"),
              ("điểm ảnh hưởng", keep["inf"], C["P"], "-"), ("oracle top-Δ", g1c["top_delta"], C["R"], "-")]
    for lab, d, col, ls in series:
        y = [max(d[k][aff].mean() if aff.any() else d[k].mean(), 1e-4) for k in KS]
        ax.plot(KS, y, color=col, ls=ls, lw=2, marker="o", ms=4)
        ax.annotate(lab, (KS[-1], y[-1]), textcoords="offset points", xytext=(5, 0), fontsize=8, va="center", color=INK)
    ax.set_yscale("log")
    ax.set_xscale("log")
    ax.set_xticks(KS, [str(k) for k in KS])
    ax.set_xlim(0.9, 40)
    ax.set_xlabel("số vị trí giữ lại k (trên 40)")
    ax.set_ylabel("KL (nat/token)")
    ax.grid(color=GRID, lw=0.7)
    ax.set_axisbelow(True)
    ax = axs[2]
    if aff.any():
        d10 = np.stack([keep["inf"][10][aff], keep["att_resp"][10][aff]], 1)
        for row in d10:
            ax.plot([0, 1], row, color="#bbbbbb", lw=0.8, marker="o", ms=3, mfc="#bbbbbb", mec="none")
        ax.plot([0, 1], d10.mean(0), color=INK, lw=2.4, marker="o", ms=6)
        ax.set_yscale("log")
        ax.set_xticks([0, 1], ["điểm ảnh\nhưởng", "attention\n(cùng query)"])
        ax.set_xlim(-0.3, 1.3)
    ax.set_ylabel("KL ở k = 10")
    ax.set_title("Cùng một câu, hai luật (k = 10)", loc="left", fontsize=10)
    ax.grid(axis="y", color=GRID, lw=0.7)
    ax.set_axisbelow(True)
    fig.subplots_adjust(wspace=0.5)
    return fig, md


# ------------------------------------------------------------------ fig 6: spectrum
def erank(s):
    p = np.asarray(s) ** 2
    p = p / p.sum()
    return float(np.exp(-(p * np.log(p + 1e-12)).sum()))


def fig_spectrum(ctx):
    recs, m = ctx["recs"], ctx["m"]
    fig, axs = plt.subplots(1, 2, figsize=(9.6, 3.5))
    for ax, key in zip(axs, ("V18", "K18")):
        for nm, col in (("latent", C["P"]), ("prompt", "#999999")):
            cum = np.array([np.cumsum(np.asarray(r["spec"][f"{key}_{nm}"]) ** 2) / np.sum(np.asarray(r["spec"][f"{key}_{nm}"]) ** 2) for r in recs])
            ci_band(ax, np.arange(1, m + 1), cum, col, "bước latent Z_P" if nm == "latent" else "40 token đề bài")
        ax.set_title(f"Năng lượng tích luỹ theo hạng ({key})", loc="left", fontsize=10)
        ax.set_xlabel("số thành phần chính")
        ax.set_ylim(0, 1.02)
        ax.grid(color=GRID, lw=0.7)
        ax.set_axisbelow(True)
    axs[0].legend(frameon=False, fontsize=8.5, loc="lower right")
    md = ["## Phổ singular value của Z_P (fig6)\n",
          "Ma trận 40 × 1024 (K hoặc V gộp các KV-head), trừ trung bình. *Hạng hiệu dụng* = exp(entropy của σ²/Σσ²). So bước latent với 40 token liên tiếp của đề bài (cùng kích thước).\n",
          "| lớp | K/V | hạng hiệu dụng — latent | — token đề bài | hiệu [CI 95%] (latent − đề) |", "|---|---|---|---|---|"]
    for l in (9, 18, 27, 35):
        for tag in ("K", "V"):
            e_l = np.array([erank(r["spec"][f"{tag}{l}_latent"]) for r in recs])
            e_p = np.array([erank(r["spec"][f"{tag}{l}_prompt"]) for r in recs])
            t = boot_ci(e_l - e_p)
            md.append(f"| {l} | {tag} | {e_l.mean():.1f} | {e_p.mean():.1f} | {t[0]:+.1f} [{t[1]:+.1f}, {t[2]:+.1f}] |")
    md.append("")
    ok = np.mean([r.get("resp_same_as_g1") is True for r in recs])
    md.append(f"Kiểm tra nhất quán: câu trả lời Judger tham chiếu trùng G1 ở {ok:.0%} các câu (Δ_j của G1 là chuẩn đối chiếu).\n")
    return fig, md


# ------------------------------------------------------------------ fig 7: low-rank compression of Z_P (prop_lowrank.py)
def fig_lowrank(ctx, lowrank_root=None):
    lowrank_root = lowrank_root or os.path.join(os.path.dirname(ctx["root"]), "explain_lowrank")
    jp = os.path.join(lowrank_root, "records.jsonl")
    LR = {r["idx"]: r for r in load_jsonl(jp) if "rank" in r} if os.path.exists(jp) else {}
    recs, g1 = ctx["recs"], ctx["g1"]
    idx = [r["idx"] for r in recs if r["idx"] in LR]
    aff = np.array([ctx["kl_pj"][i] > 0.1 for i, r in enumerate(recs) if r["idx"] in LR])
    ranks = [int(k[2:]) for k in next(iter(LR.values()))["rank"] if k.startswith("KV")] if LR else []
    kl = {r: np.array([LR[i]["rank"][f"KV{r}"]["kl"] for i in idx]) for r in ranks}
    g1c = {rule: {k: np.array([g1[i]["recv"]["judger"]["keep_curves_Z_P"][rule][str(k)]["kl"] for i in idx]) for k in KS} for rule in ("top_delta", "random", "last_k", "top_attn")}
    fig, axs = plt.subplots(1, 3, figsize=(12.6, 3.8))
    md = ["## Nén hạng thấp Z_P (fig7)\n",
          "Thay ma trận K và V của Z_P (40 × 1024, mỗi lớp) bằng xấp xỉ hạng r tốt nhất (SVD cắt cụt, tối ưu theo chuẩn Frobenius). Bộ nhớ mỗi ma trận: r·(40+1024) số ≈ 1,04·r token. "
          "KL của Judger trên 40 token trả lời so với cache đầy đủ; Z_C, Z_R giữ nguyên. Giữ-k-token (G1) so ở cùng bộ nhớ (hạng r ≈ k token).\n"]
    if not len(idx) or not aff.any():
        md.append("(chưa có dữ liệu `explain_lowrank`)\n")
        return fig, md
    ax = axs[0]
    for lab, d, col, ls in (("random", g1c["random"], "#999999", "--"), ("last_k", g1c["last_k"], "#999999", ":"), ("giữ top-k theo attention", g1c["top_attn"], C["C"], "-"),
                            ("oracle top-Δ", g1c["top_delta"], C["R"], "-")):
        y = [d[k][aff].mean() for k in KS]
        ax.plot(KS, y, color=col, ls=ls, lw=2, marker="o", ms=4)
        ax.annotate(lab, (KS[-1], y[-1]), textcoords="offset points", xytext=(5, 0), fontsize=8, va="center", color=INK)
    ym = [kl[r][aff].mean() for r in ranks]
    ax.plot([1.04 * r for r in ranks], ym, color=C["P"], lw=2.2, marker="o", ms=4)
    ax.annotate("nén hạng thấp (r)", (1.04 * ranks[-1], ym[-1]), textcoords="offset points", xytext=(-6, 14), ha="right", fontsize=8, va="center", color=INK)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xticks([1, 2, 4, 8, 16, 32], ["1", "2", "4", "8", "16", "32"])
    ax.set_xlim(0.9, 90)
    ax.set_xlabel("bộ nhớ tương đương (số token trên 40)")
    ax.set_ylabel("KL trung bình (nat/token)")
    ax.set_title(f"Cùng bộ nhớ: KL của Judger ({int(aff.sum())} câu bị ảnh hưởng)", loc="left", fontsize=10)
    ax.grid(color=GRID, lw=0.7)
    ax.set_axisbelow(True)
    ax = axs[1]
    shown = [r for r in (4, 8, 16, 24) if r in kl]
    for xi, r in enumerate(shown):
        v = np.maximum(kl[r][aff], 1e-4)
        jit = (np.random.default_rng(xi).random(len(v)) - 0.5) * 0.3
        ax.scatter(xi + jit, v, s=14, color=C["P"], alpha=0.7, lw=0)
        ax.hlines(np.median(v), xi - 0.3, xi + 0.3, color=INK, lw=2)
    ax.axhline(0.05, color=INK2, lw=0.8, ls="--")
    ax.annotate("ngưỡng 0,05 (H1b)", (len(shown) - 0.5, 0.05), textcoords="offset points", xytext=(-4, 4), ha="right", fontsize=8, color=INK2)
    ax.set_yscale("log")
    ax.set_xticks(range(len(shown)), [f"r = {r}" for r in shown])
    ax.set_ylabel("KL (từng câu)")
    ax.set_title("Phân bố theo câu (vạch = trung vị)", loc="left", fontsize=10)
    ax.grid(axis="y", color=GRID, lw=0.7)
    ax.set_axisbelow(True)
    ax = axs[2]
    ek = [np.mean([LR[i]["rank"][f"KV{r}"]["err_k"] for i in idx]) for r in ranks]
    ev = [np.mean([LR[i]["rank"][f"KV{r}"]["err_v"] for i in idx]) for r in ranks]
    ax.plot(ranks, ek, color=C["C"], lw=2, marker="o", ms=4)
    ax.plot(ranks, ev, color=C["P"], lw=2, marker="o", ms=4)
    ax.annotate("K", (ranks[-1], ek[-1]), textcoords="offset points", xytext=(5, 0), fontsize=8, color=INK, va="center")
    ax.annotate("V", (ranks[-1], ev[-1]), textcoords="offset points", xytext=(5, 0), fontsize=8, color=INK, va="center")
    ax.set_yscale("log")
    ax.set_xlim(0, ranks[-1] + 4)
    ax.set_xlabel("hạng r")
    ax.set_ylabel("phần năng lượng bị bỏ (1 − Σσ²₁..r / Σσ²)")
    ax.set_title("Sai số tái tạo K, V (TB trên các lớp)", loc="left", fontsize=10)
    ax.grid(color=GRID, lw=0.7)
    ax.set_axisbelow(True)
    fig.subplots_adjust(wspace=0.38)
    md += [f"n = {len(idx)} câu, {int(aff.sum())} bị ảnh hưởng. KL trung bình (trung vị) trên câu bị ảnh hưởng; tỉ lệ câu có KL ≤ 0,05:\n",
           "| cách | bộ nhớ (token) | KL TB | KL trung vị | tỉ lệ KL ≤ 0,05 |", "|---|---|---|---|---|"]
    for r in ranks:
        v = kl[r][aff]
        md.append(f"| hạng {r} (K và V) | {1.04 * r:.1f} | {v.mean():.3f} | {np.median(v):.3f} | {np.mean(v <= 0.05):.0%} |")
    for tag, nm in (("V8", "chỉ V hạng 8"), ("K8", "chỉ K hạng 8")):
        v = np.array([LR[i]["rank"][tag]["kl"] for i in idx])[aff]
        md.append(f"| {nm} (ma trận kia giữ nguyên) | {(40 + 1.04 * 8) / 2:.1f} | {v.mean():.3f} | {np.median(v):.3f} | {np.mean(v <= 0.05):.0%} |")
    for nm, d in (("attention giữ top-k", g1c["top_attn"]), ("oracle top-Δ", g1c["top_delta"]), ("last_k", g1c["last_k"]), ("random", g1c["random"])):
        for k in (4, 10, 20):
            v = d[k][aff]
            md.append(f"| {nm}, k={k} | {k} | {v.mean():.3f} | {np.median(v):.3f} | {np.mean(v <= 0.05):.0%} |")
    md.append("")
    if 8 in kl and 12 in kl:
        for r, k in ((8, 10), (12, 10), (16, 20)):
            if r in kl:
                d = kl[r][aff] - g1c["top_attn"][k][aff]
                md.append(f"- hạng {r} ({1.04 * r:.1f} token) − attention giữ top-{k} ({k} token): trung bình {d.mean():+.3f}, trung vị {np.median(d):+.4f}, p hoán vị đổi dấu = {wilcoxon_p(d):.3f} (chưa hiệu chỉnh, khám phá).")
        md.append("")
    return fig, md


FIGS = [("fig1_logit_lens", fig_lens_table), ("fig3_lens_by_step", fig_lens_stats), ("fig2_geometry", fig_geometry),
        ("fig4_judger_reads", fig_judger_reads), ("fig5_influence_vs_attention", fig_influence), ("fig6_spectrum", fig_spectrum), ("fig7_lowrank", fig_lowrank)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=os.path.join(HERE, "runs", "prop", "explain"))
    ap.add_argument("--g1", default=os.path.join(HERE, "runs", "prop", "g1_gsm_mech", "records.jsonl"))
    a = ap.parse_args()
    plt.rcParams.update(STYLE)
    fig_dir = os.path.join(a.root, "figs")
    os.makedirs(fig_dir, exist_ok=True)
    ctx = load(a.root, a.g1)
    md = header(ctx)
    for name, fn in FIGS:
        fig, lines = fn(ctx)
        fig.savefig(os.path.join(fig_dir, name + ".png"), bbox_inches="tight")
        plt.close(fig)
        md += lines
    out = os.path.join(a.root, "EXPLAIN_RESULTS_VI.md")
    open(out, "w", encoding="utf-8").write("\n".join(md))
    print("[written]", out, "n =", ctx["n"], "affected =", int(ctx["aff"].sum()))


if __name__ == "__main__":
    main()
