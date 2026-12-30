"""Functions used by THI_NGHIEM.ipynb: start runs, read results, compare, draw, look at one question.   No model is loaded here; GPU work happens in a separate process."""
import html, json, os, queue, re, subprocess, sys, threading

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from IPython.display import HTML, display
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Rectangle

import bench_stats as B
import loc_stats as LS
from bench_labels import labels
from prop_h5_asym import sentence_spans

HERE = os.path.dirname(os.path.abspath(__file__))
P = lambda p: p if os.path.isabs(p) else os.path.join(HERE, p)
DATA = {"runs/wide/test": "data/wide_test.jsonl", "runs/wide/smoke": "data/wide_find.jsonl", "runs/wide/smoke_1": "data/wide_find.jsonl", "runs/bench/test": "data/bench_test.jsonl"}
DS = {**B.DS, "own": "Tự nhập"}
TEN = {"E1": "E1 (1152 head)", "B": "20 head, hình 7 (B)", "LOC": "20 head, hình 3 (LOC)", "W": "20 head, tập rộng (W)", "full": "Full KV", "none": "Không gửi KV"}
INK, INK2, GRID, GREY = "#191919", "#666666", "#e4e4e4", "#8a8a8a"
SLOT = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17"]
FIXED = {"B": SLOT[0], "E1": SLOT[1], "LOC": SLOT[2], "W": "#6a4ce2"}                      # a configuration keeps its colour in every chart
MARK = {"B": "o", "E1": "s", "LOC": "^", "W": "D"}
BLUES = LinearSegmentedColormap.from_list("b", ["#f4f8fd", "#cce3fd", "#6aabf1", "#257de0", "#0e3d7e"])
DIV = LinearSegmentedColormap.from_list("d", ["#dc3c3d", "#efefef", "#1b64be"])
plt.rcParams.update({"figure.facecolor": "white", "axes.facecolor": "white", "savefig.facecolor": "white", "figure.dpi": 110, "font.family": ["Arial", "DejaVu Sans"], "font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.edgecolor": "#bdbdbd", "text.color": INK, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2, "xtick.major.size": 0, "ytick.major.size": 0,
                     "axes.titlesize": 10, "axes.titleweight": "bold", "axes.titlelocation": "left", "axes.axisbelow": True, "legend.frameon": False})


def lines(p):
    with open(P(p), encoding="utf-8") as f:
        return [json.loads(l) for l in f if l.strip()]


def luu(fig, ten):
    """save a chart to figures/notebook/<ten>.png"""
    d = P("figures/notebook"); os.makedirs(d, exist_ok=True)
    p = os.path.join(d, ten + ".png"); fig.savefig(p, dpi=200, bbox_inches="tight"); print("Đã lưu", p)


# ---------------------------------------------------------------- start runs
def gpu():
    """memory in use on the GPU, in MiB"""
    try:
        o = subprocess.run(["nvidia-smi", "--query-gpu=name,memory.used,memory.total,utilization.gpu,temperature.gpu", "--format=csv,noheader,nounits"], capture_output=True, text=True).stdout.strip().split(", ")
    except FileNotFoundError:
        print("Không tìm thấy nvidia-smi."); return None
    print(f"{o[0]}: đang dùng {o[1]}/{o[2]} MiB, tải {o[3]}%, {o[4]}°C"); return int(o[1])


def chay(*cmd, need_gpu=False):
    """run a python script of this folder and print its output while it works.  Stop button = stop the script too."""
    if need_gpu and (gpu() or 0) > 800:
        raise RuntimeError("GPU đang có chương trình khác dùng. Đợi xong rồi chạy lại (4 GB chỉ đủ cho một thí nghiệm).")
    env = dict(os.environ, HF_HOME=os.path.join(os.path.dirname(os.path.dirname(HERE)), ".latentmas_test", "hf"), HF_HUB_OFFLINE="1", PYTHONIOENCODING="utf-8", PYTHONDONTWRITEBYTECODE="1", PYTHONUNBUFFERED="1")
    env.pop("MPLBACKEND", None)
    p = subprocess.Popen([sys.executable, *map(str, cmd)], cwd=HERE, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, encoding="utf-8", errors="replace")
    tail, q = [], queue.Queue()                              # a thread reads the output, so that the Stop button works at once on Windows
    threading.Thread(target=lambda: [q.put(l) for l in p.stdout] and None or q.put(None), daemon=True).start()
    try:
        while True:
            try:
                l = q.get(timeout=.3)
            except queue.Empty:
                continue
            if l is None:
                break
            tail = (tail + [l])[-25:]
            if l.strip() and "Loading checkpoint" not in l and "Warning" not in l:
                print(l, end="")
        p.wait()
    except KeyboardInterrupt:
        p.terminate(); p.wait(); print("Đã dừng. Chạy lại ô này để làm tiếp từ question chưa xong."); return
    if p.returncode:
        raise RuntimeError("Script báo lỗi:\n" + "".join(tail))


def heads(name=None):
    """the frozen head lists: LOC (figure 3), B (figure 7), W (wide set)"""
    g = lambda p, k: json.load(open(P(p)))[k]
    h = {"LOC": g("runs/loc/heads.json", "heads"), "B": g("runs/bench/heads.json", "B"), "W": g("runs/wide/heads.json", "W")}
    return h[name] if name else h


def thu_nhanh(ten, heads, budgets=(10, 25), n_per_dataset=10, data="data/wide_find.jsonl", none=True):
    """run a small experiment into runs/quick/<ten> and return its folder"""
    if not re.fullmatch(r"[\w-]+", ten):
        raise ValueError("Tên thí nghiệm chỉ dùng chữ, số, _ và -")
    for m, v in heads.items():
        if m in ("E1", "full", "none") or "@" in m:
            raise ValueError(f"Đừng đặt tên danh sách head là {m!r}: tên này đã được dùng.")
        if not v or not all(0 <= l < 36 and 0 <= h < 32 for l, h in v):
            raise ValueError(f"{m}: layer phải từ 0 đến 35, head từ 0 đến 31")
    if not all(isinstance(b, int) and 0 < b <= 100 for b in budgets):
        raise ValueError("budgets phải là số nguyên từ 1 đến 100, ví dụ (10, 25)")
    out = f"runs/quick/{ten}"; cp = P(out + "/config.json"); os.makedirs(P(out), exist_ok=True)
    c = dict(data=data, n_per_dataset=n_per_dataset, budgets=list(budgets), heads={m: [list(map(int, x)) for x in v] for m, v in heads.items()}, none=none)
    if os.path.exists(cp):
        old = json.load(open(cp, encoding="utf-8"))
        if {**old, "n_per_dataset": 0} != {**c, "n_per_dataset": 0}:
            raise RuntimeError(f"{out} đã có kết quả với cấu hình khác. Hãy đặt tên khác để không lẫn kết quả.")
    json.dump(c, open(cp, "w", encoding="utf-8"), indent=1)
    chay("quick_run.py", "--out", out, need_gpu=True)
    return out


def hoi_rieng(ten, question, doan_van, dap_an, heads, budgets=(10, 25)):
    """one question of your own on your own passage"""
    data = f"runs/quick/{ten}/question.jsonl"; it = dict(id="own-1", dataset="own", question=question.strip(), database=doan_van.strip(), gold=[dap_an] if isinstance(dap_an, str) else list(dap_an), facts=[], meta={"type": "own"})
    if os.path.exists(P(data)) and lines(data) != [it]:
        raise RuntimeError(f"runs/quick/{ten} đã chứa một question khác. Hãy đặt tên khác.")
    os.makedirs(P(f"runs/quick/{ten}"), exist_ok=True)
    with open(P(data), "w", encoding="utf-8") as f:
        f.write(json.dumps(it, ensure_ascii=False) + "\n")
    return thu_nhanh(ten, heads, budgets, None, data)


# ---------------------------------------------------------------- read results
class Run:
    """rows: raw records by id;  df: one line per question and configuration"""
    def __init__(self, path):
        self.path = path.replace("\\", "/").rstrip("/")
        cp = P(self.path + "/config.json")
        data = json.load(open(cp, encoding="utf-8"))["data"] if os.path.exists(cp) else DATA.get(self.path, "data/wide_find.jsonl")
        self.items = {i["id"]: i for i in lines(data)}
        self.rows, out = {}, []
        for r in lines(self.path + "/records.jsonl"):
            it = self.items[r["id"]]; r["lab"] = labels(it if it["facts"] else {**it, "dataset": "hotpot"}, r["sents"]); self.rows[r["id"]] = r
            t = it.get("meta", {}).get("type", ""); t = t[:4] if r["dataset"] == "musique" else t
            for c, v in r["cond"].items():
                m, _, b = c.partition("@"); s = set(v["sent"])
                out.append(dict(id=r["id"], bo=DS[r["dataset"]], loai=t, cau_hinh=c, cach_chon=m, budget=int(b) if b else np.nan, kv=100 * (r["n_prefix"] + v["tokens"]) / (r["n_prefix"] + r["db_tokens"]),
                                do_phu=100 * B.cover(r, s) if r["lab"]["facts"] else np.nan, giu_cau_dap_an=100 * B.hit(r, s, "string"), em=100 * v["em"], f1=100 * v["f1"], tra_loi=v["pred"], dap_an=" | ".join(r["gold"]), question=r["question"]))
        self.df = pd.DataFrame(out)
        print(f"{self.path}: {len(self.rows)} question, {self.df.cau_hinh.nunique()} cấu hình")

    def H(self, id):
        with np.load(P(f"{self.path}/arr/{id}.npz")) as z:
            return z["H"]

    def head_lists(self):
        cp = P(self.path + "/config.json")
        if os.path.exists(cp):
            return json.load(open(cp, encoding="utf-8"))["heads"]
        return heads() if "wide" in self.path else {m: json.load(open(P("runs/bench/heads.json")))[m] for m in "ABC"}


METRIC = {"kv": "KV gửi (%)", "do_phu": "Độ phủ bằng chứng (%)", "giu_cau_dap_an": "Giữ câu có đáp án (%)", "em": "EM (%)", "f1": "F1 (%)"}


def bang(run, theo=None):
    """mean of every metric per configuration;  theo='bo' or 'loai' splits EM by dataset or question type"""
    order = list(dict.fromkeys(run.df.cau_hinh))
    if theo is None:
        t = run.df.groupby("cau_hinh", sort=False)[list(METRIC)].mean().loc[order].rename(columns=METRIC)
    else:
        t = run.df.pivot_table(index="cau_hinh", columns=theo, values="em", sort=False).loc[order]
        t.columns = [f"{c} (n={run.df[run.df[theo] == c].id.nunique()})" for c in t.columns]; t.columns.name = "EM (%)"
    t.index.name = "Cấu hình"
    return t.round(1)


def so_sanh(run, a, b, chi_so=("em", "do_phu")):
    """paired comparison a − b on the same questions"""
    out = []
    for m in chi_so:
        w = run.df.pivot(index="id", columns="cau_hinh", values=m) / 100
        for c in (a, b):
            if c not in w:
                raise ValueError(f"Không có cấu hình {c!r}. Các cấu hình: {', '.join(w)}")
        bo = run.df.drop_duplicates("id").set_index("id").bo.loc[w.index].to_numpy()
        for g in ["Tất cả", *dict.fromkeys(bo)] if len(set(bo)) > 1 else ["Tất cả"]:
            k = np.ones(len(w), bool) if g == "Tất cả" else bo == g
            x, y = w[a].to_numpy(float)[k], w[b].to_numpy(float)[k]; ok = ~np.isnan(x) & ~np.isnan(y)
            if not ok.any():
                continue
            d, ci, win, lose, p = B.paired(x, y, bo[k], m == "em")
            out.append({"Chỉ số": METRIC[m], "Bộ": g, "Số question": int(ok.sum()), a: 100 * x[ok].mean(), b: 100 * y[ok].mean(), "Chênh lệch": d, "KTC 95% dưới": ci[0], "KTC 95% trên": ci[1], f"{a} hơn": win, f"{b} hơn": lose, "p": p})
    t = pd.DataFrame(out)
    return t.round({c: 1 for c in t.columns if c not in ("p",)}).round({"p": 4})


# ---------------------------------------------------------------- charts
def _color(ms):
    free = [c for c in SLOT if c not in [FIXED[m] for m in ms if m in FIXED]]; new = [m for m in ms if m not in FIXED]
    if len(new) > len(free):
        raise ValueError("Tối đa 6 cách chọn trong một hình. Hãy chọn bớt bằng cach_chon=[...]")
    return {**{m: FIXED[m] for m in ms if m in FIXED}, **dict(zip(new, free))}


def ve_duong_cong(run, chi_so="em", cach_chon=None):
    """quality against the KV that is really sent, one panel per dataset"""
    d = run.df; ms = cach_chon or [m for m in dict.fromkeys(d.cach_chon) if m not in ("full", "none", "gold")]; col = _color(ms)
    bos = list(dict.fromkeys(d.bo)); fig, ax = plt.subplots(1, len(bos), figsize=(4.4 * len(bos) + .4, 3.6), sharey=True, squeeze=False, layout="constrained")
    for x, g in zip(ax[0], bos):
        e = d[d.bo == g]
        for m in ms:
            q = e[e.cach_chon == m].groupby("budget")[["kv", chi_so]].mean()
            x.plot(q.kv, q[chi_so], color=col[m], marker=MARK.get(m, "o"), ms=7, lw=2, mec="white", mew=1, label=TEN.get(m, m))
        f = e[e.cau_hinh == "full"][chi_so].mean()
        x.axhline(f, color=GREY, lw=1.2, ls=(0, (4, 3))); x.annotate(f"Full KV: {f:.1f}", (1, f), xycoords=("axes fraction", "data"), xytext=(0, 4), textcoords="offset points", ha="right", color=INK2, fontsize=8.5)
        x.set(title=f"{g} (n={e.id.nunique()})", xlabel=METRIC["kv"]); x.grid(axis="y", color=GRID, lw=.7); x.spines["left"].set_visible(False); x.margins(x=.12, y=.12); x.xaxis.set_major_locator(plt.MaxNLocator(6, integer=True))
    ax[0][0].set_ylabel(METRIC[chi_so]); fig.legend(*ax[0][0].get_legend_handles_labels(), loc="outside lower center", ncol=min(3, len(ms)))
    plt.show(); return fig


def ve_chenh_lech(run, so_voi="E1", chi_so="em"):
    """difference to one method with its 95% interval"""
    d = run.df; ms = [m for m in dict.fromkeys(d.cach_chon) if m not in ("full", "none", "gold", so_voi)]; rows = []
    for b in sorted(d.budget.dropna().astype(int).unique()):
        for m in ms:
            for _, r in so_sanh(run, f"{m}@{b}", f"{so_voi}@{b}", (chi_so,)).iterrows():
                rows.append((b, m, r["Bộ"], r["Chênh lệch"], r["KTC 95% dưới"], r["KTC 95% trên"]))
    t = pd.DataFrame(rows, columns=["b", "m", "g", "d", "lo", "hi"]); gs = list(dict.fromkeys(t.g)); col = _color(ms)
    fig, ax = plt.subplots(1, len(gs), figsize=(2.9 * len(gs) + 1.6, .36 * len(t) / len(gs) + 1.5), sharex=True, sharey=True, squeeze=False, layout="constrained")
    for x, g in zip(ax[0], gs):
        q = t[t.g == g].reset_index(drop=True)
        x.axvline(0, color=INK2, lw=1)
        for i, r in q.iterrows():
            x.plot([r.lo, r.hi], [i, i], color=col[r.m], lw=2, solid_capstyle="round"); x.plot(r.d, i, MARK.get(r.m, "o"), color=col[r.m], ms=8, mec="white", mew=1)
            x.annotate(f"{r.d:+.1f}", (r.hi, i), xytext=(5, 0), textcoords="offset points", va="center", fontsize=8.5)
        x.set(title=g, yticks=range(len(q)), yticklabels=[f"{m} · budget {b}%" for m, b in zip(q.m, q.b)]); x.grid(axis="x", color=GRID, lw=.7); x.spines["left"].set_visible(False); x.margins(x=.18)
    ax[0][0].invert_yaxis(); fig.supxlabel(f"Chênh lệch {METRIC[chi_so].replace(' (%)', '')} so với {TEN.get(so_voi, so_voi)}, điểm · vạch ngang: khoảng tin cậy 95%", fontsize=8.5, color=INK2)
    plt.show(); return fig


LOI = ["Đúng", "Sai, đã gửi đủ bằng chứng", "Sai, gửi thiếu một phần", "Sai, không gửi câu bằng chứng nào"]


def loi(run):
    """share of questions per outcome: right, or wrong with all / part / none of the evidence sent"""
    d = run.df.dropna(subset="do_phu")
    k = np.where(d.em == 100, LOI[0], np.where(d.do_phu == 100, LOI[1], np.where(d.do_phu > 0, LOI[2], LOI[3])))
    t = pd.crosstab(d.cau_hinh, k, normalize="index").reindex(index=list(dict.fromkeys(d.cau_hinh)), columns=LOI).fillna(0) * 100
    t.index.name = "Cấu hình"; t.columns.name = None
    return t.round(1)


def ve_loi(run, cau_hinh=None):
    t = loi(run).drop(index="none", errors="ignore"); t = t.loc[cau_hinh] if cau_hinh else t
    fig, ax = plt.subplots(figsize=(8.6, .38 * len(t) + 1.3), layout="constrained"); left = np.zeros(len(t))
    for c, f, ink in zip(LOI, ["#dcdcdc", "#84b9f3", "#338ced", "#1757ac"], [INK, INK, "white", "white"]):
        ax.barh(range(len(t)), t[c], left=left, height=.68, color=f, ec="white", lw=1.6, label=c)
        for i, v in enumerate(t[c]):
            if v >= 5:
                ax.text(left[i] + v / 2, i, f"{v:.0f}", ha="center", va="center", color=ink, fontsize=8.5)
        left += t[c].to_numpy()
    ax.set(yticks=range(len(t)), yticklabels=t.index, xlim=(0, 100), xlabel="Phần trăm question"); ax.invert_yaxis(); ax.spines[["left", "bottom"]].set_visible(False)
    fig.legend(*ax.get_legend_handles_labels(), loc="outside upper left", ncol=2, fontsize=8.5); plt.show(); return fig


def ve_head(scores, chon=(), ten="Điểm head: trung bình 1/hạng của câu bằng chứng"):
    """36 × 32 map of one number per head; the boxes mark the heads in `chon`"""
    s = np.asarray(scores).reshape(36, 32); fig, ax = plt.subplots(figsize=(8.2, 5), layout="constrained")
    im = ax.pcolormesh(np.arange(37) - .5, np.arange(33) - .5, s.T, cmap=BLUES, ec="white", lw=.7)
    for l, h in chon:
        ax.add_patch(Rectangle((l - .5, h - .5), 1, 1, fill=False, ec=SLOT[1], lw=2))
    ax.set(xlabel="Layer", ylabel="Head", xticks=range(0, 36, 5), yticks=range(0, 32, 5), title=f"Ô viền cam: {len(chon)} head được chọn" if len(chon) else ""); [v.set_visible(False) for v in ax.spines.values()]
    cb = fig.colorbar(im, ax=ax, pad=.02, aspect=35); cb.outline.set_visible(False); cb.set_label(ten); plt.show(); return fig


# ---------------------------------------------------------------- one question
def tim(run, dung, sai, n=10):
    """questions that configuration `dung` gets right and `sai` gets wrong"""
    w = run.df.pivot(index="id", columns="cau_hinh", values="em"); ids = w.index[(w[dung] == 100) & (w[sai] == 0)]
    d = run.df.set_index(["id", "cau_hinh"]); print(f"{len(ids)} question: {dung} đúng, {sai} sai" + (f". Hiện {n} câu đầu." if len(ids) > n else ""))
    return pd.DataFrame([{"id": i, "Bộ": d.loc[(i, sai), "bo"], "Question": d.loc[(i, sai), "question"], "Đáp án": d.loc[(i, sai), "dap_an"], f"{sai} trả lời": d.loc[(i, sai), "tra_loi"]} for i in ids[:n]])


def _scores(run, id):
    r = run.rows[id]; S = LS.head_scores(dict(H=run.H(id), L=np.array(r["lens"], float)), 1, True)
    return r, S


def xem(run, id, cau_hinh=None):
    """the passage sentence by sentence: evidence, answer string, and which configuration sent it"""
    r = run.rows[id]; it = run.items[id]; sp = sentence_spans(it["database"]); e = html.escape
    cs = cau_hinh or [c for c in r["cond"] if c not in ("full", "none", "gold")]; pos = {c: set(r["cond"][c]["sent"]) for c in cs}
    td = 'style="padding:4px 8px;border-bottom:1px solid #e4e4e4;text-align:{};color:#191919;background:{}"'
    ans = "".join(f"<tr><td {td.format('left', '#fff')}>{e(c)}</td><td {td.format('left', '#fff')}>{e(str(v['pred']))}</td><td {td.format('left', '#fff')}>{'✓ đúng' if v['em'] else '✗ sai'}</td><td {td.format('right', '#fff')}>{100*(r['n_prefix']+v['tokens'])/(r['n_prefix']+r['db_tokens']):.0f}%</td></tr>"
                  for c, v in r["cond"].items() if c in cs or c in ("full", "none"))
    body = ""
    for i, s in enumerate(r["sents"]):
        ev, st = r["lab"]["evidence"][i], r["lab"]["string"][i]; bg = "#fff4d6" if ev else "#fff"
        body += f"<tr><td {td.format('right', bg)}>{i}</td><td {td.format('left', bg)}>{e(it['database'][slice(*sp[s])])}</td><td {td.format('left', bg)}>{'bằng chứng' if ev else ''}{'<br>' if ev and st else ''}{'có đáp án' if st else ''}</td><td {td.format('right', bg)}>{r['lens'][i]}</td>" + "".join(f"<td {td.format('center', '#cce3fd' if i in pos[c] else bg)}>{'gửi' if i in pos[c] else ''}</td>" for c in cs) + "</tr>"
    th = lambda *x: "<tr>" + "".join(f'<th style="padding:4px 8px;text-align:left;color:#666;background:#fff;border-bottom:1px solid #999">{e(v)}</th>' for v in x) + "</tr>"
    display(HTML(f'<div style="background:#fff;color:#191919;padding:12px;overflow-x:auto"><p style="margin:0 0 4px"><b>Question:</b> {e(r["question"])}</p><p style="margin:0 0 10px"><b>Đáp án:</b> {e(" | ".join(r["gold"]))} &nbsp; <span style="color:#666">{e(id)}</span></p>'
                 f'<table style="border-collapse:collapse;margin-bottom:14px">{th("Cấu hình", "Receiver trả lời", "Kết quả", "KV gửi")}{ans}</table><table style="border-collapse:collapse">{th("#", "Câu văn", "Nhãn", "Token", *cs)}{body}</table></div>'))


def ve_attention(run, id, cach_chon="B"):
    """z-score of every sentence on each of the chosen heads"""
    hl = run.head_lists()[cach_chon]; r, S = _scores(run, id); Z = S[[l * 32 + h for l, h in hl]]; Z = (Z - Z.mean(1, keepdims=True)) / (Z.std(1, keepdims=True) + 1e-12)
    o = np.argsort(-Z.mean(0), kind="stable"); v = max(1.0, np.abs(Z).max()); it = run.items[id]; sp = sentence_spans(it["database"])
    fig, ax = plt.subplots(figsize=(.27 * len(hl) + 6.4, .29 * len(o) + 1.5), layout="constrained")
    im = ax.pcolormesh(np.arange(len(hl) + 1) - .5, np.arange(len(o) + 1) - .5, Z[:, o].T, cmap=DIV, vmin=-v, vmax=v, ec="white", lw=.8)
    txt = [re.sub(r"\s+", " ", it["database"][slice(*sp[r["sents"][i]])]).replace("$", r"\$") for i in o]
    ax.set(yticks=range(len(o)), yticklabels=[("★ " if r["lab"]["evidence"][i] else "") + f"{i}: " + (t[:46] + "…" if len(t) > 47 else t) + f"  ({Z.mean(0)[i]:+.2f})" for i, t in zip(o, txt)], xticks=range(len(hl)))
    ax.set_xticklabels([f"L{l}H{h}" for l, h in hl], rotation=90); ax.invert_yaxis(); [s.set_visible(False) for s in ax.spines.values()]
    ax.set_title(f"Câu xếp theo điểm cuối của {cach_chon} · ★ = câu bằng chứng · số trong ngoặc = điểm cuối", fontsize=9); cb = fig.colorbar(im, ax=ax, pad=.02, aspect=30); cb.outline.set_visible(False); cb.set_label("Điểm đã chuẩn hóa (z)")
    plt.show(); return fig


# ---------------------------------------------------------------- choose heads again
def tim_head(run_path, data, n_head=20, n_question=None, nhan="evidence"):
    """choose heads from saved attention.  nhan: 'evidence' or 'string'.  returns (score of all 1152 heads, chosen heads)"""
    items = {i["id"]: i for i in lines(data)}; per = {}
    for r in lines(run_path + "/records.jsonl"):
        g = per.setdefault(r["dataset"], [])
        if n_question and len(g) >= n_question:
            continue
        lab = labels(items[r["id"]], r["sents"])[nhan]
        if any(lab):
            with np.load(P(f"{run_path}/arr/{r['id']}.npz")) as z:
                g.append(LS.rr_heads(LS.head_scores(dict(H=z["H"], L=np.array(r["lens"], float)), 1, True), np.array(lab)))
    s = np.mean([np.mean(v, 0) for v in per.values()], 0); top = np.argsort(-s, kind="stable")[:n_head]
    print("Số question dùng:", {DS[k]: len(v) for k, v in per.items()})
    return s, [[int(i // 32), int(i % 32)] for i in top]
