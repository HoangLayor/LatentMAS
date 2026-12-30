"""Statistics and verdicts for the proposed-method study.  Reads runs/prop/<stage>/records.jsonl (or feats.npz), applies the thresholds of
PROPOSAL_PREREG_VI.md unchanged, writes runs/prop/PROPOSAL_RESULTS_VI.md.  Any stage whose file is missing or empty is skipped.

usage:  python prop_stats.py [--root runs/prop] [--out runs/prop/PROPOSAL_RESULTS_VI.md]
"""
import argparse, os, sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from prop_common import (np, json, math, boot_ci, boot_ratio_ci, binom_two_sided, mcnemar, wilcoxon_p, holm, ridge_cv, load_jsonl, fmt_ci, gini, spearman, mean)  # noqa: E402

AFF = 0.1            # a question is "affected" when cutting the whole region moves the next-token distribution by more than this (nats/token)
EDGE_J = {"Z_P": "P->J", "Z_C": "C->J", "Z_R": "R->J"}


def table(head, rows):
    out = ["| " + " | ".join(head) + " |", "|" + "|".join("---" for _ in head) + "|"]
    out += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    return "\n".join(out) + "\n"


def f3(x, nd=3):
    return "—" if x is None or (isinstance(x, float) and math.isnan(x)) else f"{x:.{nd}f}"


def ok(b):
    return "ĐÚNG" if b else "SAI"


# ============================================================================== G1: H0, H1, E2, E5a, E5c
def sec_g1(path, P, V):
    recs = [r for r in load_jsonl(path) if "recv" in r and r["recv"].get("judger", {}).get("edges")]
    if not recs:
        return ""
    n = len(recs)
    L = [f"## G1 — cơ chế trên GSM8K (Qwen3-4B nf4, m = 40, n = {n} câu)\n"]
    # ---------------------------------------------------------------- H0
    rows, edges_into_j = [], {}
    for rname, enames in (("critic", ["P->C"]), ("refiner", ["P->R", "C->R"]), ("judger", ["P->J", "C->J", "R->J"])):
        for en in enames:
            rs = [r["recv"][rname]["edges"][en] for r in recs if en in r["recv"].get(rname, {}).get("edges", {})]
            if not rs:
                continue
            kz = [x["Z"]["kl"] for x in rs]; kp = [x["P"]["kl"] for x in rs]; kb = [x["both"]["kl"] for x in rs]; kr = [x["randP"]["kl"] for x in rs]
            fz = [x["Z"]["flip"] for x in rs]
            ratio = boot_ratio_ci(kz, kr)
            aff = boot_ci([float(v > AFF) for v in kz])
            h0 = ratio[0] >= 3 and ratio[1] > 1 and aff[0] >= 0.10
            pv = wilcoxon_p(np.array(kz) - np.array(kr))
            if rname == "judger":
                edges_into_j[en] = pv
                P["H0 " + en] = pv
            V["H0 " + en] = (h0, f"tỉ số {ratio[0]:.1f} [{ratio[1]:.1f}, {ratio[2]:.1f}], affected {aff[0]*100:.0f}%")
            rows.append([en, len(rs), f"{np.mean(kz):.3f}", f"{np.median(kz):.3f}", f"{np.mean(kp):.3f}", f"{np.mean(kb):.3f}", f"{np.mean(kr):.3f}",
                         f"{ratio[0]:.1f} [{ratio[1]:.1f}, {ratio[2]:.1f}]", f"{aff[0]*100:.0f}% [{aff[1]*100:.0f}, {aff[2]*100:.0f}]", f"{np.mean(fz)*100:.1f}%", f"{pv:.3f}", ok(h0)])
    L.append("### H0 — receiver có dùng latent không (E1)\n")
    L.append("KL = nat/token trên 40 token đầu của câu trả lời của receiver; cột *tỉ số* = KL(bỏ Z_S) / KL(bỏ 40 token ngẫu nhiên của P_S), CI bootstrap 95%; *affected* = % câu có KL(bỏ Z_S) > 0,1; p = hoán vị đổi dấu cho KL(Z_S) − KL(ngẫu nhiên) (chưa hiệu chỉnh). Ngưỡng H0: tỉ số ≥ 3, cận dưới > 1, affected ≥ 10%.\n")
    L.append(table(["cạnh", "n", "KL bỏ Z_S", "trung vị", "KL bỏ P_S", "KL bỏ cả hai", "KL ngẫu nhiên", "tỉ số [CI]", "affected [CI]", "flip token", "p", "H0"], rows))
    # ---------------------------------------------------------------- E2 shares
    rows = []
    for rname in ("critic", "refiner", "judger"):
        rs = [r["recv"][rname]["share"] for r in recs if "share" in r["recv"].get(rname, {})]
        if rs:
            keys = [k for k in rs[0] if all(k in x for x in rs)]
            rows.append([rname] + [f"{k}={np.mean([x[k] for x in rs])*100:.1f}%" for k in keys])
    L.append("### E2 — khối lượng attention của receiver theo vùng (trung bình qua layer/head/token truy vấn)\n")
    for r in rows:
        L.append(f"- **{r[0]}**: " + ", ".join(r[1:]))
    L.append("")
    # ---------------------------------------------------------------- H1
    rows, h1a_all = [], []
    for z, en in EDGE_J.items():
        sel = [r for r in recs if en in r["recv"]["judger"]["edges"] and r["recv"]["judger"]["edges"][en]["Z"]["kl"] > AFF and z in r["recv"]["judger"].get("delta", {})]
        allr = [r for r in recs if z in r["recv"]["judger"].get("delta", {})]
        if not sel:
            rows.append([z, len(allr), 0, "—", "—", "—", "—", "—"])
            continue
        sh, gi, rho, th = [], [], [], []
        for r in sel:
            d = np.array(r["recv"]["judger"]["delta"][z]); a = np.array(r["recv"]["judger"]["att"][z])
            if d.sum() <= 0:
                continue
            sh.append(float(np.sort(d)[::-1][:10].sum() / d.sum()))
            gi.append(gini(d)); rho.append(spearman(a, d))
            m3 = len(d) // 3
            th.append([d[:m3].sum() / d.sum(), d[m3:2 * m3].sum() / d.sum(), d[2 * m3:].sum() / d.sum()])
        med = boot_ci(sh, stat=np.median)
        h1a = med[0] >= 0.70
        if z == "Z_P":
            V["H1a (Z_P)"] = (h1a, f"trung vị {med[0]*100:.0f}% [{med[1]*100:.0f}, {med[2]*100:.0f}] (n affected = {len(sh)})")
        rows.append([z, len(allr), len(sh), f"{med[0]*100:.0f}% [{med[1]*100:.0f}, {med[2]*100:.0f}]", f"{np.mean(gi):.2f}", f"{np.nanmean(rho):+.2f}",
                     " / ".join(f"{np.mean([t[i] for t in th])*100:.0f}" for i in range(3)), ok(h1a)])
    L.append("### H1 — có thưa không (E3, Judger, Δ_j leave-one-out)\n")
    L.append("Trên các câu *affected* của vùng đó. *Top-10 share* = phần ΣΔ nằm ở 10 vị trí (25%) có Δ lớn nhất (ngưỡng ≥ 70% theo trung vị). *Thirds* = % ΣΔ ở 1/3 đầu / giữa / cuối (H4).\n")
    L.append(table(["vùng", "n câu", "n affected", "top-10 share trung vị [CI]", "Gini Δ", "ρ(attn, Δ)", "thirds %", "H1(a)"], rows))
    # keep curves
    kc = [r["recv"]["judger"]["keep_curves_Z_P"] for r in recs if "keep_curves_Z_P" in r["recv"]["judger"]]
    affmask = [r["recv"]["judger"]["edges"]["P->J"]["Z"]["kl"] > AFF for r in recs if "keep_curves_Z_P" in r["recv"]["judger"]]
    if kc:
        rows = []
        rules = ["top_delta", "top_attn", "last_k", "first_k", "stride", "random"]
        for rule in rules:
            row = [rule]
            for k in ("1", "4", "10", "20"):
                v = np.array([c[rule][k]["kl"] for c in kc])
                va = v[np.array(affmask)] if any(affmask) else np.array([])
                row.append(f"{v.mean():.3f} / {np.median(v):.3f}" + (f" ‖ {va.mean():.3f} / {np.median(va):.3f}" if len(va) else ""))
            rows.append(row)
        L.append(f"**Đường cong giữ top-k** (Z_P của Judger; các vị trí còn lại bị che). Mỗi ô: KL trung bình / trung vị trên tất cả {len(kc)} câu ‖ trên {int(sum(affmask))} câu affected.\n")
        L.append(table(["luật", "k=1", "k=4", "k=10 (25%)", "k=20 (50%)"], rows))
        td = np.array([c["top_delta"]["10"]["kl"] for c in kc]); rd = np.array([c["random"]["10"]["kl"] for c in kc])
        am = np.array(affmask)
        if am.sum() >= 3:
            p = wilcoxon_p(td[am] - rd[am])
            P["H1b top_delta vs random @10"] = p
            h1b = np.median(td[am]) <= 0.05 and td[am].mean() < rd[am].mean()
            V["H1b (Z_P, k=10)"] = (h1b, f"KL trung vị top-Δ = {np.median(td[am]):.3f} (≤ 0,05?), TB top-Δ {td[am].mean():.3f} so với random {rd[am].mean():.3f}")
            L.append(f"H1(b) trên {int(am.sum())} câu affected: KL top-Δ@10 trung vị {np.median(td[am]):.3f}, trung bình {td[am].mean():.3f}; random@10 trung bình {rd[am].mean():.3f}; p = {p:.4f} (chưa hiệu chỉnh) → **{ok(h1b)}**\n")
    # ---------------------------------------------------------------- E5a swap
    sw = [(np.array(r["recv"]["judger"]["swapV_Z_P"]), np.array(r["recv"]["judger"]["delta"]["Z_P"])) for r in recs
          if "swapV_Z_P" in r["recv"]["judger"] and r["recv"]["judger"]["edges"]["P->J"]["Z"]["kl"] > AFF]
    if sw:
        ratios = [s.sum() / max(d.sum(), 1e-9) for s, d in sw]
        rhos = [spearman(s, d) for s, d in sw]
        L.append(f"### E5a — thay *giá trị V* của z_j bằng z_j của câu trước (Judger, Z_P, {len(sw)} câu affected)\n")
        L.append(f"ΣS_j/ΣΔ_j trung vị {np.median(ratios):.2f} (≈ 1: thay nội dung tác động cỡ bỏ hẳn → nội dung được dùng; ≈ 0: chỉ cần có một ô ở đó); trung bình Spearman(S_j, Δ_j) = {np.nanmean(rhos):+.2f}.\n")
    # ---------------------------------------------------------------- E5c
    sims = [r["sim"] for r in recs if "sim" in r]
    if sims:
        rows = []
        for k in sims[0]:
            rows.append([k] + [f"{np.mean([s[k][c] for s in sims]):+.3f}" for c in ("adjacent_early", "adjacent_late", "early_vs_late", "mean_offdiag")])
        L.append("### E5c-lite — độ giống nhau giữa các bước latent của Planner (cos sau khi trừ trung bình)\n")
        L.append(table(["lớp", "kề nhau, 1/3 đầu", "kề nhau, 1/3 cuối", "đầu vs cuối", "trung bình mọi cặp"], rows))
    return "\n".join(L) + "\n"


# ============================================================================== G2: H2, H3
def spearman_safe(a, b):
    return spearman(a, b)


def sec_g2(path, P, V):
    recs = [r for r in load_jsonl(path) if "recv" in r and "critic" in r["recv"] and "delta" in r["recv"]["critic"]]
    if not recs:
        return ""
    L = [f"## G2 — phụ thuộc role (H2) và câu hỏi (H3), cùng cache [P_P, Z_P], n = {len(recs)} câu\n"]
    names = ["critic", "refiner", "judger", "neutral", "critic_para"]
    aff = [r for r in recs if r["recv"]["critic"].get("kl_cut_Z", 0) > AFF and all(x in r["recv"] and "delta" in r["recv"][x] for x in names)]
    L.append(f"Câu *affected* theo prompt critic (KL khi bỏ toàn Z_P > {AFF}): {len(aff)}/{len(recs)}.\n")
    rows = []
    for nm in names:
        ks = [r["recv"][nm]["kl_cut_Z"] for r in recs if nm in r["recv"] and "kl_cut_Z" in r["recv"][nm]]
        sh = [r["recv"][nm]["share"]["Z"] for r in recs if nm in r["recv"] and "share" in r["recv"][nm]]
        rows.append([nm, len(ks), f"{np.mean(ks):.3f}", f"{np.median(ks):.3f}", f"{np.mean([k > AFF for k in ks])*100:.0f}%", f"{np.mean(sh)*100:.1f}%"])
    L.append(table(["receiver (prompt)", "n", "KL bỏ Z_P (TB)", "trung vị", "affected", "attention lên Z_P"], rows))
    if len(aff) >= 5:
        def rho(a, b, key="delta"):
            return [spearman(np.array(r["recv"][a][key]), np.array(r["recv"][b][key])) for r in aff]
        rr = {o: rho("critic", o) for o in ("refiner", "judger", "neutral", "critic_para")}
        ra = {o: rho("critic", o, "att") for o in ("refiner", "judger", "neutral", "critic_para")}
        role = np.nanmean([rr["refiner"], rr["judger"], rr["neutral"]], axis=0)
        noise = np.array(rr["critic_para"])
        diff = noise - role
        ci = boot_ci(diff)
        p = wilcoxon_p(diff)
        P["H2 noise-role"] = p
        h2 = ci[1] > 0
        V["H2"] = (h2, f"ρ_noise − ρ_role = {ci[0]:+.3f} [{ci[1]:+.3f}, {ci[2]:+.3f}] (n = {len(aff)})")
        L.append("### H2 — Spearman giữa các vector Δ_j của hai receiver (trung bình theo câu, CI bootstrap)\n")
        L.append(table(["cặp", "ρ theo Δ_j", "ρ theo attention"],
                       [[f"critic ~ {o}" + (" (nhiễu)" if o == "critic_para" else ""), fmt_ci(boot_ci(rr[o]), 2), fmt_ci(boot_ci(ra[o]), 2)] for o in rr]))
        L.append(f"ρ_role (trung bình critic~refiner/judger/neutral) = {np.nanmean(role):+.3f}; ρ_noise (critic~critic_para) = {np.nanmean(noise):+.3f}; hiệu theo cặp {fmt_ci(ci, 3)}; p = {p:.4f} → **H2 {ok(h2)}** (ủng hộ khi ρ_noise − ρ_role > 0 và CI loại 0).\n")
    # ------------------------------------------------------------ H3: R2 of the prior
    for tgt in ("critic", "judger"):
        rs = [r for r in recs if tgt in r["recv"] and "delta" in r["recv"][tgt] and r["recv"][tgt].get("kl_cut_Z", 0) > AFF]
        if len(rs) < 6:
            continue
        D = np.array([r["recv"][tgt]["delta"] for r in rs])
        sst = ((D - D.mean()) ** 2).sum()
        prior = np.array([(D.sum(0) - D[i]) / (len(D) - 1) for i in range(len(D))])
        r2 = 1 - ((D - prior) ** 2).sum() / sst
        rho_p = [spearman(D[i], prior[i]) for i in range(len(D))]
        V[f"H3 R²_prior ({tgt})"] = (r2 < 0.5, f"R² = {r2:.2f} (n = {len(rs)})")
        L.append(f"**R²_prior ({tgt} prompt, {len(rs)} câu affected)** = {r2:.2f}; Spearman(Δ của câu, prior của các câu khác) trung bình {np.nanmean(rho_p):+.2f}  → ngưỡng H3: R² < 0,5.\n")
    # ------------------------------------------------------------ mask transfer
    for tgt in ("critic", "judger"):
        trs = [(r, r["transfer"][tgt]) for r in recs if tgt in r.get("transfer", {}) and r["recv"][tgt].get("kl_cut_Z", 0) > AFF]
        if len(trs) < 4:
            continue
        for k in (10, 4):
            keys = sorted({kk for _, t in trs for kk in t if kk.endswith(f"@{k}")}, key=lambda s: (s != f"own@{k}", s))
            rows = []
            own = None
            for kk in keys:
                v = [t[kk]["kl"] for _, t in trs if kk in t]
                ids = [i for i, (_, t) in enumerate(trs) if kk in t and f"own@{k}" in t]
                if kk == f"own@{k}":
                    own = {i: trs[i][1][kk]["kl"] for i in ids}
                d = [trs[i][1][kk]["kl"] - trs[i][1][f"own@{k}"]["kl"] for i in ids] if kk != f"own@{k}" else []
                p = wilcoxon_p(d) if d else None
                if tgt == "judger" and k == 10 and kk == f"prev_question@{k}" and d:
                    P["H3 judger prev_question vs own"] = p
                    V["H3 mask câu trước (judger,k=10)"] = (np.mean(d) > 0 and p < 0.05, f"ΔKL = {np.mean(d):+.3f}, p = {p:.3f}")
                if tgt == "critic" and k == 10 and kk == f"prev_question@{k}" and d:
                    P["H3 critic prev_question vs own"] = p
                rows.append([kk.split("@")[0], len(v), f"{np.mean(v):.3f}", f"{np.median(v):.3f}", f"{np.mean(d):+.3f}" if d else "—", f"{p:.3f}" if p is not None else "—"])
            L.append(f"**Chuyển mask (receiver = {tgt}, giữ top-{k} vị trí, {len(trs)} câu affected)** — KL tới cache đủ; Δ so với oracle (mask của chính prompt đó); p chưa hiệu chỉnh.\n")
            L.append(table(["nguồn mask", "n", "KL TB", "trung vị", "KL − KL(own)", "p"], rows))
    return "\n".join(L) + "\n"


# ============================================================================== G3: end-to-end accuracy (hypothesis M)
def wilson(k, n, z=1.96):
    if n == 0:
        return (float("nan"),) * 3
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return p, c - h, c + h


def sec_g3(path, P, V):
    recs = [r for r in load_jsonl(path) if "e2e" in r]
    if not recs:
        return ""
    n = len(recs)
    conds = list(recs[0]["e2e"].keys())
    for r in recs:
        for c in r["e2e"]:
            if c not in conds:
                conds.append(c)
    L = [f"## G3 — độ chính xác đầu-cuối của Judger trên GSM8K khi prune latent (n = {n} câu)\n"]
    L.append("Mask chỉ áp ở Judger; prompt-KV luôn đầy đủ; k vị trí mỗi vùng Z_P, Z_C, Z_R (k=10 ↔ 25% latent). Độ chính xác = đáp án `\\boxed` cuối đúng. CI = Wilson 95%. *so m0*: số câu chỉ điều kiện này đúng : chỉ m0 đúng, McNemar chính xác.\n")
    order = ["solo", "m0", "full", "cutZ"] + [c for c in conds if "@" in c]
    rows = []
    acc = {}
    for c in order:
        rs = [r["e2e"][c] for r in recs if c in r["e2e"]]
        if not rs:
            continue
        acc[c] = {r["idx"]: int(r["e2e"][c]["ok"]) for r in recs if c in r["e2e"]}
        k = sum(x["ok"] for x in rs)
        w = wilson(k, len(rs))
        row = [c, len(rs), f"{k}/{len(rs)}", f"{w[0]*100:.0f}% [{w[1]*100:.0f}, {w[2]*100:.0f}]", f"{np.mean([x['finished'] for x in rs])*100:.0f}%", f"{np.mean([x['boxed'] for x in rs])*100:.0f}%"]
        for ref in ("m0", "full"):
            if ref in acc and c != ref:
                ids = [i for i in acc[c] if i in acc[ref]]
                a_, b_, p_ = mcnemar([acc[c][i] for i in ids], [acc[ref][i] for i in ids])
                row.append(f"{a_}:{b_} (p={p_:.3f})")
            else:
                row.append("—")
        rows.append(row)
    L.append(table(["điều kiện", "n", "đúng", "accuracy [CI]", "kết thúc", "có boxed", "so m0", "so full"], rows))
    if "m0" in acc and "full" in acc:
        a_m0, a_f = np.mean(list(acc["m0"].values())), np.mean(list(acc["full"].values()))
        L.append(f"Mốc: m0 = {a_m0*100:.0f}%, full = {a_f*100:.0f}%, solo = {np.mean(list(acc['solo'].values()))*100:.0f}%, cutZ = {np.mean(list(acc['cutZ'].values()))*100:.0f}%.\n" if "solo" in acc and "cutZ" in acc else "")
        rec_rows = []
        for c in [c for c in order if "@" in c and c in acc]:
            ids = [i for i in acc[c] if i in acc["full"] and i in acc["m0"]]
            ac = np.mean([acc[c][i] for i in ids]); af = np.mean([acc["full"][i] for i in ids]); a0 = np.mean([acc["m0"][i] for i in ids])
            rec_rows.append([c, f"{ac*100:.0f}%", f"{(ac-af)/(a0-af)*100:.0f}%" if abs(a0 - af) > 1e-9 else "—"])
        L.append("**Mức phục hồi** = (acc(luật) − acc(full)) / (acc(m0) − acc(full)); 100% = bằng m0 (không có latent), > 100% = hơn m0.\n")
        L.append(table(["điều kiện", "accuracy", "phục hồi"], rec_rows))
    # the preregistered comparison
    k10 = {c: acc[c] for c in acc if c.endswith("@10")}
    if k10 and "m0" in acc:
        adaptive = [c for c in ("attn_own@10", "attn_hop@10", "delta_top@10") if c in k10]
        fixed = [c for c in ("last_k@10", "first_k@10", "prior@10", "random@10") if c in k10]
        if adaptive and fixed:
            ba = max(adaptive, key=lambda c: np.mean(list(k10[c].values())))
            bf = max(fixed, key=lambda c: np.mean(list(k10[c].values())))
            ids = [i for i in k10[ba] if i in k10[bf]]
            x, y, p = mcnemar([k10[ba][i] for i in ids], [k10[bf][i] for i in ids])
            gap = (np.mean([k10[ba][i] for i in ids]) - np.mean([k10[bf][i] for i in ids])) * 100
            L.append(f"**So sánh tiền đăng ký.** Luật thích ứng tốt nhất ở k=10 là `{ba}` ({np.mean(list(k10[ba].values()))*100:.0f}%), luật cố định tốt nhất là `{bf}` ({np.mean(list(k10[bf].values()))*100:.0f}%): chênh {gap:+.1f} điểm, {x}:{y} câu, McNemar p = {p:.3f}.\n")
        if "attn_own@10" in k10 and "prior@10" in k10:
            ids = [i for i in k10["attn_own@10"] if i in k10["prior@10"]]
            x, y, p = mcnemar([k10["attn_own@10"][i] for i in ids], [k10["prior@10"][i] for i in ids])
            P["M attn_own vs prior @10"] = p
            gap = (np.mean([k10["attn_own@10"][i] for i in ids]) - np.mean([k10["prior@10"][i] for i in ids])) * 100
            ge_m0 = np.mean(list(k10["attn_own@10"].values())) * n >= np.mean(list(acc["m0"].values())) * n - 1
            V["M attn_own vs prior (k=10)"] = (gap >= 2 and p < 0.05 and ge_m0, f"chênh {gap:+.1f} điểm, {x}:{y} câu, p = {p:.3f}; ≥ m0 − 1 câu: {ge_m0}")
    # does any partial-latent condition beat m0?
    if "m0" in acc:
        best = max((c for c in acc if "@" in c), key=lambda c: np.mean(list(acc[c].values())), default=None)
        if best:
            ids = [i for i in acc[best] if i in acc["m0"]]
            x, y, p = mcnemar([acc[best][i] for i in ids], [acc["m0"][i] for i in ids])
            L.append(f"Điều kiện giữ latent tốt nhất: `{best}` ({np.mean(list(acc[best].values()))*100:.0f}%) so với m0 ({np.mean(list(acc['m0'].values()))*100:.0f}%): {x}:{y} câu, p = {p:.3f} (thăm dò, chọn sau khi thấy số liệu).\n")
    # H0 end-to-end: does hiding all latents change the final answer?
    if "full" in recs[0]["e2e"] and "cutZ" in recs[0]["e2e"]:
        ch = [float(r["e2e"]["full"]["pred"] != r["e2e"]["cutZ"]["pred"]) for r in recs if "cutZ" in r["e2e"]]
        L.append(f"**H0 đầu-cuối**: đáp án Judger đổi khi che mọi latent ở {np.mean(ch)*100:.0f}% câu ({int(sum(ch))}/{len(ch)}), CI {fmt_ci(boot_ci(ch), 2, pct=True)}.\n")
    return "\n".join(L) + "\n"


# ============================================================================== E5: probes
def sec_e5(root, P, V):
    zp = os.path.join(root, "e5_probe", "feats.npz")
    tp = os.path.join(root, "e5_probe", "targets.json")
    if not (os.path.exists(zp) and os.path.exists(tp)):
        return ""
    z = np.load(zp)
    T = json.load(open(tp))
    meta = T["meta"]
    N = int(z["_done"][0])
    meta = meta[:N]
    tg = {"a": [m["a"] for m in meta], "b": [m["b"] for m in meta], "x": [m["x"] for m in meta], "func": [ord(m["func"]) for m in meta]}
    y = np.array([m["a"] * m["x"] + m["b"] for m in meta], dtype=np.float64)
    L = [f"## E5 — probe tuyến tính trên K/V của sender (eq_linear, n = {N})\n"]
    L.append("Ridge (dạng đối ngẫu, λ chọn bằng tách trong của mỗi fold), 5-fold CV. Bảng: độ chính xác phân loại (a: 4 lớp, b: 9, x: 4, func: 7) hoặc R² (y = a·x + b). *Majority* = tỉ lệ lớp đa số. `tok_a`, `tok_b` = token chứa chính hệ số trong database (đối chứng dương), `last` = token prompt cuối.\n")
    positions = T["positions"]
    LAT = [p for p in positions if p.startswith("z")]
    res = {}
    rng = np.random.default_rng(0)
    for kind in "KV":
        for layer in T["layers"]:
            for pos in positions:
                X = z[f"{kind}|{layer}|{pos}"][:N].astype(np.float32)
                for tn in ("a", "b", "x", "func"):
                    acc, ch, cv = ridge_cv(X, tg[tn], classify=True)
                    res[(kind, layer, pos, tn)] = (acc, ch, cv)
                r2, _, cv = ridge_cv(X, y, classify=False)
                res[(kind, layer, pos, "y")] = (r2, 0.0, cv)
    for tn in ("a", "b", "x", "func", "y"):
        rows = []
        for kind in "KV":
            for layer in T["layers"]:
                row = [f"{kind}{layer}"]
                for pos in positions:
                    s, ch, _ = res[(kind, layer, pos, tn)]
                    row.append(f"{s:.2f}")
                rows.append(row)
        chance = res[("K", T["layers"][0], "last", tn)][1]
        L.append(f"**Mục tiêu {tn}** " + (f"(majority = {chance:.2f})" if tn != "y" else "(R², 0 = đoán trung bình)") + "\n")
        L.append(table(["lớp"] + positions, rows))
    # H4 trend: slope of the score against log2(j) over latent steps, bootstrap over items
    steps = [int(p[1:]) for p in LAT]
    lj = np.log2(steps)
    rows = []
    slopes_all = {}
    for tn in ("a", "b", "x", "func", "y"):
        for kind in "KV":
            for layer in T["layers"]:
                cvs = [res[(kind, layer, p, tn)][2] for p in LAT]
                def score(idx):
                    out = []
                    for cv in cvs:
                        if tn == "y":
                            out.append(1 - cv[idx, 0].sum() / max(cv[idx, 1].sum(), 1e-12))
                        else:
                            out.append(cv[idx].mean())
                    return np.polyfit(lj, np.array(out), 1)[0]
                s0 = score(np.arange(N))
                bs = [score(rng.integers(0, N, N)) for _ in range(300)]
                slopes_all[(tn, kind, layer)] = (s0, np.quantile(bs, 0.025), np.quantile(bs, 0.975))
    for tn in ("a", "b", "x", "func", "y"):
        for kind in "KV":
            ss = [slopes_all[(tn, kind, l)] for l in T["layers"]]
            rows.append([tn, kind] + [f"{s[0]:+.3f} [{s[1]:+.3f}, {s[2]:+.3f}]" for s in ss])
    L.append("**Độ dốc của điểm probe theo log₂(bước latent j)** (hồi quy trên z1…z40; CI bootstrap theo mẫu; > 0 nghĩa là thông tin dễ đọc hơn ở các bước muộn):\n")
    L.append(table(["mục tiêu", "K/V"] + [f"lớp {l}" for l in T["layers"]], rows))
    inc = sum(1 for v in slopes_all.values() if v[1] > 0)
    V["H4 probe tăng theo j"] = (inc == 0, f"{inc}/{len(slopes_all)} ô (mục tiêu×K/V×lớp) có CI độ dốc > 0")
    pos_ctrl = max(res[(k, l, "tok_a", "a")][0] for k in "KV" for l in T["layers"])
    L.append(f"Đối chứng dương: probe đọc `a` từ token chứa a đạt tốt nhất {pos_ctrl:.2f} (majority {res[('K', T['layers'][0], 'tok_a', 'a')][1]:.2f}).\n")
    return "\n".join(L) + "\n"


# ============================================================================== H5
def sec_h5(path, P, V):
    rows_ = load_jsonl(path)
    if not rows_:
        return ""
    L = ["## H5 — chỉ giữ top-p% token database (SQuAD, HotpotQA; Qwen3-4B nf4, m = 0)\n"]
    L.append("EM = khớp chính xác sau chuẩn hoá; *inc* = đáp án chuẩn nằm ở bất kỳ đâu trong đầu ra (tính cả câu dài dòng); F1 = token F1. CI = Wilson 95% cho EM. KV = số token KV được truyền.\n")
    for ds in sorted({r["dataset"] for r in rows_}):
        rs = [r for r in rows_ if r["dataset"] == ds]
        idxs = sorted({r["idx"] for r in rs})
        by = {}
        for r in rs:
            by.setdefault(r["setting"], {})[r["idx"]] = r
        full_idx = [i for i in idxs if all(i in by[s] for s in by)]
        order = ["C", "A", "B0", "all100", "db100", "attn75", "attn50", "attn25", "attn10", "lex75", "lex50", "lex25", "lex10", "rand50", "rand25", "head50", "head25", "oracle", "X0"]
        rows = []
        for s in [o for o in order if o in by]:
            v = [by[s][i] for i in full_idx]
            k = int(sum(x["em"] for x in v))
            w = wilson(k, len(v))
            rows.append([s, len(v), f"{k}", f"{w[0]*100:.0f}% [{w[1]*100:.0f}, {w[2]*100:.0f}]", f"{np.mean([x['inc'] for x in v])*100:.0f}%", f"{np.mean([x['f1'] for x in v]):.2f}", f"{np.mean([x['kv_tokens'] for x in v]):.0f}"])
        L.append(f"### {ds} (n = {len(full_idx)} mẫu có đủ mọi điều kiện)\n")
        L.append(table(["điều kiện", "n", "EM đúng", "EM [CI]", "inc", "F1", "KV tokens"], rows))
        em = {s: {i: int(by[s][i]["em"]) for i in full_idx} for s in by}
        if "db100" in em and "attn25" in em and "rand25" in em:
            e_db = np.mean(list(em["db100"].values())); e_a = np.mean(list(em["attn25"].values()))
            a_, b_, p = mcnemar([em["attn25"][i] for i in full_idx], [em["rand25"][i] for i in full_idx])
            ratio = e_a / max(e_db, 1e-9)
            P[f"H5a {ds} attn25 vs rand25"] = p
            V[f"H5a {ds}"] = (ratio >= 0.95 and a_ > b_ and p < 0.05, f"EM(attn25)/EM(db100) = {ratio*100:.0f}% (ngưỡng 95%), attn25 vs rand25 {a_}:{b_}, p = {p:.3f}")
            L.append(f"H5a: EM(attn25) / EM(db100) = {ratio*100:.0f}%; attn25 vs rand25 {a_}:{b_} (p = {p:.3f}); attn25 vs lex25 " +
                     (lambda t: f"{t[0]}:{t[1]} (p = {t[2]:.3f})")(mcnemar([em['attn25'][i] for i in full_idx], [em['lex25'][i] for i in full_idx])) + ".\n")
        if "X0" in by:
            x0 = [by["X0"][i] for i in full_idx]
            eq = [float(r.get("pred_eq_gold", r["em"])) for r in x0]
            ind = [float(r.get("pred_in_other_db", False)) for r in x0]
            unk = [float(r.get("pred_unknown", False)) for r in x0]
            d = np.array(ind) - np.array(eq)
            ci = boot_ci(d)
            P[f"H5c {ds}"] = wilcoxon_p(d)
            V[f"H5c {ds}"] = (ci[1] > 0, f"P(đáp án nằm trong database khác) − P(đáp án = gold) = {ci[0]:+.2f} [{ci[1]:+.2f}, {ci[2]:+.2f}]")
            L.append(f"H5c (X0: câu hỏi đúng, database của mẫu khác trong KV): đáp án = gold ở {np.mean(eq)*100:.0f}%, nằm trong database khác ở {np.mean(ind)*100:.0f}%, \"unknown\" ở {np.mean(unk)*100:.0f}%; hiệu {fmt_ci(ci, 2)}.\n")
    return "\n".join(L) + "\n"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=os.path.join(HERE, "runs", "prop"))
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    for s in (sys.stdout, sys.stderr):
        s.reconfigure(encoding="utf-8", errors="replace")
    P, V = {}, {}
    parts = [sec_g1(os.path.join(a.root, "g1_gsm_mech", "records.jsonl"), P, V),
             sec_g2(os.path.join(a.root, "g2_gsm_h2", "records.jsonl"), P, V),
             sec_g3(os.path.join(a.root, "g3_gsm_e2e", "records.jsonl"), P, V),
             sec_e5(a.root, P, V),
             sec_h5(os.path.join(a.root, "h5_asym", "records.jsonl"), P, V)]
    head = ["# Kết quả kiểm chứng proposed method (tự sinh bởi `prop_stats.py`)\n",
            "Ngưỡng và quy tắc: `PROPOSAL_PREREG_VI.md` (không đổi). Cỡ mẫu nhỏ: đọc khoảng tin cậy, không đọc riêng p-value. p-value có nhãn *chưa hiệu chỉnh* trong từng bảng; bảng dưới đây là Holm trên họ xác nhận.\n"]
    if P:
        names = list(P)
        adj = holm([P[k] for k in names])
        head.append("### Họ kiểm định xác nhận (Holm)\n")
        head.append(table(["kiểm định", "p thô", "p Holm", "p Holm < 0,05"], [[k, f"{P[k]:.4f}", f"{a_:.4f}", "có" if a_ < 0.05 else "không"] for k, a_ in zip(names, adj)]))
    if V:
        head.append("### Bảng kết luận theo tiêu chí tiền đăng ký\n")
        head.append(table(["tiêu chí", "kết quả", "chi tiết"], [[k, ok(v[0]), v[1]] for k, v in V.items()]))
    text = "\n".join(head) + "\n" + "\n".join(p for p in parts if p)
    out = a.out or os.path.join(a.root, "PROPOSAL_RESULTS_VI.md")
    open(out, "w", encoding="utf-8").write(text)
    print(text if len(text) < 12000 else text[:12000] + "\n...[truncated on screen]")
    print(f"\n[written] {out}")


if __name__ == "__main__":
    main()
