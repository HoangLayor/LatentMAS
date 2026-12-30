"""Tables and pre-registered tests for scope_pilot.py  (rules: SCOPE_PREREG_VI.md). Safe to run on a partial records.jsonl."""
import argparse, json, math, os, sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
from utils import extract_gsm8k_answer, normalize_answer      # noqa: E402

CONDITIONS = ("solo", "full", "hide_instr", "hide_instr_read", "hide_tail", "hide_q", "hide_rand", "dummy")
TESTS = (("full", "hide_instr"), ("full", "dummy"), ("full", "hide_tail"),
         ("hide_instr", "hide_q"), ("hide_instr", "hide_rand"), ("hide_instr_read", "hide_instr"))


def binom_two_sided(k, n):
    if n == 0:
        return 1.0
    pk = [math.comb(n, i) * 0.5 ** n for i in range(n + 1)]
    return float(min(1.0, sum(v for v in pk if v <= pk[k] * (1 + 1e-9))))


def mcnemar(a, b):
    x = sum(u and not v for u, v in zip(a, b))
    y = sum(v and not u for u, v in zip(a, b))
    return x, y, binom_two_sided(min(x, y), x + y)


def holm(ps):
    order = sorted(range(len(ps)), key=lambda i: ps[i])
    out, run = [0.0] * len(ps), 0.0
    for rank, i in enumerate(order):
        run = max(run, min(1.0, (len(ps) - rank) * ps[i]))
        out[i] = run
    return out


def measure(rec, cond):
    t = rec["cond"][cond]["text"]
    low = t.lower()
    pred = normalize_answer(extract_gsm8k_answer(t))
    return {"copy": "original plan" in low and "feedback" in low, "closed": "</think>" in t,
            "correct": bool(pred) and pred == rec["gold"], "boxed": "\\boxed" in t,
            "new": rec["cond"][cond]["n_new"], "capped": not rec["cond"][cond]["finished"]}


def table(recs, title):
    M = {c: [measure(r, c) for r in recs] for c in CONDITIONS}
    n = len(recs)
    lines = [f"## {title} (n = {n})", "",
             "| Điều kiện | Sao chép mẫu | Có `</think>` | Đúng | Có `\\boxed` | Token sinh (trung vị) | Chạm trần | Ô bị giấu (TB) |",
             "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for c in CONDITIONS:
        m = M[c]
        cnt = lambda k: f"{sum(x[k] for x in m)} ({100 * sum(x[k] for x in m) / n:.0f}%)"
        med = sorted(x["new"] for x in m)[n // 2]
        hidden = sum(r["cond"][c]["hidden"] for r in recs) / n
        lines.append(f"| `{c}` | {cnt('copy')} | {cnt('closed')} | {cnt('correct')} | {cnt('boxed')} | {med} | {sum(x['capped'] for x in m)} | {hidden:.0f} |")
    res = [mcnemar([x["copy"] for x in M[a]], [x["copy"] for x in M[b]]) for a, b in TESTS]
    adj = holm([p for _, _, p in res])
    lines += ["", "Sao chép mẫu, so theo cặp (McNemar chính xác, Holm trên 6 kiểm định):", "",
              "| So sánh | Chỉ bên trái sao chép | Chỉ bên phải sao chép | p | p Holm |", "|---|---:|---:|---:|---:|"]
    for (a, b), (x, y, p), q in zip(TESTS, res, adj):
        lines.append(f"| `{a}` – `{b}` | {x} | {y} | {p:.2g} | {q:.2g} |")
    lines += ["", "Độ chính xác, so theo cặp (thăm dò, không hiệu chỉnh):", "",
              "| So sánh | Chỉ bên trái đúng | Chỉ bên phải đúng | p |", "|---|---:|---:|---:|"]
    for a, b in (("solo", "full"), ("full", "hide_instr"), ("solo", "hide_instr"), ("full", "dummy"), ("full", "hide_tail"), ("hide_instr", "hide_rand")):
        x, y, p = mcnemar([v["correct"] for v in M[a]], [v["correct"] for v in M[b]])
        lines.append(f"| `{a}` – `{b}` | {x} | {y} | {p:.2g} |")

    # verdicts, exactly as pre-registered
    rate = lambda c, k: sum(x[k] for x in M[c]) / n
    p_of = {t: q for t, q in zip(TESTS, adj)}

    def removes(c):
        r, g = rate(c, "copy"), rate(c, "closed")
        if r <= 0.10 and g >= 0.70 and p_of[("full", c)] < 0.05:
            return "hết sao chép"
        if r >= 0.50:
            return "không hết"
        return f"giảm một phần / không kết luận (sao chép {100 * r:.0f}%, `</think>` {100 * g:.0f}%)"

    r0 = rate("full", "copy") >= 0.80 and rate("solo", "copy") <= 0.05
    h2 = all(p_of[("hide_instr", c)] < 0.05 and rate("hide_instr", "copy") < rate(c, "copy") for c in ("hide_q", "hide_rand"))
    h4 = p_of[("hide_instr_read", "hide_instr")] < 0.05 and rate("hide_instr_read", "copy") > rate("hide_instr", "copy")
    lines += ["", "Kết luận theo ngưỡng đã đăng ký:", "",
              f"- R0 tái lập: **{'đạt' if r0 else 'KHÔNG đạt'}**",
              f"- H1 `hide_instr`: **{removes('hide_instr')}**",
              f"- H2 đặc hiệu: **{'được ủng hộ' if h2 else 'chưa được ủng hộ'}**",
              f"- H3 `dummy`: **{removes('dummy')}**",
              f"- H4 lan truyền: **{'được ủng hộ' if h4 else 'không phát hiện'}**",
              f"- H5 `hide_tail`: **{removes('hide_tail')}**", ""]
    return lines


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default=os.path.join(HERE, "runs", "scope", "main"))
    a = ap.parse_args()
    recs = []
    with open(os.path.join(a.run, "records.jsonl"), encoding="utf-8") as f:
        recs = [json.loads(l) for l in f if l.endswith("\n")]
    recs.sort(key=lambda r: r["idx"])
    out = ["# Phạm vi hiệu lực của KV: số liệu", "", f"Sinh bởi `scope_stats.py` từ {len(recs)} câu. Quy tắc: `SCOPE_PREREG_VI.md`.", ""]
    out += table(recs, "Toàn bộ")
    for title, sel in (("Câu 0–29 (đã dùng để nảy ra giả thuyết)", [r for r in recs if r["idx"] < 30]),
                       ("Câu 30 trở đi (mới)", [r for r in recs if r["idx"] >= 30])):
        if sel and len(sel) != len(recs):
            out += table(sel, title)
    path = os.path.join(a.run, "SCOPE_RESULTS_VI.md")
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(out))
    print("\n".join(out[:45]))


if __name__ == "__main__":
    main()
