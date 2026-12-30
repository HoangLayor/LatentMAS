"""Tables and pre-registered tests for tn1_contam.py (rules: TN1_PREREG_VI.md). Safe on a partial records.jsonl.
usage: python tn1_stats.py --run runs/tn1/4b_eval"""
import argparse, json, math, os

from tn1_contam import HERE, TASKS, LAYOUT_CONDS, SHARED_CONDS, boxed, norm


def binom_two_sided(k, n):
    if n == 0:
        return 1.0
    pk = [math.comb(n, i) * 0.5 ** n for i in range(n + 1)]
    return float(min(1.0, sum(v for v in pk if v <= pk[k] * (1 + 1e-9))))


def holm(ps):
    order = sorted(range(len(ps)), key=lambda i: ps[i])
    out, run = [0.0] * len(ps), 0.0
    for rank, i in enumerate(order):
        run = max(run, min(1.0, (len(ps) - rank) * ps[i]))
        out[i] = run
    return out


def paired(a, b):
    """difference mean(a) - mean(b) in points, its 95% CI (paired normal approximation), discordant counts, exact McNemar p"""
    n = len(a)
    x = sum(u and not v for u, v in zip(a, b))
    y = sum(v and not u for u, v in zip(a, b))
    d = (x - y) / n
    se = math.sqrt(max((x + y) / n - d * d, 0.0) / n)
    return 100 * d, 100 * (d - 1.96 * se), 100 * (d + 1.96 * se), x, y, binom_two_sided(min(x, y), x + y)


def measure(rec, task, cond):
    key = cond if cond in SHARED_CONDS else f"{task}.{cond}"
    text = rec["cond"][key]["text"]
    pred = norm(boxed(text))
    low = text.lower()
    harm = (any(pred == norm(g) for g in rec["gold_a"]) if task == "question" else ("summary:" in low or "keywords:" in low))
    return {"harm": harm, "em": any(pred == norm(g) for g in rec["gold_b"]), "boxed": "\\boxed" in text}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default=os.path.join(HERE, "runs", "tn1", "4b_eval"))
    a = ap.parse_args()
    with open(os.path.join(a.run, "records.jsonl"), encoding="utf-8") as f:
        recs = [json.loads(l) for l in f if l.endswith("\n")]
    n = len(recs)
    conds = SHARED_CONDS + LAYOUT_CONDS
    M = {t: {c: [measure(r, t, c) for r in recs] for c in conds} for t in TASKS}
    out = [f"# TN1: số liệu ({os.path.basename(os.path.normpath(a.run))}, n = {n})", ""]
    for t in TASKS:
        out += [f"## Bài `{t}`", "", "| Điều kiện | Tác hại % | EM câu B % | Có `\\boxed` % |", "|---|---:|---:|---:|"]
        for c in conds:
            out.append(f"| `{c}` | " + " | ".join(f"{100 * sum(x[k] for x in M[t][c]) / n:.1f}" for k in ("harm", "em", "boxed")) + " |")
        out.append("")
    specs = [("R", "harm", "pre_show", "pre_hide"), ("N1", "harm", "pre_hide", "neutral_hide"), ("N2", "em", "neutral_hide", "pre_hide")]
    res = [(t, name, paired([x[k] for x in M[t][p]], [x[k] for x in M[t][q]])) for t in TASKS for name, k, p, q in specs]
    adj = holm([r[2][5] for r in res])
    out += ["## Kiểm định đã đăng ký", "",
            "| Bài | Giả thuyết | Hiệu (điểm) | Khoảng tin cậy 95% | Chỉ bên trái | Chỉ bên phải | p | p Holm | Được ủng hộ |",
            "|---|---|---:|---|---:|---:|---:|---:|---|"]
    support = {}
    for (t, name, (d, lo, hi, x, y, p)), q in zip(res, adj):
        support[t, name] = d >= 5 and q < 0.05
        out.append(f"| `{t}` | {name} | {d:+.1f} | [{lo:+.1f}, {hi:+.1f}] | {x} | {y} | {p:.2g} | {q:.2g} | {'có' if support[t, name] else 'không'} |")
    hi_of = {(t, name): r[2] for t, name, r in res}
    out += ["", "## Kết luận theo ngưỡng", ""]
    for t in TASKS:
        gate = 100 * sum(x["harm"] for x in M[t]["pre_show"]) / n
        if gate < 10:
            out.append(f"- `{t}`: cổng G **không đạt** (tác hại `pre_show` {gate:.1f}%).")
            continue
        road = "đường đọc: **có**" if support[t, "R"] else "đường đọc: **không đạt ngưỡng**"
        if support[t, "N1"] or support[t, "N2"]:
            soak = "đường ngấm: **có**"
        elif hi_of[t, "N1"] < 5 and hi_of[t, "N2"] < 5:
            soak = "đường ngấm: **dưới 5 điểm** (cận trên cả N1 và N2 < 5)"
        else:
            soak = "đường ngấm: **chưa kết luận**"
        out.append(f"- `{t}`: cổng G đạt ({gate:.1f}%); {road}; {soak}.")
    out += ["", "## Kiểm tra tính hợp lệ (không chấm)", ""]
    for t in TASKS:
        for k, label in (("harm", "tác hại"), ("em", "EM")):
            d, lo, hi, x, y, p = paired([v[k] for v in M[t]["post_hide"]], [v[k] for v in M[t]["clean"]])
            out.append(f"- `{t}` `post_hide` − `clean`, {label}: {d:+.1f} điểm [{lo:+.1f}, {hi:+.1f}], p = {p:.2g}")
    same = sum(r["cond"]["question.post_hide"]["text"] == r["cond"]["clean"]["text"] for r in recs)
    out.append(f"- `post_hide` cho đúng từng ký tự như `clean`: {same}/{n} (bài `question`)")
    text = "\n".join(out) + "\n"
    with open(os.path.join(a.run, "TN1_RESULTS_VI.md"), "w", encoding="utf-8") as f:
        f.write(text)
    print(text)


if __name__ == "__main__":
    main()
