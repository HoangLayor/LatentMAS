"""Exploratory analyses of E1 (NOT part of the confirmatory family of E1_PREREG_VI.md).  Reads <root>/records.jsonl, prints tables.
All comparisons are paired on the same items.  "soft" = followup_analysis.lenient, used so that answer-format noise is not read as harm.
usage:  python e1_explore.py [--root runs/e1/main] [--show N]
"""
import argparse, json, os, sys
from collections import defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from followup_analysis import lenient      # noqa: E402

SEL = ["kv_attn", "kv_cattn", "kv_lex", "kv_comb", "txt_cattn", "txt_lex"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=os.path.join(HERE, "runs", "e1", "main"))
    ap.add_argument("--show", type=int, default=0, help="print N example items per group")
    a = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    by = defaultdict(lambda: defaultdict(dict))                      # dataset -> setting -> idx -> record
    for l in open(os.path.join(a.root, "records.jsonl"), encoding="utf-8"):
        r = json.loads(l)
        r["soft"] = int(lenient(r["pred"], r["gold"]))
        by[r["dataset"]][r["setting"]][r["idx"]] = r

    for ds, S in sorted(by.items()):
        ids = sorted(S["db100"])
        with_ans = sorted(S["kv_ans"])
        print(f"\n===== {ds}: {len(ids)} items, {len(with_ans)} with an answer sentence =====")

        print("\n[1] same items (with answer sentence): EM / soft")
        for s in ["A", "db100", "txt_ans", "kv_ans", "re_ans"] + SEL:
            v = [S[s][i] for i in with_ans]
            print(f"  {s:10s} {100*sum(x['em'] for x in v)/len(v):5.1f}  {100*sum(x['soft'] for x in v)/len(v):5.1f}")

        print("\n[2] removing content: fixes (full wrong -> part right) : breaks (full right -> part wrong), soft")
        for full, part, pool in [("db100", "kv_ans", with_ans), ("A", "txt_ans", with_ans), ("db100", "kv_cattn", ids),
                                 ("A", "txt_cattn", ids), ("db100", "kv_lex", ids)]:
            fix = [i for i in pool if not S[full][i]["soft"] and S[part][i]["soft"]]
            brk = [i for i in pool if S[full][i]["soft"] and not S[part][i]["soft"]]
            print(f"  {full:5s} -> {part:9s} fixes={len(fix):3d}  breaks={len(brk):3d}  (full wrong on {sum(not S[full][i]['soft'] for i in pool)})")
        robust = [i for i in with_ans if not S["db100"][i]["soft"] and not S["A"][i]["soft"] and S["kv_ans"][i]["soft"] and S["txt_ans"][i]["soft"]]
        print(f"  wrong with full (KV and text) but right with the answer sentence only (KV and text): {len(robust)} / {len(with_ans)}  idx={robust}")

        print("\n[3] is the answer sentence in the kept set?  hit rate, soft accuracy when kept / when dropped")
        gold_s = {i: set(S["kv_ans"][i]["sentences"]) for i in with_ans}
        for s in ["kv_attn", "kv_cattn", "kv_lex", "kv_comb"]:
            hit = [i for i in with_ans if gold_s[i] & set(S[s][i]["sentences"])]
            miss = [i for i in with_ans if i not in set(hit)]
            allk = [i for i in with_ans if gold_s[i] <= set(S[s][i]["sentences"])]
            f = lambda pool: (100 * sum(S[s][i]["soft"] for i in pool) / len(pool)) if pool else float("nan")
            print(f"  {s:9s} any-hit {100*len(hit)/len(with_ans):5.1f}%  all-hit {100*len(allk)/len(with_ans):5.1f}%   acc|hit {f(hit):5.1f} (n={len(hit)})   acc|miss {f(miss):5.1f} (n={len(miss)})")

        print("\n[4] failures of kv_cattn on items that the full KV gets right (soft)")
        lost = [i for i in with_ans if S["db100"][i]["soft"] and not S["kv_cattn"][i]["soft"]]
        dropped = [i for i in lost if not (gold_s[i] & set(S["kv_cattn"][i]["sentences"]))]
        partial = [i for i in lost if i not in dropped and not gold_s[i] <= set(S["kv_cattn"][i]["sentences"])]
        kept = [i for i in lost if i not in dropped and i not in partial]
        print(f"  total {len(lost)}: all answer sentences dropped {len(dropped)}, some dropped {len(partial)}, all kept but still wrong {len(kept)}")
        saved = [i for i in kept if S["kv_ans"][i]["soft"]]
        print(f"  of the {len(kept)} 'all kept but wrong', the answer sentence ALONE is right in {len(saved)} (so the extra sentences hurt)")

        print("\n[5] relayed KV vs re-encoded KV vs text, same sentences (soft): first-only : second-only")
        for x, y in [("kv_lex", "re_lex"), ("kv_ans", "re_ans"), ("kv_lex", "txt_lex"), ("re_lex", "txt_lex"),
                     ("kv_cattn", "txt_cattn"), ("kv_ans", "txt_ans")]:
            pool = sorted(set(S[x]) & set(S[y]))
            w = [i for i in pool if S[x][i]["soft"] and not S[y][i]["soft"]]
            l_ = [i for i in pool if S[y][i]["soft"] and not S[x][i]["soft"]]
            same = sum(S[x][i]["output"] == S[y][i]["output"] for i in pool)
            print(f"  {x:9s} vs {y:9s} {len(w):3d}:{len(l_):<3d}  identical output {same}/{len(pool)}")

        if a.show:
            print("\n[examples] wrong with full, right with answer sentence only")
            for i in robust[: a.show]:
                r = S["kv_ans"][i]
                print(f"  #{i} Q: {r['question']}\n     gold={r['gold']}  full={S['db100'][i]['pred']!r}  only={r['pred']!r}\n     sentence: {r['kept_text'][:250]}")
            print("\n[examples] kv_lex right, re_lex wrong")
            pool = [i for i in ids if S["kv_lex"][i]["soft"] and not S["re_lex"][i]["soft"]]
            for i in pool[: a.show]:
                r = S["kv_lex"][i]
                print(f"  #{i} Q: {r['question']}\n     gold={r['gold']}  kv={r['pred']!r}  re={S['re_lex'][i]['pred']!r}  txt={S['txt_lex'][i]['pred']!r}\n     kept: {r['kept_text'][:300]}")
    leak(a.root)



def leak(root):
    """Does the relayed KV of a subset answer when the answer string is only in the DROPPED text?
    Items: gold absent from the kept sentences and from the question, but present in the database."""
    import run_asym as RA
    S = defaultdict(dict)
    for l in open(os.path.join(root, "records.jsonl"), encoding="utf-8"):
        r = json.loads(l)
        r["soft"] = int(lenient(r["pred"], r["gold"]))
        S[(r["dataset"], r["setting"])][r["idx"]] = r
    for ds in ("hotpot_n512", "squad_n512"):
        items = [json.loads(l) for l in open(os.path.join(HERE, "data", f"{ds}.jsonl"), encoding="utf-8")]
        has = lambda text, golds: any(f" {g} " in f" {RA._norm(text)} " for g in (RA._norm(x) for x in golds) if g not in ("", "yes", "no"))
        print(f"\n[6] {ds}: answer string only in dropped text (soft correct / n)")
        for sc in ("attn", "cattn", "lex", "comb"):
            pool = [i for i, r in S[(ds, f"kv_{sc}")].items()
                    if has(items[i]["database"], r["gold"]) and not has(r["kept_text"], r["gold"]) and not has(r["question"], r["gold"])]
            conds = ["db100", f"kv_{sc}"] + (["re_lex"] if sc == "lex" else []) + [f"txt_{sc}", "C"]
            print(f"  {sc:6s} n={len(pool):3d}  " + "  ".join(f"{c}={sum(S[(ds, c)][i]['soft'] for i in pool)}" for c in conds))
            if sc == "lex":
                for i in pool:
                    a, b = S[(ds, "kv_lex")][i], S[(ds, "re_lex")][i]
                    if a["soft"] and not b["soft"]:
                        print(f"     kv-only #{i}: gold={a['gold'][0]!r} kv={a['pred']!r} re={b['pred']!r} txt={S[(ds, 'txt_lex')][i]['pred']!r}")


if __name__ == "__main__":
    main()
