"""BUD -- test split: does the scorer chosen on dev find the answer sentence more often, does EM follow, and can the receiver tell when it has enough KV?
Rules: LOC_PREREG_VI.md sections 5-6 (plus section 8, written after dev and before this script ran on any test item).

Every question: sender KV of the passage once -> two sentence orders (E1 and X) -> the receiver answers from the first 10 / 25 % (E1) and 10 / 15 / 25 / 40 % (X)
of the passage tokens, from everything, from nothing, and (label-based reference) from the answer sentences alone.  Receiver positions as in E1.
Greedy text, per-token confidence and the kept sentences are logged.
logs in --out: records.jsonl  arr/*.npz (per-head attention, as in LOC)  run.log  manifest.json
usage: python bud_run.py --order heads|iter|heads_iter [--n 125] [--split test]      resumable
"""
import argparse, datetime, platform

from loc_run import *                                        # noqa: F401,F403
import loc_stats as LS                                       # noqa: E402
import run_asym as RA                                        # noqa: E402
from trace_pilot import eos_ids                              # noqa: E402

LEVELS = {"E1": (0.10, 0.25), "X": (0.10, 0.15, 0.25, 0.40)}
BPACK = 8                                                    # receiver copies per pass; no teacher-forced branches here, so 8 fit in 4 GB


def x_order(r, kind, hd):
    if kind == "iter":
        return LS.o_iter(r)
    heads = [l * r["H"].shape[3] + h for l, h in hd["heads"]]
    g = LS.GROUPS[hd["query_tokens"]]
    s1 = LS.head_scores(r, g, hd["contrast"])
    if kind == "heads":
        return LS.by(LS.combine(s1, heads, hd["norm"]))
    return LS.by(LS.combine(s1, heads, "z") + LS.combine(LS.head_scores(r, g, hd["contrast"], 2), heads, "z"))


@torch.no_grad()
def run_test_item(R, item, ds, idx, eos, kind, hd):
    t0 = time.time()
    X = prepare(R, item)
    past, N, dev = X["past"], X["qs"], X["ids"].device
    H, Tn, Tq, picked = attention_pack(R, X, {"heads": 0, "heads_iter": 1, "iter": 2}[kind])
    t1 = time.time()
    n_s, L = len(X["sents"]), X["lens"]
    lex_c = lexical_char_scores(X["db"], X["q"])
    lex = np.array([float(lex_c[X["spans"][s][0]]) for s in X["sents"]])
    golds = [g for g in (RA._norm(x) for x in item["gold"]) if g not in ("", "yes", "no")]
    is_ans = [any(f" {g} " in f" {RA._norm(X['db'][X['spans'][s][0]:X['spans'][s][1]])} " for g in golds) for s in X["sents"]]
    r = dict(H=H, L=L, picked=picked)
    orders = {"E1": LS.by(LS.s_e1(r)), "X": x_order(r, kind, hd)}
    sets = {"full": tuple(range(n_s)), "none": ()}
    for o, lv in LEVELS.items():
        for b in lv:
            sets[f"{o}@{int(round(b*100))}"] = tuple(sorted(LS.kept(orders[o], L, b)))
    if any(is_ans):
        sets["ans"] = tuple(i for i in range(n_s) if is_ans[i])
    uniq = list(dict.fromkeys(sets.values()))
    cols = torch.as_tensor(X["db_tok"], device=dev)

    def keep_of(sent_ids):
        k = torch.zeros(N, dtype=torch.long, device=dev)
        k[X["prefix_tok"]] = 1
        if len(sent_ids):
            k[cols[X["M"][:, list(sent_ids)].sum(1) > 0]] = 1
        return k

    _, ids_r, _ = R.encode(RA.p_answer(X["q"]))
    ans = {}
    for st in range(0, len(uniq), BPACK):
        part = uniq[st:st + BPACK]
        for u, g in zip(part, packed(R, ids_r, past, N, [keep_of(u) for u in part], eos, pos0=X["ids"].shape[1])[1]):
            t = R.tok.decode(g["ids"], skip_special_tokens=True).strip()
            pred, em, f1, _ = RA.score(t, item["gold"])
            ans[u] = dict(output=t, pred=pred, em=em, f1=f1, p=[round(p, 4) for p in g["p"]], ids=g["ids"])
    del past
    row = dict(base(X, ds, idx, item, n_s, L, is_ans, lex, picked), orders=orders,
               cond={c: dict(sent=list(u), tokens=int(sum(L[i] for i in u)), **ans[u]) for c, u in sets.items()}, secs=[round(t1 - t0, 1), round(time.time() - t1, 1)])
    return row, dict(H=H.astype(np.float32), Tn=Tn.astype(np.float16), Tq=Tq.astype(np.float16))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen3-4B")
    ap.add_argument("--quant", default="4bit", choices=["4bit", "none"])
    ap.add_argument("--order", required=True, choices=["heads", "iter", "heads_iter"])
    ap.add_argument("--split", default="test", choices=list(SPLIT))
    ap.add_argument("--n", type=int, default=125)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    a.out = a.out or os.path.join(HERE, "runs", "loc", "bud_" + a.split)
    os.makedirs(os.path.join(a.out, "arr"), exist_ok=True)
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    log = open(os.path.join(a.out, "run.log"), "a", encoding="utf-8")

    def say(s):
        s = f"[{datetime.datetime.now():%Y-%m-%d %H:%M:%S}] {s}"
        print(s, flush=True); log.write(s + "\n"); log.flush()

    hp = os.path.join(HERE, "runs", "loc", "heads.json")
    hd = json.load(open(hp)) if a.order != "iter" else None
    data = {ds: load_jsonl(os.path.join(HERE, "data", ds + ".jsonl")) for ds in SPLIT[a.split]}
    todo = [(ds, st + i) for i in range(a.n) for ds, st in SPLIT[a.split].items()]
    rp = os.path.join(a.out, "records.jsonl")
    done = {(r["dataset"], r["idx"]) for r in load_jsonl(rp)}
    R = load_model(a, say)
    import transformers
    with open(os.path.join(a.out, "manifest.json"), "a", encoding="utf-8") as f:
        f.write(json.dumps(dict(started=datetime.datetime.now().isoformat(timespec="seconds"), args=vars(a), heads=hd, python=platform.python_version(), torch=torch.__version__,
                                transformers=transformers.__version__, gpu=torch.cuda.get_device_name(0), already_done=len(done),
                                sha256={p: sha(os.path.join(HERE, p)) for p in ("bud_run.py", "bud_stats.py", "loc_run.py", "loc_stats.py", "e1_select.py", "run_asym.py", "LOC_PREREG_VI.md", "runs/loc/heads.json",
                                                                                *(f"data/{d}.jsonl" for d in data))}), indent=1) + "\n")
    eos = eos_ids(R)
    t0, k = time.time(), 0
    with open(rp, "a", encoding="utf-8") as jl:
        for ds, idx in todo:
            if (ds, idx) in done:
                continue
            t = time.time()
            row, arrays = run_test_item(R, data[ds][idx], ds, idx, eos, a.order, hd)
            np.savez_compressed(os.path.join(a.out, "arr", f"{ds}_{idx}.npz"), **arrays)
            jl.write(json.dumps(row, ensure_ascii=False) + "\n"); jl.flush()
            torch.cuda.empty_cache()
            k += 1
            left = (time.time() - t0) / k * (len(todo) - len(done) - k)
            say(f"{k + len(done)}/{len(todo)} {ds} {idx} {time.time()-t:.1f}s {row['secs']} " + " ".join(f"{c}={int(v['em'])}" for c, v in row["cond"].items()) +
                f" peak={torch.cuda.max_memory_allocated()/2**30:.2f}GiB left={left/60:.0f}min")
    say("DONE")


if __name__ == "__main__":
    main()
