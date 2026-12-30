"""BENCH runner (rules: BENCH_PREREG_VI.md).   --split find: per-head attention only.   --split test: attention + receiver answers for every condition.
The test split needs runs/bench/heads.json (bench_stats.py --select), which is made from the finding set only.     resumable
usage: python bench_run.py --split find | test      --split smoke (first items of the FINDING set through the test path; needs a heads file)"""
import argparse, datetime

from loc_run import *                                        # noqa: F401,F403
import run_asym as RA                                        # noqa: E402
from trace_pilot import eos_ids                              # noqa: E402
from bench_labels import labels                              # noqa: E402
import bench_stats as BS                                     # noqa: E402

BPACK = 8


@torch.no_grad()
def one(R, item, eos, hd):
    t0 = time.time()
    X = prepare(R, item)
    past, N, dev, L = X["past"], X["qs"], X["ids"].device, X["lens"]
    H = attention_pack(R, X, 0)[0]
    row = dict(id=item["id"], dataset=item["dataset"], question=item["question"], gold=item["gold"], sents=X["sents"], lens=[int(v) for v in L], n_prefix=len(X["prefix_tok"]), db_tokens=len(X["db_tok"]))
    if hd is not None:
        lab = labels(item, X["sents"])
        n_s = len(L)
        sets = {"none": (), "full": tuple(range(n_s))}
        row["orders"] = BS.orders(H, L, hd)
        for m, o in row["orders"].items():
            for b in BS.BUDGETS:
                sets[f"{m}@{round(b*100)}"] = tuple(sorted(BS.LS.kept(o, L, b)))
        sets["gold"] = tuple(i for i in range(n_s) if lab["evidence"][i])
        cols = torch.as_tensor(X["db_tok"], device=dev)

        def keep_of(u):
            k = torch.zeros(N, dtype=torch.long, device=dev)
            k[X["prefix_tok"]] = 1
            if len(u):
                k[cols[X["M"][:, list(u)].sum(1) > 0]] = 1
            return k
        _, ids_r, _ = R.encode(RA.p_answer(X["q"]))
        uniq, ans = list(dict.fromkeys(sets.values())), {}
        for st in range(0, len(uniq), BPACK):
            part = uniq[st:st + BPACK]
            for u, g in zip(part, packed(R, ids_r, past, N, [keep_of(u) for u in part], eos, pos0=X["ids"].shape[1])[1]):
                t = R.tok.decode(g["ids"], skip_special_tokens=True).strip()
                pred, em, f1, _ = RA.score(t, item["gold"])
                ans[u] = dict(output=t, pred=pred, em=em, f1=f1)
        row["cond"] = {c: dict(sent=list(u), tokens=int(sum(L[i] for i in u)), **ans[u]) for c, u in sets.items()}
    row["secs"] = round(time.time() - t0, 1)
    del past
    return row, H.astype(np.float32)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", required=True, choices=["find", "test", "smoke"])
    ap.add_argument("--heads", default=os.path.join(HERE, "runs", "bench", "heads.json"))
    ap.add_argument("--n", type=int, default=None)
    a = ap.parse_args()
    a.model, a.quant = "Qwen/Qwen3-4B", "4bit"
    out = os.path.join(HERE, "runs", "bench", a.split)
    os.makedirs(os.path.join(out, "arr"), exist_ok=True)
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    log = open(os.path.join(out, "run.log"), "a", encoding="utf-8")

    def say(s):
        s = f"[{datetime.datetime.now():%H:%M:%S}] {s}"
        print(s, flush=True); log.write(s + "\n"); log.flush()

    src = "test" if a.split == "test" else "find"
    items = load_jsonl(os.path.join(HERE, "data", f"bench_{src}.jsonl"))
    by = [[i for i in items if i["dataset"] == d] for d in ("hotpot", "musique")]
    items = [i for pair in zip(*by) for i in pair][:a.n]     # interleaved
    hd = json.load(open(a.heads)) if a.split != "find" else None
    rp = os.path.join(out, "records.jsonl")
    done = {r["id"] for r in load_jsonl(rp)}
    R = load_model(a, say)
    eos = eos_ids(R)
    with open(os.path.join(out, "manifest.json"), "a", encoding="utf-8") as f:
        f.write(json.dumps(dict(started=datetime.datetime.now().isoformat(timespec="seconds"), args=vars(a), torch=torch.__version__, already_done=len(done), heads=hd,
                                sha256={p: sha(os.path.join(HERE, p)) for p in ("BENCH_PREREG_VI.md", "bench_run.py", "bench_stats.py", "bench_labels.py", "loc_run.py", "loc_stats.py", f"data/bench_{src}.jsonl")}), indent=1) + "\n")
    t0, k = time.time(), 0
    with open(rp, "a", encoding="utf-8") as jl:
        for it in items:
            if it["id"] in done:
                continue
            row, H = one(R, it, eos, hd)
            np.savez_compressed(os.path.join(out, "arr", it["id"] + ".npz"), H=H)
            jl.write(json.dumps(row, ensure_ascii=False) + "\n"); jl.flush()
            torch.cuda.empty_cache()
            k += 1
            left = (time.time() - t0) / k * (len(items) - len(done) - k) / 60
            if k <= 3 or k % 10 == 0:
                say(f"{k+len(done)}/{len(items)} {row['secs']}s peak={torch.cuda.max_memory_allocated()/2**30:.2f}GiB left={left:.0f}min " + " ".join(f"{c}={int(v['em'])}" for c, v in row.get("cond", {}).items()))
    say("DONE")


if __name__ == "__main__":
    main()
