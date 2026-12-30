"""WIDE runner (rules: WIDE_PREREG_VI.md).   --split find: attention only.   --split test: attention + receiver answers (needs runs/wide/heads.json).   --split smoke: 4 finding items through the test path.   resumable"""
import argparse, datetime
from loc_run import *                                        # noqa: F401,F403
import run_asym as RA
from trace_pilot import eos_ids
import wide_stats as WS

BPACK = 8


@torch.no_grad()
def one(R, item, eos, hd):
    t0 = time.time()
    X = prepare(R, item)
    past, N, dev, L = X["past"], X["qs"], X["ids"].device, X["lens"]
    H = attention_pack(R, X, 0)[0]
    row = dict(id=item["id"], dataset=item["dataset"], question=item["question"], gold=item["gold"], sents=X["sents"], lens=[int(v) for v in L], n_prefix=len(X["prefix_tok"]), db_tokens=len(X["db_tok"]))
    if hd is not None:
        sets = {"full": tuple(range(len(L)))}
        row["orders"] = WS.orders(H, L, hd)
        for m, o in row["orders"].items():
            for b in WS.BUDGETS:
                sets[f"{m}@{round(b*100)}"] = tuple(sorted(WS.LS.kept(o, L, b)))
        cols = torch.as_tensor(X["db_tok"], device=dev)

        def keep_of(u):
            k = torch.zeros(N, dtype=torch.long, device=dev)
            k[X["prefix_tok"]] = 1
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
    return row, H.astype(np.float32)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--split", required=True, choices=["find", "test", "smoke"])
    a = ap.parse_args(); a.model, a.quant = "Qwen/Qwen3-4B", "4bit"
    out = os.path.join(WS.RUN, a.split); os.makedirs(os.path.join(out, "arr"), exist_ok=True)
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    log = open(os.path.join(out, "run.log"), "a", encoding="utf-8")

    def say(s):
        s = f"[{datetime.datetime.now():%H:%M:%S}] {s}"
        print(s, flush=True); log.write(s + "\n"); log.flush()
    src = "wide_test" if a.split == "test" else "wide_find"
    items = load_jsonl(os.path.join(HERE, "data", src + ".jsonl"))
    by = [[i for i in items if i["dataset"] == d] for d in ("hotpot", "musique")]
    items = [i for p in zip(*by) for i in p][:4 if a.split == "smoke" else None]
    hd = None if a.split == "find" else WS.heads(allow_missing=a.split == "smoke")
    rp = os.path.join(out, "records.jsonl"); done = {r["id"] for r in load_jsonl(rp)}
    R = load_model(a, say); eos = eos_ids(R)
    with open(os.path.join(out, "manifest.json"), "a", encoding="utf-8") as f:
        f.write(json.dumps(dict(started=datetime.datetime.now().isoformat(timespec="seconds"), args=vars(a), already_done=len(done), heads=hd,
                                sha256={p: sha(os.path.join(HERE, p)) for p in ("WIDE_PREREG_VI.md", "prep_wide.py", "wide_run.py", "wide_stats.py", "bench_labels.py", "loc_run.py", "loc_stats.py", f"data/{src}.jsonl")}), indent=1) + "\n")
    t0, k = time.time(), 0
    with open(rp, "a", encoding="utf-8") as jl:
        for it in items:
            if it["id"] in done:
                continue
            row, H = one(R, it, eos, hd)
            np.savez_compressed(os.path.join(out, "arr", it["id"] + ".npz"), H=H)
            jl.write(json.dumps(row, ensure_ascii=False) + "\n"); jl.flush(); torch.cuda.empty_cache(); k += 1
            if k <= 3 or k % 25 == 0:
                say(f"{k+len(done)}/{len(items)} {row['secs']}s peak={torch.cuda.max_memory_allocated()/2**30:.2f}GiB left={(time.time()-t0)/k*(len(items)-len(done)-k)/60:.0f}min")
    say("DONE")


if __name__ == "__main__":
    main()
