"""Small experiments with your own heads, budgets and questions, without touching the frozen scripts.   GPU.   Usually started from THI_NGHIEM.ipynb.
usage: python quick_run.py --out runs/quick/NAME      reads runs/quick/NAME/config.json:
       {"data": "data/wide_find.jsonl", "n_per_dataset": 10, "budgets": [10, 25], "heads": {"B": [[23, 10], ...]}, "none": true}
E1 (all heads) and full KV always run.  Same prompts, scores, budget rule and receiver as wide_run.py.  resumable: a second start continues where it stopped."""
import argparse, datetime
from loc_run import *                                        # noqa: F401,F403
import run_asym as RA
from trace_pilot import eos_ids
import wide_stats as WS

BPACK = 8


@torch.no_grad()
def one(R, item, eos, heads, budgets, none):
    t0 = time.time()
    X = prepare(R, item)
    past, N, dev, L = X["past"], X["qs"], X["ids"].device, X["lens"]
    H = attention_pack(R, X, 0)[0]
    orders = WS.orders(H, L, heads)
    sets = {"full": tuple(range(len(L)))}
    for m, o in orders.items():
        for b in budgets:
            sets[f"{m}@{b}"] = tuple(sorted(WS.LS.kept(o, L, b / 100)))
    if none:
        sets["none"] = ()
    cols = torch.as_tensor(X["db_tok"], device=dev)

    def keep_of(u):
        k = torch.zeros(N, dtype=torch.long, device=dev)
        k[X["prefix_tok"]] = 1
        if u:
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
    row = dict(id=item["id"], dataset=item["dataset"], question=item["question"], gold=item["gold"], sents=X["sents"], lens=[int(v) for v in L], n_prefix=len(X["prefix_tok"]), db_tokens=len(X["db_tok"]),
               orders=orders, cond={c: dict(sent=list(u), tokens=int(sum(L[i] for i in u)), **ans[u]) for c, u in sets.items()}, secs=round(time.time() - t0, 1))
    return row, H.astype(np.float32)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--out", required=True)
    a = ap.parse_args(); a.model, a.quant = "Qwen/Qwen3-4B", "4bit"
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    out = a.out if os.path.isabs(a.out) else os.path.join(HERE, a.out)
    c = json.load(open(os.path.join(out, "config.json"), encoding="utf-8"))
    os.makedirs(os.path.join(out, "arr"), exist_ok=True)
    log = open(os.path.join(out, "run.log"), "a", encoding="utf-8")

    def say(s):
        s = f"[{datetime.datetime.now():%H:%M:%S}] {s}"
        print(s, flush=True); log.write(s + "\n"); log.flush()
    count, items = {}, []
    for it in load_jsonl(os.path.join(HERE, c["data"])):
        d = it["dataset"]; count[d] = count.get(d, 0) + 1
        if c.get("n_per_dataset") is None or count[d] <= c["n_per_dataset"]:
            items.append(it)
    rp = os.path.join(out, "records.jsonl"); done = {r["id"] for r in load_jsonl(rp)}
    todo = [i for i in items if i["id"] not in done]
    say(f"{len(items)} questions, {len(done)} already done")
    if todo:
        R = load_model(a, say); eos = eos_ids(R); t0 = time.time()
        with open(rp, "a", encoding="utf-8") as jl:
            for k, it in enumerate(todo, 1):
                row, H = one(R, it, eos, c["heads"], c["budgets"], c.get("none", True))
                np.savez_compressed(os.path.join(out, "arr", it["id"] + ".npz"), H=H)
                jl.write(json.dumps(row, ensure_ascii=False) + "\n"); jl.flush(); torch.cuda.empty_cache()
                if k <= 3 or k % 5 == 0 or k == len(todo):
                    say(f"{k+len(done)}/{len(items)} {row['secs']}s left={(time.time()-t0)/k*(len(todo)-k)/60:.0f}min")
    say("DONE")


if __name__ == "__main__":
    main()
