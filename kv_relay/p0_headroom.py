"""P0 headroom check (TEXT ONLY, no KV relay).  Design and gate frozen in P0_PREREG_VI.md before any output was seen.
headroom = EM(receiver reads the full document) - EM(receiver reads the sender's explicit-text message)

Logs in --out:
  manifest.json   args, versions, GPU, sha256 of data/code/prereg, item ids, prompt templates
  records.jsonl   one row per (item, condition): FULL prompts, raw outputs, token ids, stop reason, scores, timings
  run.log         progress
  trace.md        the same, readable question by question     (rebuilt by --report)
  summary.json    aggregated numbers                         (rebuilt by --report)
usage: python p0_headroom.py [--datasets hotpot,musique --n 50]      resumable;  --report = no GPU
Each dataset has its own folder <out>/<dataset>.
"""
import argparse, collections, datetime, hashlib, json, os, platform, random, sys, time

HERE = os.path.dirname(os.path.abspath(__file__))
CONDS = ["none", "doc", "blind_short", "blind_long", "aware_short", "aware_long"]
MSGS = CONDS[2:]
CAP = {"short": 64, "long": 512}
LENGTH = {"short": "Use at most 40 words.", "long": "Keep as many facts as possible. Use at most 350 words."}
KNOW = {"blind": "Another agent will be asked a question about the database above. It will not see the database, and you do not know the question.",
        "aware": "Another agent will answer the question below, but it will not see the database. Do not answer the question yourself.\n\nQuestion: {q}"}
EXPLICIT = ("Write a message that gives this agent the facts it needs. The message must be understandable on its own: write complete sentences, "
            "use the full name of every person, place, organisation and work, and do not use pronouns.")


def p_sender(cond, q, db):
    know, length = cond.split("_")
    return f"Database:\n{db}\n\n{KNOW[know].replace('{q}', q)}\n\n{EXPLICIT} {LENGTH[length]}"


DATA = {"hotpot": ("data/hotpot_n512.jsonl", 331), "musique": ("data/musique_n512.jsonl", 0)}      # file, first index


def sha(p):
    return hashlib.sha256(open(p, "rb").read()).hexdigest()


def load(p):
    return [json.loads(l) for l in open(p, encoding="utf-8")] if os.path.exists(p) else []


def run(a, ds, state):
    import torch, transformers
    import run_asym as RA
    from trace_pilot import eos_ids
    RA.BOX = RA.BOX_TERSE
    data_path = os.path.join(HERE, DATA[ds][0])
    items = load(data_path)
    idxs = list(range(first(a, ds), first(a, ds) + a.n))
    rp = os.path.join(a.out, "records.jsonl")
    done = {(r["idx"], r["condition"]): r for r in load(rp)}
    log = open(os.path.join(a.out, "run.log"), "a", encoding="utf-8")

    def say(s):
        s = f"[{datetime.datetime.now():%Y-%m-%d %H:%M:%S}] {s}"
        print(s, flush=True); log.write(s + "\n"); log.flush()

    torch.manual_seed(0)
    R = state["R"] = state.get("R") or RA.Runner(a.model, False, 0.0, a.ans_max, "cuda", a.quant)
    R.model.eval()
    if "defrag" not in state:           # speed only: 4-bit loading leaves ~0.5 GiB of holes; repack the same weights contiguously
        before = torch.cuda.memory_reserved()
        for p in R.model.parameters():
            p.data = p.data.cpu()
        torch.cuda.empty_cache()
        for p in R.model.parameters():
            p.data = p.data.to("cuda")
        state["defrag"] = True
        say(f"repacked weights: reserved {before/2**30:.2f} -> {torch.cuda.memory_reserved()/2**30:.2f} GiB")
    eos = eos_ids(R)
    man = dict(started=datetime.datetime.now().isoformat(timespec="seconds"), dataset=ds, args=vars(a), python=platform.python_version(), torch=torch.__version__,
               transformers=transformers.__version__, gpu=torch.cuda.get_device_name(0), decoding="greedy argmax", thinking=False, caps=CAP,
               model_commit=getattr(R.model.config, "_commit_hash", None),
               sha256={f: sha(os.path.join(HERE, f)) for f in (DATA[ds][0], "p0_headroom.py", "run_asym.py", "trace_pilot.py", "P0_PREREG_VI.md")},
               items=[dict(idx=i, id=items[i]["id"]) for i in idxs],
               templates={"receiver_doc": RA.p_answer("{q}", db="{db}"), "receiver_msg": RA.p_answer("{q}", notes="{message}"), "receiver_none": RA.p_answer("{q}"),
                          **{c: p_sender(c, "{q}", "{db}") for c in MSGS}})
    with open(os.path.join(a.out, "manifest.json"), "a" if done else "w", encoding="utf-8") as f:
        f.write(json.dumps(man, ensure_ascii=False, indent=1) + "\n")
    say(f"init {a.model} {a.quant} gpu={torch.cuda.memory_allocated()/2**30:.2f}GiB already_done={len(done)}")

    @torch.no_grad()
    def gen(users, caps):
        """greedy decoding of a left-padded batch; each row has its own token cap; positions start at 0 for every row"""
        enc = [R.encode(u)[:2] for u in users]
        dev, B, L = enc[0][1].device, len(users), max(e[1].shape[1] for e in enc)
        x = torch.full((B, L), R.tok.pad_token_id or 0, dtype=torch.long, device=dev)
        mask = torch.zeros((B, L), dtype=torch.long, device=dev)
        for b, (_, ids) in enumerate(enc):
            x[b, L - ids.shape[1]:] = ids[0]
            mask[b, L - ids.shape[1]:] = 1
        pos = (mask.cumsum(-1) - 1).clamp(min=0)
        t, past, out, stop, end = time.time(), None, [[] for _ in users], [None] * B, [0.0] * B
        step = 0
        while None in stop:
            o = R.model(input_ids=x, attention_mask=mask, position_ids=pos, past_key_values=past, use_cache=True, return_dict=True, logits_to_keep=1)
            past = o.past_key_values
            step += 1
            if step % 16 == 1:          # speed only: do not let cached blocks fill the 4 GB GPU and spill to system RAM
                torch.cuda.empty_cache()
            nxt = o.logits[:, -1].argmax(-1).tolist()
            for b in range(B):
                if stop[b] is None:
                    if nxt[b] in eos:
                        stop[b] = "eos"
                    else:
                        out[b].append(nxt[b])
                        if len(out[b]) >= caps[b]:
                            stop[b] = "cap"
                    end[b] = round(time.time() - t, 2)
            x = torch.tensor(nxt, device=dev)[:, None]
            mask = torch.cat([mask, torch.ones((B, 1), dtype=mask.dtype, device=dev)], 1)
            pos = pos[:, -1:] + 1
        del past, o
        torch.cuda.empty_cache()
        return [dict(prompt=enc[b][0], prompt_tokens=enc[b][1].shape[1], output=R.tok.decode(out[b], skip_special_tokens=True).strip(), output_ids=out[b],
                     output_tokens=len(out[b]), stop=stop[b], seconds=end[b], batch=B) for b in range(B)]

    with open(rp, "a", encoding="utf-8") as jl:
        for k, i in enumerate(idxs):
            it, t0, line = items[i], time.time(), []
            q, db, golds = it["question"], it["database"], it["gold"]
            for c in CONDS:
                if (i, c) not in done:
                    sender = gen([p_sender(c, q, db)], [CAP[c.split("_")[1]]])[0] if c in MSGS else None
                    msg = sender["output"] if sender else None
                    recv = gen([RA.p_answer(q, db=db if c == "doc" else None, notes=msg)], [a.ans_max])[0]
                    pred, em, f1, _ = RA.score(recv["output"], golds)
                    src = msg if sender else (db if c == "doc" else "")
                    r = dict(dataset=ds, idx=i, id=it["id"], type=it["meta"]["type"], condition=c, question=q, gold=golds, pred=pred, em=em, f1=f1,
                             gold_in_input=float(any(RA._norm(g) and RA._norm(g) in RA._norm(src) for g in golds)),
                             truncated=bool(sender and sender["stop"] == "cap"), sender=sender, receiver=recv,
                             time=datetime.datetime.now().isoformat(timespec="seconds"))
                    jl.write(json.dumps(r, ensure_ascii=False) + "\n"); jl.flush()
                    done[i, c] = r
                r = done[i, c]
                line.append(f"{c}={int(r['em'])}" + (f"({r['sender']['output_tokens']}t{'!' if r['truncated'] else ''})" if r["sender"] else ""))
            say(f"{k+1}/{len(idxs)} idx={i} {time.time()-t0:.0f}s peak={torch.cuda.max_memory_allocated()/2**30:.2f}GiB " + " ".join(line))
    say("DONE")


def first(a, ds):
    return DATA[ds][1] if a.start is None else a.start


def report(a, ds):
    rows = load(os.path.join(a.out, "records.jsonl"))
    by = collections.defaultdict(dict)
    for r in rows:
        assert r["condition"] not in by[r["idx"]], "duplicate row"
        by[r["idx"]][r["condition"]] = r
    ids = sorted(i for i in by if len(by[i]) == len(CONDS))
    n, S = len(ids), {}
    rng = random.Random(0)
    boots = [[rng.choice(ids) for _ in ids] for _ in range(10000)]
    for c in CONDS:
        R = [by[i][c] for i in ids]
        m = lambda f: sum(f(r) for r in R) / n
        s = dict(em=100 * m(lambda r: r["em"]), correct=int(sum(r["em"] for r in R)), f1=100 * m(lambda r: r["f1"]), gold_in_input=100 * m(lambda r: r["gold_in_input"]),
                 receiver_hit_cap=sum(r["receiver"]["stop"] == "cap" for r in R))
        if c in MSGS:
            d = {i: by[i]["doc"]["em"] - by[i][c]["em"] for i in ids}
            b = sorted(100 * sum(d[i] for i in bs) / n for bs in boots)
            tk = sorted(r["sender"]["output_tokens"] for r in R)
            s.update(headroom=100 * sum(d.values()) / n, ci95=[b[249], b[9749]], doc_only=sum(v > 0 for v in d.values()), msg_only=sum(v < 0 for v in d.values()),
                     tokens_median=tk[n // 2], tokens_mean=sum(tk) / n, tokens_max=tk[-1], truncated=sum(r["truncated"] for r in R))
        S[c] = s
    out = dict(dataset=ds, n=n, incomplete=[i for i in by if i not in ids], gate_points=10, gate_pass=[c for c in MSGS if S[c]["headroom"] >= 10 - 1e-9], conditions=S)
    json.dump(out, open(os.path.join(a.out, "summary.json"), "w", encoding="utf-8"), indent=1)
    print(json.dumps(out, indent=1))
    with open(os.path.join(a.out, "trace.md"), "w", encoding="utf-8") as f:
        f.write(f"# P0 trace, {ds}, {n} items\n\nFull prompts and token ids: `records.jsonl` (same idx and condition).\n\n| idx | gold | " + " | ".join(CONDS) + " |\n|" + "---|" * (len(CONDS) + 2) + "\n")
        for i in ids:
            f.write(f"| [{i}](#idx-{i}) | {by[i]['doc']['gold'][0]} | " + " | ".join("1" if by[i][c]["em"] else "0" for c in CONDS) + " |\n")
        for i in ids:
            r = by[i]["doc"]
            p = r["receiver"]["prompt"]
            db = p[p.index("Database:\n") + 10: p.rindex("\n\nQuestion: ")]
            f.write(f"\n## idx {i}\n\n- id: {r['id']} ({r['type']})\n- question: **{r['question']}**\n- gold: **{r['gold'][0]}**\n\n<details><summary>document</summary>\n\n{db}\n\n</details>\n")
            for c in CONDS:
                r = by[i][c]
                f.write(f"\n**{c}**: {'correct' if r['em'] else 'WRONG'}, F1 {r['f1']:.2f}, pred: `{r['pred']}`, raw: `{r['receiver']['output']}`\n")
                if r["sender"]:
                    f.write(f"\n> " + r["sender"]["output"].replace("\n", "\n> ") + f"\n\n({r['sender']['output_tokens']} tokens, stop={r['sender']['stop']}, gold in message: {'yes' if r['gold_in_input'] else 'no'})\n")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen3-4B")
    ap.add_argument("--quant", default="4bit", choices=["4bit", "none"])
    ap.add_argument("--start", type=int, default=None, help="default: the frozen first index of each dataset")
    ap.add_argument("--datasets", default="hotpot,musique")
    ap.add_argument("--n", type=int, default=50)
    ap.add_argument("--ans_max", type=int, default=64)
    ap.add_argument("--out", default=os.path.join(HERE, "runs", "p0"))
    ap.add_argument("--report", action="store_true")
    a = ap.parse_args()
    for s_ in (sys.stdout, sys.stderr):
        s_.reconfigure(encoding="utf-8", errors="replace")
    root, state = a.out, {}
    for ds in a.datasets.split(","):
        a.out = os.path.join(root, ds)
        os.makedirs(a.out, exist_ok=True)
        if not a.report:
            run(a, ds, state)
        report(a, ds)
