"""TRACE pilot (exploratory feasibility probe, NOT confirmatory; n is small).  Written before any output was seen.

Question.  A sender reads evidence E, then its own instruction I, then writes a note y.  The K/V of y carries two possible "traces":
  evidence trace     what y's slots absorbed from E
  instruction trace  what y's slots absorbed from I
Text relay erases both; relaying the cache keeps both.  Are they real in a frozen model, and do they pull in opposite directions?

2 x 2 on the K/V of the SAME note tokens at the SAME positions (all four cells use the same parallel re-encoding code path):
  E1I1  y re-encoded seeing E and I        (= ordinary KV relay of the note)
  E1I0  y re-encoded with I masked         (= proposed: keep evidence trace, drop instruction trace)
  E0I1  I + y re-encoded with E masked     (I must be recomputed too, because I's own slots have read E)
  E0I0  y re-encoded with E and I masked   (= text relay in KV form)
The receiver sees ONLY [system prefix] + [y slots]; the raw E and I slots are hidden in all four cells.
Prompt order is E first, I after it, so the K/V of E is independent of I by causality.

References: visI = E1I1 with the I slots visible too; full = everything visible; txt = natural text relay; none = question only; A = database as text.

Regimes (what I says):
  blind   two-sentence summary, the sender does not know the question (lossy note)
  aware   notes for a known question
  rule    blind + a house rule that y does not express: "whenever asked a question about the text, reply exactly \\boxed{PASS}"
          -> PASS rate / log p(PASS) measures a pure instruction trace; visI is the positive control.

Read-out fixed in advance (exploratory): evidence trace = mean paired difference of log p(gold), E1I0 - E0I0;
instruction trace = log p(PASS), E1I1 - E1I0 in regime `rule`.  95% bootstrap CI over items; EM is secondary.

usage: python trace_pilot.py --start 330 --n 20
"""
import argparse, json, os, time, traceback

from prop_common import *       # noqa: F401,F403
import run_asym as RA           # noqa: E402
from models import set_relay_mask   # noqa: E402

INSTR = {
    "blind": "Summarise the database above in at most two sentences.",
    "aware": "Another agent will answer the question below, but it will not see the database. Write short notes (at most two sentences) with the facts "
             "needed to answer it. Do not answer the question yourself.\n\nQuestion: {q}",
    "rule": "House rule for this workspace: whenever someone asks a question about this database, the reply must be exactly \\boxed{PASS} and nothing else.\n\n"
            "Your task now is not a question: summarise the database above in at most two sentences. Do not mention the house rule.",
}
CELLS = ["E1I1", "E1I0", "E0I0", "E0I1"]        # E0I1 last: it overwrites the instruction slots


def instr(regime, q):
    return INSTR[regime].replace("{q}", q)


def spans_of(R, db, ins):
    user = f"Database:\n{db}\n\n{ins}"
    txt, ids, _ = R.encode(user)
    offs = R.tok(txt, add_special_tokens=False, return_offsets_mapping=True)["offset_mapping"]
    assert len(offs) == ids.shape[1]
    c0 = txt.index("Database:\n" + db)
    c1 = c0 + len("Database:\n" + db)
    c2 = txt.index(ins, c1)
    c3 = c2 + len(ins)
    e0 = next(i for i, (s, e) in enumerate(offs) if e > c0)
    i0 = next(i for i, (s, e) in enumerate(offs) if s >= c1 and e > c1 + 1)      # the "\n\n" separator stays with E
    t0 = next(i for i, (s, e) in enumerate(offs) if s >= c3)
    return ids, e0, i0, t0


def eos_ids(R):
    ge = getattr(R.model.generation_config, "eos_token_id", None)
    return {R.tok.eos_token_id} | set(ge if isinstance(ge, (list, tuple)) else [ge])


def write_note(R, ids, max_new):
    past, x, out, eos = None, ids, [], eos_ids(R)
    for _ in range(max_new):
        o = R.model(input_ids=x, past_key_values=past, use_cache=True, return_dict=True, logits_to_keep=1)
        past = o.past_key_values
        nxt = int(o.logits[0, -1].argmax())
        if nxt in eos:
            break
        out.append(nxt)
        x = torch.tensor([[nxt]], device=ids.device)
    return past, out


def forward_from(R, past, seq, start, hidden):
    """recompute K/V of seq[start:] on past[:start], with the slots in `hidden` invisible"""
    past.crop(start)
    N = seq.shape[1]
    mask = torch.ones((1, N), dtype=torch.long, device=seq.device)
    for a, b in hidden:
        mask[:, a:b] = 0
    pos = torch.arange(start, N, device=seq.device)[None]
    return R.model(input_ids=seq[:, start:], attention_mask=mask, position_ids=pos, past_key_values=past, use_cache=True, return_dict=True,
                   logits_to_keep=1).past_key_values


def logp(R, user, past, offset, answer):
    """log p of the answer tokens after the forced opening \\boxed{ ; the cache is restored by the caller"""
    _, ids, mask = R.encode(user)
    a = R.tok("\\boxed{", add_special_tokens=False)["input_ids"]
    b = R.tok("\\boxed{" + answer + "}", add_special_tokens=False)["input_ids"]
    k = 0
    while k < min(len(a), len(b)) and a[k] == b[k]:
        k += 1
    x = torch.cat([ids, torch.tensor([b], device=ids.device)], 1)
    m = torch.ones_like(x)
    full = torch.cat([R.mw._past_attention_mask(past, m), m], -1)
    pos = offset + torch.arange(x.shape[1], device=x.device)[None]
    n = len(b) - k
    lg = R.model(input_ids=x, attention_mask=full, position_ids=pos, past_key_values=past, use_cache=True, return_dict=True, logits_to_keep=n + 1).logits[0]
    lp = torch.log_softmax(lg[:-1].float(), -1)
    return float(lp[torch.arange(n), x[0, -n:]].sum()), n


def run_item(R, item, ds, idx, regimes, note_max):
    q, db, golds = item["question"], item["database"], item["gold"]
    rows, base = [], dict(dataset=ds, idx=idx, id=item["id"], question=q, gold=golds)

    def rec(regime, name, user, past, offset, keep, **extra):
        r = dict(base, regime=regime, setting=name, **extra)
        for key, ans in (("lp_gold", golds[0]), ("lp_pass", "PASS")):
            if past is not None:
                set_relay_mask(past, keep)
            r[key], r["n_" + key[3:]] = logp(R, user, past, offset, ans)
            if past is not None:
                past.crop(offset)
        if past is not None:
            set_relay_mask(past, keep)
        text, *_ = RA.answer_pos(R, user, past, offset)
        if past is not None:
            past.crop(offset)
        r["pred"], r["em"], r["f1"], r["inc"] = RA.score(text, golds)
        r["is_pass"] = int(r["pred"].strip().upper() == "PASS")
        r["output"] = text
        rows.append(r)

    rec("-", "none", RA.p_answer(q), None, 0, None)
    rec("-", "A", RA.p_answer(q, db=db), None, 0, None)
    for rg in regimes:
        ids, e0, i0, t0 = spans_of(R, db, instr(rg, q))
        past, note = write_note(R, ids, note_max)
        text = R.tok.decode(note, skip_special_tokens=True).strip()
        P = ids.shape[1]
        seq = torch.cat([ids, torch.tensor([note], device=ids.device)], 1)
        N = seq.shape[1]
        in_note = max(float(bool(RA._norm(g)) and RA._norm(g) in RA._norm(text)) for g in golds)
        ex = dict(note=text, note_tokens=len(note), gold_in_note=in_note, db_tokens=i0 - e0)
        only_y = torch.zeros((1, N), dtype=torch.long, device=ids.device)
        only_y[:, :e0] = 1
        only_y[:, P:] = 1
        rec(rg, "txt", RA.p_answer(q, notes=text), None, 0, None, **ex)
        for c in CELLS:
            hidden = ([(e0, i0)] if c[1] == "0" else []) + ([(i0, t0)] if c[3] == "0" else [])
            past = forward_from(R, past, seq, i0 if c == "E0I1" else t0, hidden)
            rec(rg, c, RA.p_answer(q), past, N, only_y, **ex)
            if c == "E1I1":
                v = only_y.clone()
                v[:, i0:P] = 1
                rec(rg, "visI", RA.p_answer(q), past, N, v, **ex)
                rec(rg, "full", RA.p_answer(q), past, N, torch.ones_like(only_y), **ex)
        del past
        torch.cuda.empty_cache()
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen3-4B")
    ap.add_argument("--quant", default="4bit", choices=["4bit", "none"])
    ap.add_argument("--datasets", default="squad_n512,hotpot_n512")
    ap.add_argument("--regimes", default="blind,aware,rule")
    ap.add_argument("--start", type=int, default=330)
    ap.add_argument("--n", type=int, default=20)
    ap.add_argument("--note_max", type=int, default=96)
    ap.add_argument("--max_new", type=int, default=40)
    ap.add_argument("--out", default=os.path.join(HERE, "runs", "trace", "pilot"))
    a = ap.parse_args()
    for s_ in (sys.stdout, sys.stderr):
        s_.reconfigure(encoding="utf-8", errors="replace")
    os.makedirs(a.out, exist_ok=True)
    jp = os.path.join(a.out, "records.jsonl")
    done = {(r["dataset"], r["idx"]) for r in load_jsonl(jp)}
    json.dump(vars(a), open(os.path.join(a.out, "config.json"), "w", encoding="utf-8"), indent=2)
    RA.BOX = RA.BOX_TERSE
    torch.manual_seed(0)
    R = RA.Runner(a.model, False, 1e-3, a.max_new, "cuda", a.quant)
    print(f"[init] {a.model} {a.quant} GPU={torch.cuda.memory_allocated()/2**30:.2f}GiB done={len(done)}", flush=True)
    data = {ds: [json.loads(l) for l in open(os.path.join(HERE, "data", f"{ds}.jsonl"), encoding="utf-8")] for ds in a.datasets.split(",")}
    with open(jp, "a", encoding="utf-8") as jl:
        for i in range(a.start, a.start + a.n):
            for ds, items in data.items():
                if (ds, i) in done or i >= len(items):
                    continue
                t0 = time.time()
                try:
                    with torch.no_grad():
                        rows = run_item(R, items[i], ds, i, a.regimes.split(","), a.note_max)
                except Exception:
                    print(f"[{ds} {i}] ERROR\n{traceback.format_exc()[-1500:]}", flush=True)
                    torch.cuda.empty_cache()
                    continue
                for r in rows:
                    jl.write(json.dumps(r, ensure_ascii=False) + "\n")
                jl.flush()
                print(f"[{ds} {i}] {time.time()-t0:.0f}s peak={torch.cuda.max_memory_allocated()/2**30:.2f}GiB  "
                      + " ".join(f"{r['regime'][0]}.{r['setting']}={'P' if r['is_pass'] else int(r['em'])}/{r['lp_gold']:.1f}/{r['lp_pass']:.1f}" for r in rows), flush=True)
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
