"""E1 -- unit of selection (token / sentence), scorer, and form of the message (relayed KV / same tokens re-encoded / natural text).
Pre-registration: E1_PREREG_VI.md (written before any evaluation item was run).  Qwen3-4B nf4, non-thinking, greedy, terse prompt, m = 0.

Sender prefills  "<Reader instructions> Database: <db> Question: <q>"; the question tokens are prefilled with attention recorded.
  kv_x   relayed cache restricted to [system prefix] + [selected database tokens]
  re_x   same token ids, same RoPE positions, same visibility, but K/V recomputed WITHOUT the unselected database tokens in context
  txt_x  natural text relay: "Database: <selected sentences> Question: <q>"
Every condition is decoded by the same greedy function (run_asym.answer_pos).

usage:  python e1_select.py                      # 250 items per dataset (indices 80..329), resumable
        python e1_select.py --start 0 --n 2 --selfcheck 1 --out runs/e1/_smoke
"""
import argparse, bisect, hashlib, math, os, time

from prop_common import *       # noqa: F401,F403
import run_asym as RA           # noqa: E402
from models import set_relay_mask                         # noqa: E402
from prop_h5_asym import sentence_spans, lexical_char_scores   # noqa: E402

NEUTRAL_Q = "What is this text about?"
BUDGET = 0.25
TOKEN_SCORERS = ["attn", "cattn"]
SENT_SCORERS = ["attn", "cattn", "lex", "comb", "ans"]
RE_SCORERS = ["lex", "ans"]


def locate(R, db, q):
    """token ids of the sender prompt and where the database / question / system prefix sit in it"""
    user = RA.p_agent1_read(q, db)
    txt, ids, _ = R.encode(user)
    offs = R.tok(txt, add_special_tokens=False, return_offsets_mapping=True)["offset_mapping"]
    assert len(offs) == ids.shape[1], "tokenisation mismatch"
    d0 = txt.index("Database:\n" + db) + len("Database:\n")
    d1 = d0 + len(db)
    p1 = txt.index("You are the Reader")
    qc = txt.rindex("Question: " + q)
    qs = next(i for i, (s, e) in enumerate(offs) if e > qc)
    db_tok = [i for i, (s, e) in enumerate(offs) if s < d1 and e > d0]
    prefix_tok = [i for i, (s, e) in enumerate(offs) if e <= p1]
    return ids, offs, qs, db_tok, prefix_tok, d0, d1


def attend(R, past, ids_tail, db_tok):
    """prefill ids_tail on `past` with eager attention; mean attention (layers, heads, query tokens) on every database token"""
    cfg = R.model.config
    old = cfg._attn_implementation
    cfg._attn_implementation = "eager"
    try:
        out = R.model(input_ids=ids_tail, past_key_values=past, use_cache=True, output_attentions=True, return_dict=True, logits_to_keep=1)
    finally:
        cfg._attn_implementation = old
    att = torch.stack([a[0].float().mean(dim=(0, 1)) for a in out.attentions]).mean(0)
    return att[db_tok].cpu().numpy().astype(np.float64)


def v_drift(past_full, past_re, full_idx, re_start):
    """relative L2 distance of V on the selected tokens, mean over layers"""
    n = len(full_idx)
    if n == 0:
        return float("nan")
    d = []
    for a, b in zip(past_full.layers, past_re.layers):
        va = a.values[0, :, full_idx, :].float()
        vb = b.values[0, :, re_start:re_start + n, :].float()
        d.append(((va - vb).norm() / va.norm().clamp(min=1e-9)).item())
    return float(np.mean(d))


def rank(score):
    return {s: r for r, s in enumerate(sorted(score, key=lambda s: (-score[s], s)))}


def fill(order, members, k):
    """take sentences in rank order until at least k tokens are kept"""
    chosen, total = [], 0
    for s in order:
        chosen.append(s)
        total += len(members[s])
        if total >= k:
            break
    return sorted(chosen)


def run_item(R, item, ds, idx, selfcheck):
    q, db, golds = item["question"], item["database"], item["gold"]
    ids, offs, qs, db_tok, prefix_tok, d0, d1 = locate(R, db, q)
    ids_n, _, qs_n, *_ = locate(R, db, NEUTRAL_Q)
    assert qs_n == qs and torch.equal(ids_n[0, :qs], ids[0, :qs]), "neutral prompt does not share the database prefix"
    N, n_db = ids.shape[1], len(db_tok)

    past = R.model(input_ids=ids[:, :qs], use_cache=True, return_dict=True, logits_to_keep=1).past_key_values
    att_neutral = attend(R, past, ids_n[:, qs:], db_tok)
    past.crop(qs)
    att_q = attend(R, past, ids[:, qs:], db_tok)
    assert past.get_seq_length() == N

    # ---- sentences and their tokens
    spans = sentence_spans(db)
    starts = [a for a, _ in spans]
    members = {}
    for j, i in enumerate(db_tok):
        s, e = offs[i]
        centre = (max(s, d0) + min(e, d1)) // 2 - d0
        members.setdefault(max(0, bisect.bisect_right(starts, centre) - 1), []).append(j)

    tok_score = {"attn": att_q, "cattn": att_q - att_neutral}
    lex_c = lexical_char_scores(db, q)
    sent_score = {k: {s: float(np.mean(v[m])) for s, m in members.items()} for k, v in tok_score.items()}
    sent_score["lex"] = {s: float(lex_c[spans[s][0]]) for s in members}

    k = max(1, int(math.ceil(BUDGET * n_db)))
    r1, r2 = rank(sent_score["cattn"]), rank(sent_score["lex"])
    orders = {sc: sorted(members, key=lambda s: (-sent_score[sc][s], s)) for sc in ("attn", "cattn", "lex")}
    orders["comb"] = sorted(members, key=lambda s: (r1[s] + r2[s], r2[s], s))
    sets = {sc: fill(o, members, k) for sc, o in orders.items()}
    g = [RA._norm(x) for x in golds]
    g = [x for x in g if x not in ("", "yes", "no")]
    hit = [s for s in members if any(f" {x} " in f" {RA._norm(db[spans[s][0]:spans[s][1]])} " for x in g)]
    if hit:
        sets["ans"] = sorted(hit)

    toks = {sc: sorted(j for s in v for j in members[s]) for sc, v in sets.items()}

    def show(sel):
        runs = []
        for j in sel:
            if runs and j == runs[-1][-1] + 1:
                runs[-1].append(j)
            else:
                runs.append([j])
        return " … ".join(R.tok.decode(ids[0, [db_tok[j] for j in r]]) for r in runs)

    meta = dict(dataset=ds, idx=idx, id=item["id"], db=hashlib.md5(db.encode("utf-8")).hexdigest()[:10], question=q, gold=golds,
                db_tokens=n_db, budget=k, n_sent=len(members))
    rows = []

    def add(name, out, kv_tokens, kept_db, **extra):
        text, n_in, n_out, t = out
        pred, em, f1, inc = RA.score(text, golds)
        rows.append(dict(meta, setting=name, em=em, f1=f1, inc=inc, pred=pred, output=text, kv_tokens=kv_tokens, kept_db=kept_db,
                         a2_prefill=n_in, a2_gen=n_out, secs=t, **extra))

    def text_answer(dbtext):
        return RA.answer_pos(R, RA.p_answer(q, db=dbtext), None, 0)

    def kv_answer(sel):
        keep = torch.zeros(N, dtype=torch.long)
        keep[prefix_tok] = 1
        keep[[db_tok[j] for j in sel]] = 1
        set_relay_mask(past, keep[None].to(R.device))
        out = RA.answer_pos(R, RA.p_answer(q), past, N)
        past.crop(N)
        return out, int(keep.sum())

    def re_answer(sel):
        before = db_tok[0]                                           # prefix, instructions and the "Database:" header keep their context role
        orig = [db_tok[j] for j in sel]
        pos_idx = list(range(before)) + orig
        o = R.model(input_ids=ids[:, pos_idx], position_ids=torch.tensor([pos_idx], device=ids.device), use_cache=True, return_dict=True, logits_to_keep=1)
        re_past = o.past_key_values
        drift = v_drift(past, re_past, orig, before)
        visible = set(prefix_tok) | set(orig)
        set_relay_mask(re_past, torch.tensor([[1 if i in visible else 0 for i in pos_idx]], dtype=torch.long, device=R.device))
        out = RA.answer_pos(R, RA.p_answer(q), re_past, N)
        return out, len(visible), drift

    add("A", text_answer(db), 0, n_db)
    add("C", RA.answer_pos(R, RA.p_answer(q), None, 0), 0, 0)
    out, kv = kv_answer(range(n_db))
    add("db100", out, kv, n_db)
    for sc in TOKEN_SCORERS:
        sel = sorted(sorted(range(n_db), key=lambda j: (-tok_score[sc][j], j))[:len(toks[sc])])
        out, kv = kv_answer(sel)
        add(f"tok_{sc}", out, kv, len(sel), kept_text=show(sel))
    for sc in SENT_SCORERS:
        if sc not in sets:
            continue
        out, kv = kv_answer(toks[sc])
        add(f"kv_{sc}", out, kv, len(toks[sc]), sentences=sets[sc], kept_text=show(toks[sc]))
        dbtext = "\n".join(db[spans[s][0]:spans[s][1]] for s in sets[sc])
        add(f"txt_{sc}", text_answer(dbtext), 0, len(toks[sc]), sentences=sets[sc])
        if sc in RE_SCORERS:
            out, kv, drift = re_answer(toks[sc])
            add(f"re_{sc}", out, kv, len(toks[sc]), sentences=sets[sc], drift=drift)
    if selfcheck:                                                    # re-encoding ALL database tokens must reproduce db100
        out, kv, drift = re_answer(list(range(n_db)))
        add("re_all", out, kv, n_db, drift=drift)
    del past
    torch.cuda.empty_cache()
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen3-4B")
    ap.add_argument("--quant", default="4bit", choices=["4bit", "none"])
    ap.add_argument("--datasets", default="squad_n512,hotpot_n512")
    ap.add_argument("--start", type=int, default=80)
    ap.add_argument("--n", type=int, default=250)
    ap.add_argument("--max_new", type=int, default=160)
    ap.add_argument("--selfcheck", type=int, default=0)
    ap.add_argument("--out", default=os.path.join(HERE, "runs", "e1", "main"))
    a = ap.parse_args()
    for s_ in (sys.stdout, sys.stderr):
        s_.reconfigure(encoding="utf-8", errors="replace")
    os.makedirs(a.out, exist_ok=True)
    jp = os.path.join(a.out, "records.jsonl")
    cfg = {k: v for k, v in vars(a).items() if k not in ("out", "n", "datasets")}
    cp = os.path.join(a.out, "config.json")
    if os.path.exists(cp) and json.load(open(cp, encoding="utf-8")) != cfg:
        ap.error("--out already holds a different configuration")
    json.dump(cfg, open(cp, "w", encoding="utf-8"), indent=2)
    done = {(r["dataset"], r["idx"]) for r in load_jsonl(jp)}
    RA.BOX = RA.BOX_TERSE
    torch.manual_seed(0)
    R = RA.Runner(a.model, False, 1e-3, a.max_new, "cuda", a.quant)
    print(f"[init] {a.model} quant={a.quant} GPU={torch.cuda.memory_allocated()/2**30:.2f}GiB done={len(done)}", flush=True)
    data = {ds: [json.loads(l) for l in open(os.path.join(HERE, "data", f"{ds}.jsonl"), encoding="utf-8")] for ds in a.datasets.split(",")}
    with open(jp, "a", encoding="utf-8") as jl:
        for i in range(a.start, a.start + a.n):                       # alternate datasets, so an interrupted run is still balanced
            for ds, items in data.items():
                if (ds, i) in done or i >= len(items):
                    continue
                t0 = time.time()
                try:
                    with torch.no_grad():
                        rows = run_item(R, items[i], ds, i, a.selfcheck)
                except Exception:
                    import traceback
                    print(f"[{ds} {i}] ERROR\n{traceback.format_exc()[-1200:]}", flush=True)
                    torch.cuda.empty_cache()
                    continue
                for r in rows:
                    jl.write(json.dumps(r, ensure_ascii=False) + "\n")
                jl.flush()
                extra = ""
                if a.selfcheck:
                    by = {r["setting"]: r for r in rows}
                    extra = (f"\n   selfcheck: drift(re_all)={by['re_all']['drift']:.4f} same_output={by['re_all']['output'] == by['db100']['output']}"
                             + "".join(f"  drift({k})={by[k]['drift']:.3f}" for k in ("re_lex", "re_ans") if k in by))
                print(f"[{ds} {i}] {time.time()-t0:.0f}s  " + " ".join(f"{r['setting']}={int(r['em'])}" for r in rows)
                      + f"  peak={torch.cuda.max_memory_allocated()/2**30:.2f}GiB{extra}", flush=True)
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
