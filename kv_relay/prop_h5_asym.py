"""H5 -- on the asymmetric public tasks (SQuAD, HotpotQA) the information is in the KV of the DATABASE tokens (Kdb0 ~ B0, earlier study).
Can the relayed KV be pruned further, to the top-p % of the database tokens?  (H5a)   Does the receiver read the database stored in the KV, or its prior? (H5c)
See PROPOSAL_PREREG_VI.md.  Qwen3-4B nf4, non-thinking, greedy, terse prompt, m = 0 (no latent step: earlier result: latents add nothing here).

Agent 1 reads  "<Reader instructions> Database: <db> Question: <q>"  (two-stage prefill: everything before the question, then the question tokens with
attention recorded; the cache is identical to a one-pass prefill up to bf16 noise).  The relayed cache is then restricted to
        [system prefix] + [selected database tokens]           (instructions, question and template suffix are NOT relayed, as in Kdb0)
Agent 2 sees  "Question: <q> ... \\boxed{}"  with explicit positions n1, i.e. exactly where it would stand in B0.
Selection rules for the database tokens:
   attn    attention paid by Agent 1's own question tokens to each database token (mean over layers, heads, question tokens)
   lex     sentence-level IDF-weighted word overlap with the question (no model)
   rand    random tokens
   head    the first p % of the database
   oracle  the sentence(s) that contain the gold answer (upper bound; uses the label)
References: A (question + database as text), C (question only), B0 (everything relayed, repo path), all100 (everything relayed, this script's cache),
db100 (all database tokens = Kdb0), X0 (Agent 1 reads the RIGHT question with ANOTHER item's database: H5c).
Writes <out>/records.jsonl (one row per item x setting; resumable per item).
"""
import argparse, math, os, re, time

from prop_common import *       # noqa: F401,F403
import run_asym as RA           # noqa: E402
from models import set_relay_mask      # noqa: E402

STOP = set("the a an of in on at to for and or is are was were be been by with as from that this which who whom whose what when where how why did does do has have had it its into than then their there they he she his her him them not no yes".split())
PS = {"attn": [10, 25, 50, 75], "lex": [10, 25, 50, 75], "rand": [25, 50], "head": [25, 50]}


def words(s):
    return [w for w in re.findall(r"[a-z0-9]+", s.lower()) if w not in STOP and len(w) > 1]


def sentence_spans(db):
    spans, start = [], 0
    for mt in re.finditer(r"(?<=[.!?])\s+|\n+", db):
        if mt.start() > start:
            spans.append((start, mt.start()))
        start = mt.end()
    if start < len(db):
        spans.append((start, len(db)))
    return spans


def lexical_char_scores(db, q, golds=None):
    """per-character score (constant inside a sentence). golds given -> oracle scores (1 for sentences containing the gold, else lexical/1000)."""
    spans = sentence_spans(db)
    qw = set(words(q))
    sw = [set(words(db[a:b])) for a, b in spans]
    df = {w: sum(w in s for s in sw) for w in qw}
    lex = [sum(math.log(1 + len(spans) / df[w]) for w in qw if w in s) for s in sw]
    score = np.zeros(len(db))
    for (a, b), l, s in zip(spans, lex, sw):
        v = l
        if golds is not None:
            hit = any(RA._norm(g) and RA._norm(g) in RA._norm(db[a:b]) for g in golds)
            v = 1000.0 + l if hit else l / 1000.0
        score[a:b] = v
    return score


def select(rule, p, n_db, tok_score, rng):
    """indices (0..n_db-1) of the kept database tokens"""
    k = max(1, int(math.ceil(p / 100.0 * n_db)))
    if rule == "head":
        return list(range(k))
    if rule == "rand":
        return sorted(rng.sample(range(n_db), k))
    order = sorted(range(n_db), key=lambda i: (-tok_score[i], i))
    return sorted(order[:k])


@torch.no_grad()
def agent1_cache(R, item):
    """two-stage prefill of the Reader prompt; returns (past, ids, enc_offsets, d0tok, d1tok, prefix_tok, att_db[ n_db ]) with attention of the question tokens on the database tokens"""
    q, db = item["question"], item["database"]
    user = RA.p_agent1_read(q, db)
    txt, ids, _ = R.encode(user)
    enc = R.tok(txt, add_special_tokens=False, return_offsets_mapping=True)
    assert len(enc["input_ids"]) == ids.shape[1]
    d0 = txt.index("Database:\n" + db) + len("Database:\n")
    d1 = d0 + len(db)
    p1 = txt.index("You are the Reader")
    qc = txt.rindex("Question: " + q)
    offs = enc["offset_mapping"]
    qs = next(i for i, (s0, e0) in enumerate(offs) if e0 > qc)
    db_tok = [i for i, (s0, e0) in enumerate(offs) if s0 < d1 and e0 > d0]
    prefix_tok = [i for i, (s0, e0) in enumerate(offs) if e0 <= p1]
    cfgm = R.model.config
    old = cfgm._attn_implementation
    out1 = R.model(input_ids=ids[:, :qs], use_cache=True, return_dict=True)
    past = out1.past_key_values
    cfgm._attn_implementation = "eager"
    try:
        out2 = R.model(input_ids=ids[:, qs:], past_key_values=past, use_cache=True, output_attentions=True, return_dict=True)
    finally:
        cfgm._attn_implementation = old
    N = ids.shape[1]
    att = torch.stack([a[0].float().mean(dim=(0, 1)) for a in out2.attentions]).mean(0).cpu().numpy()      # [N] mean over layers/heads/question tokens
    del out2
    return past, ids, offs, db_tok, prefix_tok, att[db_tok], N, d0, d1


def run_item(R, item, other, ds, idx, rng, n_per_cond_log):
    rows = []
    gold = item["gold"]

    def row(st, text, n_in, n_out, t, kv_tokens, **extra):
        pred, em, f1, inc = RA.score(text, gold)
        r = dict(dataset=ds, idx=idx, id=item["id"], setting=st, em=em, f1=f1, inc=inc, pred=pred, output=text, kv_tokens=kv_tokens, a2_prefill=n_in,
                 a2_gen=n_out, secs=t, question=item["question"], gold=gold, **extra)
        rows.append(r)

    # references through the repo's own path (same as the earlier study)
    base = RA.run_item(R, item, other, ["A", "C", "B0", "X0"], None)
    for st, r in base.items():
        pred, em, f1, inc = RA.score(r["output"], gold)
        extra = {}
        if st == "X0":
            pn = RA._norm(pred)
            extra = dict(pred_in_other_db=bool(pn and pn in RA._norm(other["database"])), pred_unknown=("unknown" in pn),
                         pred_eq_gold=bool(em))
        rows.append(dict(dataset=ds, idx=idx, id=item["id"], setting=st, em=em, f1=f1, inc=inc, pred=pred, output=r["output"], kv_tokens=r["kv_tokens"],
                         a2_prefill=r["a2_prefill"], a2_gen=r["a2_gen"], secs=r["t1"] + r["t2"], question=item["question"], gold=gold, **extra))
    # pruned relays
    past, ids, offs, db_tok, prefix_tok, att_db, N, d0, d1 = agent1_cache(R, item)
    n_db = len(db_tok)
    tok_start = np.array([offs[i][0] for i in db_tok])
    lex_c = lexical_char_scores(item["database"], item["question"])
    ora_c = lexical_char_scores(item["database"], item["question"], golds=gold)
    lex_t = np.array([lex_c[min(max(offs[i][0] - d0, 0), len(lex_c) - 1)] for i in db_tok])
    ora_t = np.array([ora_c[min(max(offs[i][0] - d0, 0), len(ora_c) - 1)] for i in db_tok])
    pos = np.arange(n_db)
    scores = {"attn": att_db, "lex": lex_t + 1e-9 * (n_db - pos), "oracle": ora_t + 1e-9 * (n_db - pos)}
    conds = [("all100", None, 100), ("db100", "attn", 100)]
    for rule, ps in PS.items():
        conds += [(f"{rule}{p}", rule, p) for p in ps]
    conds.append(("oracle", "oracle", 0))
    for name, rule, p in conds:
        keep = torch.zeros(N, dtype=torch.long)
        if name == "all100":
            keep[:] = 1
            sel = list(range(n_db))
        else:
            keep[prefix_tok] = 1
            if rule == "oracle":
                good = [i for i in range(n_db) if ora_t[i] >= 1000.0]
                sel = good if good else select("lex", 25, n_db, scores["lex"], rng)
            else:
                sel = select(rule, p, n_db, scores.get(rule), rng)
            for i in sel:
                keep[db_tok[i]] = 1
        set_relay_mask(past, keep[None].to(R.device))
        t = time.time()
        text, n_in, n_out, _ = RA.answer_pos(R, RA.p_answer(item["question"]), past, N)
        R.sync()
        past.crop(N)
        row(name, text, n_in, n_out, time.time() - t, int(keep.sum()), db_tokens=n_db, kept_db=len(sel))
    del past
    torch.cuda.empty_cache()
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen3-4B")
    ap.add_argument("--quant", default="4bit")
    ap.add_argument("--datasets", default="squad_n512,hotpot_n512")
    ap.add_argument("--n", type=int, default=80)
    ap.add_argument("--max_new", type=int, default=160)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=os.path.join(HERE, "runs", "prop", "h5_asym"))
    a = ap.parse_args()
    for s_ in (sys.stdout, sys.stderr):
        s_.reconfigure(encoding="utf-8", errors="replace")
    os.makedirs(a.out, exist_ok=True)
    jp = os.path.join(a.out, "records.jsonl")
    cfg = {k: v for k, v in vars(a).items() if k not in ("out", "n")}
    cp = os.path.join(a.out, "config.json")
    if os.path.exists(cp) and json.load(open(cp, encoding="utf-8")) != cfg:
        ap.error("--out already holds a different configuration")
    json.dump(cfg, open(cp, "w", encoding="utf-8"), indent=2)
    done = {(r["dataset"], r["idx"]) for r in load_jsonl(jp)}
    RA.BOX = RA.BOX_TERSE
    torch.manual_seed(0)
    R = RA.Runner(a.model, False, 1e-3, a.max_new, "cuda", a.quant)
    print(f"[init] attn impl={R.model.config._attn_implementation} GPU={torch.cuda.memory_allocated()/2**30:.2f}GiB", flush=True)
    with open(jp, "a", encoding="utf-8") as jl:
        for ds in a.datasets.split(","):
            items = [json.loads(l) for l in open(os.path.join(HERE, "data", f"{ds}.jsonl"), encoding="utf-8")][: a.n]
            for i, it in enumerate(items):
                if (ds, i) in done:
                    continue
                other = items[(i + 1) % len(items)]
                t0 = time.time()
                rng = random.Random(30_000 * a.seed + i)
                try:
                    rows = run_item(R, it, other, ds, i, rng, None)
                except Exception:
                    import traceback
                    print(f"[{ds} {i}] ERROR\n{traceback.format_exc()[-800:]}", flush=True)
                    torch.cuda.empty_cache()
                    continue
                for r in rows:
                    jl.write(json.dumps(r, ensure_ascii=False) + "\n")
                jl.flush()
                print(f"[{ds} {i}] {time.time()-t0:.0f}s  " + " ".join(f"{r['setting']}={int(r['em'])}" for r in rows) + f"  peak={torch.cuda.max_memory_allocated()/2**30:.2f}GiB", flush=True)
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
