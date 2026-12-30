"""LOC -- which score finds the sentence that holds the answer?   Design and thresholds: LOC_PREREG_VI.md (frozen before any evaluation item was run).
Qwen3-4B nf4, non-thinking, greedy, m = 0, one sender, one receiver.  Same sender/receiver prompts and sentence splitting as E1 (e1_select.py).

For every item the sender's KV of the database is computed once; then
  attention   per head, from the tail tokens (question + template) to every database sentence, for 4 tails:
              neutral question | question | question + s1 | question + s1 + s2      (s1, s2 = sentences picked so far; "iterative" scorer)
  answer test the receiver prompt is run with ONE sentence visible at a time; how close is its answer distribution to the full-KV one,
              and how far does it move from the no-KV one?
No EM is measured for single sentences here (stage BUD does that for prefixes).

logs in --out:  records.jsonl (one row per item)   arr/<ds>_<idx>.npz (attention + per-token arrays)   run.log   manifest.json
usage: python loc_run.py --split dev|test [--n 125]     resumable
       python loc_run.py --split smoke --selfcheck
"""
import argparse, bisect, datetime, hashlib, platform

from prop_common import *                                    # noqa: F401,F403
import run_asym as RA                                        # noqa: E402
from models import set_relay_mask                            # noqa: E402
from prop_h5_asym import sentence_spans, lexical_char_scores  # noqa: E402
from e1_select import locate, attend, rank, NEUTRAL_Q        # noqa: E402
from trace_pilot import eos_ids                              # noqa: E402

SPLIT = {"dev": {"squad_n512": 80, "hotpot_n512": 80, "musique_n512": 50},
         "test": {"squad_n512": 330, "hotpot_n512": 381, "musique_n512": 175},
         "smoke": {"squad_n512": 0, "hotpot_n512": 0, "musique_n512": 0}}


def sha(p):
    return hashlib.sha256(open(p, "rb").read()).hexdigest()


def load_model(a, say):
    RA.BOX = RA.BOX_TERSE
    torch.manual_seed(0)
    R = RA.Runner(a.model, False, 0.0, 160, "cuda", a.quant)
    R.model.eval()
    before = torch.cuda.memory_reserved()                    # speed only: repack the same 4-bit weights contiguously (see p0_headroom.py)
    for p in R.model.parameters():
        p.data = p.data.cpu()
    torch.cuda.empty_cache()
    for p in R.model.parameters():
        p.data = p.data.to("cuda")
    say(f"model ready, reserved {before/2**30:.2f} -> {torch.cuda.memory_reserved()/2**30:.2f} GiB")
    return R


# ------------------------------------------------------------------------------------------------ attention
@torch.no_grad()
def head_attention(R, past, tail, db_tok, M, n_content):
    """prefill `tail` on `past` (cropped back afterwards).  Returns
       H   [3, layers, heads, sentences]  summed attention per sentence, averaged over query tokens: 0 all tail tokens (= E1), 1 question text only, 2 last token
       T   [tail tokens, database tokens] attention averaged over all heads and layers"""
    n0 = past.get_seq_length()
    cols = torch.as_tensor(db_tok, device=tail.device)
    H, T, hooks = [], [0.0], []

    def grab(_m, _i, out):
        w = out[1][0].index_select(-1, cols).float()         # heads, tail, db tokens
        s = w @ M                                            # heads, tail, sentences
        H.append(torch.stack([s.mean(1), s[:, :n_content].mean(1), s[:, -1]]))
        T[0] = T[0] + w.mean(0)

    cfg = R.model.config
    old = cfg._attn_implementation
    cfg._attn_implementation = "eager"
    try:
        for layer in R.model.model.layers:
            hooks.append(layer.self_attn.register_forward_hook(grab))
        R.model(input_ids=tail, past_key_values=past, use_cache=True, return_dict=True, logits_to_keep=1)
    finally:
        cfg._attn_implementation = old
        for h in hooks:
            h.remove()
    past.crop(n0)
    return torch.stack(H, 1).cpu().numpy(), (T[0] / len(H)).cpu().numpy()


# ------------------------------------------------------------------------------------------------ receiver
@torch.no_grad()
def packed(R, ids_r, past, N, keeps, eos=None, branches=(), cap=160, pos0=None):
    """Run B copies of the receiver prompt in ONE pass; copy j sees only the cache columns keeps[j] and itself (4-D mask, same position ids as a single run).
    branches: token lists that continue the prompt separately (teacher forcing, + eos); eos given: also decode greedily, all copies in lock-step.
    returns  [per copy: [log-prob matrix [len+1, V] per branch]],  [per copy: dict(ids, p)]     (cache is cropped back)
    pos0: position id of the first receiver token.  Default N, right after the passage (used for LOC dev); E1 puts it after the whole sender prompt (used by bud_run.py)"""
    pos0 = N if pos0 is None else pos0
    dev, B, P = ids_r.device, len(keeps), ids_r.shape[1]
    br = [len(b) for b in branches]
    W = P + sum(br)
    block = torch.ones(W, W, dtype=torch.bool, device=dev).tril()
    pos, st = [torch.arange(P, device=dev)], P
    for n in br:
        block[st:st + n, P:st] = False                       # a branch sees the prompt and itself, not the branches before it
        pos.append(P + torch.arange(n, device=dev)); st += n
    mask = torch.zeros(B * W, N + B * W, dtype=torch.bool, device=dev)
    for j, k in enumerate(keeps):
        mask[j * W:(j + 1) * W, :N] = k.bool()
        mask[j * W:(j + 1) * W, N + j * W:N + (j + 1) * W] = block
    one = torch.cat([ids_r[0], torch.tensor([t for b in branches for t in b], dtype=torch.long, device=dev)])
    want = torch.cat([j * W + torch.arange(P - 1, W, device=dev) for j in range(B)])
    o = R.model(input_ids=one.repeat(B)[None], attention_mask=mask[None, None], position_ids=(pos0 + torch.cat(pos)).repeat(B)[None], past_key_values=past,
                use_cache=True, return_dict=True, logits_to_keep=want)
    rows = o.logits[0].view(B, W - P + 1, -1)
    forced_out = []
    if br:
        for j in range(B):
            lp, st, res = torch.log_softmax(rows[j].float(), -1), 1, []
            for n in br:
                res.append(torch.cat([lp[:1], lp[st:st + n]])); st += n
            forced_out.append(res)
    gen = [dict(ids=[], p=[]) for _ in keeps]
    if eos is not None:
        vis = mask[torch.arange(B, device=dev) * W + P - 1]  # what the last prompt token of every copy may see
        pr = torch.softmax(rows[:, 0].float(), -1)
        act, step = list(range(B)), 0
        while act:
            top, nxt = pr.max(-1)
            go = []
            for i, j in enumerate(act):
                gen[j]["p"].append(float(top[i]))
                if int(nxt[i]) not in eos:
                    gen[j]["ids"].append(int(nxt[i]))
                    if len(gen[j]["ids"]) < cap:
                        go.append(j)
            act = go
            if not act:
                break
            new = torch.zeros(B, len(act), dtype=torch.bool, device=dev)
            new[torch.tensor(act, device=dev), torch.arange(len(act), device=dev)] = True
            vis = torch.cat([vis, new], 1)
            x = torch.tensor([[gen[j]["ids"][-1] for j in act]], device=dev)
            o = R.model(input_ids=x, attention_mask=vis[torch.tensor(act, device=dev)][None, None], position_ids=torch.full_like(x, pos0 + P + step), past_key_values=past,
                        use_cache=True, return_dict=True)
            pr = torch.softmax(o.logits[0].float(), -1)
            step += 1
    past.crop(N)
    return forced_out, gen


def kl(p, q):
    """per-token KL(p || q) for log-prob matrices"""
    return (p.exp() * (p - q)).sum(-1)


# ------------------------------------------------------------------------------------------------ one item
PACK = 4                                                     # 8 copies fill the 4 GB GPU and spill to system RAM


def base(X, ds, idx, item, n_s, L, is_ans, lex, picked):
    return dict(dataset=ds, idx=idx, id=item["id"], type=item["meta"].get("type"), db=hashlib.md5(X["db"].encode("utf-8")).hexdigest()[:10], question=X["q"], gold=item["gold"],
                n_prefix=len(X["prefix_tok"]), db_tokens=len(X["db_tok"]), n_sent=n_s, sents=X["sents"], lens=[int(v) for v in L], is_ans=is_ans, lex=lex.tolist(), picked=picked)


def prepare(R, item):
    """database KV, sentence membership, and the three label-free E1 scorers"""
    q, db = item["question"], item["database"]
    ids, offs, qs, db_tok, prefix_tok, d0, d1 = locate(R, db, q)
    past = R.model(input_ids=ids[:, :qs], use_cache=True, return_dict=True, logits_to_keep=1).past_key_values
    spans = sentence_spans(db)
    starts, owner = [a for a, _ in spans], []
    for i in db_tok:
        s, e = offs[i]
        owner.append(max(0, bisect.bisect_right(starts, (max(s, d0) + min(e, d1)) // 2 - d0) - 1))
    sents = sorted(set(owner))                               # a sentence without tokens cannot be sent
    M = torch.zeros(len(db_tok), len(sents), device=ids.device)
    for j, s in enumerate(owner):
        M[j, sents.index(s)] = 1.0
    return dict(q=q, db=db, ids=ids, qs=qs, db_tok=db_tok, prefix_tok=prefix_tok, past=past, spans=spans, sents=sents, M=M, lens=M.sum(0).cpu().numpy())


def tail_ids(R, X, question):
    """tokens of the sender prompt after the database when it asks `question`; and how many of them are the question text (without template)"""
    ids, offs, qs, *_ = locate(R, X["db"], question)
    assert qs == X["qs"] and torch.equal(ids[0, :qs], X["ids"][0, :qs]), "tail does not share the database prefix"
    n_tail = ids.shape[1] - qs
    tmpl = len(R.tok("<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n", add_special_tokens=False)["input_ids"])
    return ids[:, qs:], max(1, n_tail - tmpl)


def attention_pack(R, X, steps=2):
    """per-head attention for the neutral question, the question, and the question + sentences picked so far"""
    def go(question):
        t, nc = tail_ids(R, X, question)
        return head_attention(R, X["past"], t, X["db_tok"], X["M"], nc)
    L = X["lens"]
    Hn, Tn = go(NEUTRAL_Q)
    Hq, Tq = go(X["q"])
    score = lambda H: H[0].mean((0, 1)) / L                  # E1: mean over layers, heads, tail tokens; then per database token
    picked = [int(np.argsort(-(score(Hq) - score(Hn)), kind="stable")[0])]
    pack, query = [Hn, Hq], X["q"]
    for _ in range(steps):
        a, b = X["spans"][X["sents"][picked[-1]]]
        query = query + " " + X["db"][a:b]
        Hi, _ = go(query)
        pack.append(Hi)
        s = score(Hi) - score(Hn)
        s[picked] = -np.inf
        if np.isfinite(s).any():
            picked.append(int(np.argmax(s)))
        else:
            break
    while len(pack) < 2 + steps:
        pack.append(pack[-1])
    return np.stack(pack), Tn, Tq, picked


@torch.no_grad()
def run_item(R, item, ds, idx, eos, answers=True, selfcheck=False):
    t0 = time.time()
    X = prepare(R, item)
    past, N, dev = X["past"], X["qs"], X["ids"].device
    t1 = time.time()
    H, Tn, Tq, picked = attention_pack(R, X)
    t2 = time.time()

    n_s, L = len(X["sents"]), X["lens"]
    lex_c = lexical_char_scores(X["db"], X["q"])
    lex = np.array([float(lex_c[X["spans"][s][0]]) for s in X["sents"]])
    golds = [g for g in (RA._norm(x) for x in item["gold"]) if g not in ("", "yes", "no")]
    text = [X["db"][a:b] for a, b in (X["spans"][s] for s in X["sents"])]
    is_ans = [any(f" {g} " in f" {RA._norm(t)} " for g in golds) for t in text]

    cols = torch.as_tensor(X["db_tok"], device=dev)

    def keep_of(sent_ids):
        k = torch.zeros(N, dtype=torch.long, device=dev)
        k[X["prefix_tok"]] = 1
        if len(sent_ids):
            k[cols[X["M"][:, list(sent_ids)].sum(1) > 0]] = 1
        return k

    _, ids_r, _ = R.encode(RA.p_answer(X["q"]))
    everything, nothing = keep_of(range(n_s)), keep_of([])
    if not answers:
        row = dict(base(X, ds, idx, item, n_s, L, is_ans, lex, picked), secs=dict(prefill=round(t1 - t0, 2), attention=round(t2 - t1, 2), answers=0.0))
        return row, dict(H=H.astype(np.float32), Tn=Tn.astype(np.float16), Tq=Tq.astype(np.float16))
    _, g = packed(R, ids_r, past, N, [everything, nothing], eos)
    y_full, y_none = g[0]["ids"], g[1]["ids"]
    e0 = R.tok.eos_token_id
    tgt = [torch.tensor(y + [e0], device=dev)[:, None] for y in (y_full, y_none)]
    (F, F0), (Z, Z0) = packed(R, ids_r, past, N, [everything, nothing], None, (y_full, y_none))[0]
    cur = {k: [] for k in ("kl_full", "lp_full", "kl_prior", "lp_none", "ent_full", "ent_none", "agree")}

    def note(A, B):
        cur["kl_full"].append(kl(F, A).cpu().numpy())                          # distance to the full-KV receiver, along the full-KV answer
        cur["lp_full"].append(A.gather(1, tgt[0])[:, 0].cpu().numpy())         # log-prob of the full-KV answer
        cur["kl_prior"].append(kl(B, Z0).cpu().numpy())                        # Bayesian surprise: posterior vs no-KV prior, along the no-KV answer
        cur["lp_none"].append(B.gather(1, tgt[1])[:, 0].cpu().numpy())
        cur["ent_full"].append(-(A.exp() * A).sum(-1).cpu().numpy())
        cur["ent_none"].append(-(B.exp() * B).sum(-1).cpu().numpy())
        cur["agree"].append(bool((A.argmax(-1)[:-1] == tgt[0][:-1, 0]).all()))

    for st in range(0, n_s, PACK):
        for A, B in packed(R, ids_r, past, N, [keep_of([s]) for s in range(st, min(n_s, st + PACK))], None, (y_full, y_none))[0]:
            note(A, B)
    note(F, F0)                                                                # row n_s   = full KV
    note(Z, Z0)                                                                # row n_s+1 = no database KV
    t3 = time.time()

    def scored(y):
        t = R.tok.decode(y, skip_special_tokens=True).strip()
        pred, em, f1, _ = RA.score(t, item["gold"])
        return dict(output=t, ids=y, pred=pred, em=em, f1=f1)

    row = dict(base(X, ds, idx, item, n_s, L, is_ans, lex, picked),
               full=scored(y_full), none=scored(y_none), kl_full=[float(v.sum()) for v in cur["kl_full"]], lp_full=[float(v.sum()) for v in cur["lp_full"]],
               kl_prior=[float(v.sum()) for v in cur["kl_prior"]], lp_none=[float(v.sum()) for v in cur["lp_none"]], agree=cur["agree"],
               secs=dict(prefill=round(t1 - t0, 2), attention=round(t2 - t1, 2), answers=round(t3 - t2, 2)))
    arrays = dict(H=H.astype(np.float32), Tn=Tn.astype(np.float16), Tq=Tq.astype(np.float16), **{k: np.stack(v).astype(np.float32) for k, v in cur.items() if k != "agree"})

    if selfcheck:
        tail, _ = tail_ids(R, X, X["q"])
        a_e1 = attend(R, past, tail, X["db_tok"]); past.crop(N)                # E1's own function
        mine = Tq.mean(0)
        chk = dict(e1_attention_max_rel=float(np.abs(a_e1 - mine).max() / a_e1.max()))
        ks = [keep_of([s]) for s in range(min(n_s, PACK))]
        fp, gp = packed(R, ids_r, past, N, ks, eos, (y_full, y_none))
        j = max(range(len(ks)), key=lambda i: is_ans[i])
        for b, (name, y) in enumerate((("a", y_full), ("b", y_none))):         # the same numbers from a plain 2-D mask, one answer at a time
            seq = torch.cat([ids_r, torch.tensor([y], dtype=torch.long, device=dev)], 1)
            o = R.model(input_ids=seq, attention_mask=torch.cat([ks[j][None], torch.ones_like(seq)], -1), position_ids=N + torch.arange(seq.shape[1], device=dev)[None],
                        past_key_values=past, use_cache=True, return_dict=True, logits_to_keep=len(y) + 1)
            past.crop(N)
            ref = torch.log_softmax(o.logits[0].float(), -1)
            chk[f"forced_kl_{name}"] = round(float(kl(ref, fp[j][b]).max()), 5)
        same = []
        for kk, g1 in zip([everything, nothing] + ks, [dict(ids=y_full), dict(ids=y_none)] + gp):          # greedy text: packed vs E1's own function
            set_relay_mask(past, kk[None])
            same.append(RA.answer_pos(R, RA.p_answer(X["q"]), past, N)[0] == R.tok.decode(g1["ids"], skip_special_tokens=True).strip())
            past.crop(N)
        chk["greedy_same_as_E1_path"] = f"{sum(same)}/{len(same)}"
        chk["full_agrees_with_itself"], chk["kl_full_of_full"] = row["agree"][n_s], row["kl_full"][n_s]
        row["selfcheck"] = chk
    del past, X
    return row, arrays


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen3-4B")
    ap.add_argument("--quant", default="4bit", choices=["4bit", "none"])
    ap.add_argument("--split", required=True, choices=list(SPLIT))
    ap.add_argument("--n", type=int, default=125)
    ap.add_argument("--n_answers", type=int, default=40, help="run the one-sentence answer test on the first n items of every dataset only")
    ap.add_argument("--selfcheck", action="store_true")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    a.out = a.out or os.path.join(HERE, "runs", "loc", a.split)
    os.makedirs(os.path.join(a.out, "arr"), exist_ok=True)
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    log = open(os.path.join(a.out, "run.log"), "a", encoding="utf-8")

    def say(s):
        s = f"[{datetime.datetime.now():%Y-%m-%d %H:%M:%S}] {s}"
        print(s, flush=True); log.write(s + "\n"); log.flush()

    data = {ds: load_jsonl(os.path.join(HERE, "data", ds + ".jsonl")) for ds in SPLIT[a.split]}
    todo = [(ds, st + i) for i in range(a.n) for ds, st in SPLIT[a.split].items()]          # interleaved: a stopped run is still balanced
    rp = os.path.join(a.out, "records.jsonl")
    done = {(r["dataset"], r["idx"]) for r in load_jsonl(rp)}
    R = load_model(a, say)
    import transformers
    with open(os.path.join(a.out, "manifest.json"), "a", encoding="utf-8") as f:
        f.write(json.dumps(dict(started=datetime.datetime.now().isoformat(timespec="seconds"), args=vars(a), python=platform.python_version(), torch=torch.__version__,
                                transformers=transformers.__version__, gpu=torch.cuda.get_device_name(0), already_done=len(done),
                                sha256={p: sha(os.path.join(HERE, p)) for p in ("loc_run.py", "e1_select.py", "run_asym.py", "prop_h5_asym.py", *(f"data/{d}.jsonl" for d in data),
                                                                                *(["LOC_PREREG_VI.md"] if os.path.exists(os.path.join(HERE, "LOC_PREREG_VI.md")) else []))}), indent=1) + "\n")
    eos = eos_ids(R)
    t0, k = time.time(), 0
    with open(rp, "a", encoding="utf-8") as jl:
        for ds, idx in todo:
            if (ds, idx) in done:
                continue
            t = time.time()
            row, arrays = run_item(R, data[ds][idx], ds, idx, eos, idx - SPLIT[a.split][ds] < a.n_answers, a.selfcheck)
            np.savez_compressed(os.path.join(a.out, "arr", f"{ds}_{idx}.npz"), **arrays)
            jl.write(json.dumps(row, ensure_ascii=False) + "\n"); jl.flush()
            torch.cuda.empty_cache()
            k += 1
            left = (time.time() - t0) / k * (len(todo) - len(done) - k)
            say(f"{k + len(done)}/{len(todo)} {ds} {idx} {time.time()-t:.1f}s {row['secs']} sents={row['n_sent']} full={int(row['full']['em']) if 'full' in row else '-'} peak={torch.cuda.max_memory_allocated()/2**30:.2f}GiB "
                f"left={left/60:.0f}min" + (f" {row['selfcheck']}" if a.selfcheck else ""))
    say("DONE")


if __name__ == "__main__":
    main()
