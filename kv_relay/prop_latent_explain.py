"""Interpreting the relayed latent (Qwen3-4B nf4, GSM8K, m = 40) -- for the report's "what is inside a latent" figures, plus ONE method derived from maths.
EXPLORATORY: not in the pre-registered confirmatory family (PROPOSAL_PREREG_VI.md); reported as such.

Per question (the same questions as G1, so the stored leave-one-out Delta_j of G1 is the ground truth):
  L  logit lens: every latent step's last hidden state h_j (after the final norm, before the repo's realignment) -> LM head -> top-5 tokens, entropy;
     and the realigned vector (the thing actually fed back) -> nearest INPUT embeddings by cosine.   All 3 x 40 steps of planner / critic / refiner.
  S  spectrum: singular values of the 40 x 1024 V (and K) matrix of Z_P at 4 layers vs. 40 consecutive prompt tokens (effective rank).
  I  influence score of every Z_P slot for the Judger, closed form.  For one attention head and one query, o = sum_k a_k v_k and removing slot j gives
         o_{-j} - o = a_j / (1 - a_j) * (o - v_j)         =>   effect_j = a_j / (1 - a_j) * || v_j - o ||
     (averaged over heads / the 40 query positions that predict the answer tokens, summed over layers).  One forward pass, no leave-one-out.
     Compared with true Delta_j (G1) by Spearman, precision@10 and by KL after keeping only the top-k slots (k = 4, 10, 20).
Writes <out>/records.jsonl (resumable) and <out>/hidden/q<i>.npy (120 x d hidden states, fp16).
"""
import argparse, itertools, os, time

from prop_common import *       # noqa: F401,F403
from models import _past_length
from data import load_task

M = 40
KS = [1, 4, 10, 20]
LAYERS_SPEC = (9, 18, 27, 35)


class Capture:
    """wraps ModelWrapper._apply_latent_realignment to record the hidden state fed in and the realigned vector fed back"""
    def __init__(self, mw):
        self.mw, self.h, self.e, self.on = mw, [], [], False
        self.orig = mw._apply_latent_realignment
        mw._apply_latent_realignment = self

    def __call__(self, hidden, model):
        out = self.orig(hidden, model)
        if self.on:
            self.h.append(hidden.detach()[0].clone())
            self.e.append(out.detach()[0].clone())
        return out


def nn_tokens(E, enorm, v, k=3):
    v = v.float()
    cos = []
    for i in range(0, E.shape[0], 16384):
        cos.append((E[i:i + 16384].float() @ v) / (enorm[i:i + 16384] * v.norm() + 1e-9))
    cos = torch.cat(cos)
    t = cos.topk(k)
    return t.indices.tolist(), [round(float(x), 3) for x in t.values]


def lens(P, hs, es, E, enorm, qtext):
    """per latent step: top-5 tokens of the LM head applied to the hidden state, entropy, nearest input embeddings"""
    tok = P.tok
    qwords = set(w.strip(".,?$%:;()'\"").lower() for w in qtext.split())
    steps = []
    for h, e in zip(hs, es):
        lg = P.model.lm_head(h[None])[0].float()
        pr = lg.softmax(-1)
        t = pr.topk(5)
        ent = float(-(pr * (pr + 1e-12).log()).sum())
        ids = t.indices.tolist()
        toks = [tok.decode([i]) for i in ids]
        nid, ncos = nn_tokens(E, enorm, e)
        steps.append(dict(top=[[tk, round(float(p), 4)] for tk, p in zip(toks, t.values)], ent=round(ent, 3),
                          nn=[[tok.decode([i]), c] for i, c in zip(nid, ncos)],
                          num=bool(any(any(ch.isdigit() for ch in tk) for tk in toks[:1])),
                          inq=bool(any(tk.strip().lower().strip(".,?$%:;()'\"") in qwords and tk.strip() for tk in toks[:5]))))
    return steps


def spectrum(past, seg, P):
    out = {}
    a, b = seg["Z_P"]
    pa, pb = seg["P_P"]
    p0 = pb - (b - a)                                    # 40 consecutive prompt tokens at the end of the planner prompt (the question part)
    for l in LAYERS_SPEC:
        for tag, key in (("V", "values"), ("K", "keys")):
            x = getattr(past.layers[l], key)[0].float()                                     # [Hkv, T, d]
            for name, (u, v) in (("latent", (a, b)), ("prompt", (p0, pb))):
                mat = x[:, u:v, :].permute(1, 0, 2).reshape(v - u, -1)                       # [40, Hkv*d]
                s = torch.linalg.svdvals(mat - mat.mean(0, keepdim=True))
                out[f"{tag}{l}_{name}"] = [round(float(z), 4) for z in s]
    return out


@torch.no_grad()
def fwd_keep(P, past, ids, vis, t_view):
    """like Probe.fwd(attn=True) but returns the attentions AND the values of the new tokens (the cache is cropped afterwards)"""
    T = _past_length(past)
    n = ids.shape[1]
    full = torch.cat([vis[None].long(), torch.ones((1, n), dtype=torch.long, device=P.device)], dim=-1)
    pos = (t_view + torch.arange(n, device=P.device))[None]
    out = P.model(input_ids=ids, attention_mask=full, position_ids=pos, past_key_values=past, use_cache=True, return_dict=True,
                  logits_to_keep=1, output_attentions=True)
    return out, T


@torch.no_grad()
def influence(P, past, ids_r, resp, base, tv, seg):
    """closed-form leave-one-out influence of every Z_P slot on the Judger's answer tokens + plain attention (same query set)"""
    ids = torch.cat([ids_r, torch.tensor([resp], device=P.device)], dim=1)
    out, T = fwd_keep(P, past, ids, base, tv)
    a, b = seg["Z_P"]
    Tq = ids.shape[1]
    nq = len(resp)
    q0 = ids_r.shape[1] - 1                              # query positions that predict resp[0..nq-1]
    inf = torch.zeros(b - a, device=P.device)
    att = torch.zeros(b - a, device=P.device)
    inf_l = []
    Hh = P.cfg.num_attention_heads
    Hkv = P.cfg.num_key_value_heads
    for l, A in enumerate(out.attentions):
        Aq = A[0, :, q0:q0 + nq, :].float()                                               # [H, nq, Tk]
        V = past.layers[l].values[0].float().repeat_interleave(Hh // Hkv, dim=0)           # [H, Tk, d]
        o = Aq @ V                                                                       # [H, nq, d]
        al = Aq[:, :, a:b]                                                               # [H, nq, 40]
        dist = torch.cdist(o, V[:, a:b, :])                                              # [H, nq, 40]
        e = (al / (1 - al).clamp_min(1e-6)) * dist
        inf += e.mean(dim=(0, 1))
        att += al.mean(dim=(0, 1))
        inf_l.append(e.mean(dim=(0, 1)).cpu())
    past.crop(T)
    del out
    return inf.cpu().numpy(), att.cpu().numpy(), torch.stack(inf_l).numpy()


def run_question(P, cap, E, enorm, q, m, resp_len, g1, rng, out_dir, i):
    t0 = time.time()
    dev = P.device
    cap.h, cap.e, cap.on = [], [], True
    past, seg, s = P.build(q, m)
    cap.on = False
    rec = {}
    hs, es = cap.h, cap.e
    assert len(hs) == 3 * m, len(hs)
    H = torch.stack(hs).float().cpu().numpy().astype(np.float16)
    np.save(os.path.join(out_dir, "hidden", f"q{i}.npy"), H)
    rec["lens"] = dict(P=lens(P, hs[:m], es[:m], E, enorm, q), C=lens(P, hs[m:2 * m], es[m:2 * m], E, enorm, q),
                       R=lens(P, hs[2 * m:], es[2 * m:], E, enorm, q))
    rec["spec"] = spectrum(past, seg, P)
    T3 = _past_length(past)
    ids_r = P.encode("judger", q)[1]
    base = vis_view(T3, T3, dev)
    resp = P.greedy(past, ids_r, base, T3, resp_len)
    rec["resp_same_as_g1"] = (P.tok.decode(resp) == g1["recv"]["judger"].get("resp_text")) if "recv" in g1 else None
    if len(resp) < 4:
        rec["skipped"] = "short"
        return rec
    lp_full, _ = P.resp_logprobs(past, ids_r, resp, base, T3)
    inf, att, inf_l = influence(P, past, ids_r, resp, base, T3, seg)
    rec["inf"] = [float(x) for x in inf]
    rec["att_resp"] = [float(x) for x in att]
    rec["inf_layers_band"] = {f"L{lo}-{hi}": [float(x) for x in inf_l[lo:hi + 1].sum(0)] for lo, hi in ((0, 11), (12, 23), (24, 35))}
    a, b = seg["Z_P"]
    delta = np.asarray(g1["recv"]["judger"]["delta"]["Z_P"])
    att_g1 = np.asarray(g1["recv"]["judger"]["att"]["Z_P"])
    rec["spearman"] = dict(inf=spearman(list(inf), list(delta)), att_resp=spearman(list(att), list(delta)), att_g1=spearman(list(att_g1), list(delta)))
    top10 = lambda v: set(np.argsort(-np.asarray(v), kind="stable")[:10].tolist())
    rec["prec10"] = dict(inf=len(top10(inf) & top10(delta)) / 10, att_resp=len(top10(att) & top10(delta)) / 10, att_g1=len(top10(att_g1) & top10(delta)) / 10)
    rec["keep"] = {}
    orders = {"inf": np.argsort(-inf, kind="stable"), "att_resp": np.argsort(-att, kind="stable")}
    for rule, od in orders.items():
        rec["keep"][rule] = {}
        for k in KS:
            keep = set(int(x) for x in od[:k])
            kl, fl = kl_of(P, past, ids_r, resp, lp_full, cut(base, [a + j for j in range(m) if j not in keep]), T3)
            rec["keep"][rule][str(k)] = dict(kl=kl, flip=fl)
    rec["total_s"] = time.time() - t0
    return rec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen3-4B")
    ap.add_argument("--quant", default="nf4", choices=["nf4", "none"])
    ap.add_argument("--n", type=int, default=48)
    ap.add_argument("--m", type=int, default=M)
    ap.add_argument("--resp_len", type=int, default=40)
    ap.add_argument("--g1", default=os.path.join(HERE, "runs", "prop", "g1_gsm_mech", "records.jsonl"))
    ap.add_argument("--out", default=os.path.join(HERE, "runs", "prop", "explain"))
    a = ap.parse_args()
    for s_ in (sys.stdout, sys.stderr):
        s_.reconfigure(encoding="utf-8", errors="replace")
    os.makedirs(os.path.join(a.out, "hidden"), exist_ok=True)
    jp = os.path.join(a.out, "records.jsonl")
    done = load_jsonl(jp)
    g1 = {r["idx"]: r for r in load_jsonl(a.g1)}
    print(f"[config] n={a.n}; {len(done)} done; g1 records={len(g1)}", flush=True)
    P = Probe(a.model, a.quant, thinking=False)
    cap = Capture(P.mw)
    E = P.model.get_input_embeddings().weight.detach()
    enorm = torch.cat([E[i:i + 16384].float().norm(dim=1) for i in range(0, E.shape[0], 16384)])
    items = list(itertools.islice(load_task("gsm8k", "test"), a.n))
    with open(jp, "a", encoding="utf-8") as jl:
        for i, it in enumerate(items):
            if i < len(done):
                continue
            rec = dict(idx=i, question=it["question"], gold=it["gold"])
            try:
                if i not in g1 or "recv" not in g1[i] or "delta" not in g1[i]["recv"].get("judger", {}):
                    rec["error"] = "no G1 record"
                else:
                    rec.update(run_question(P, cap, E, enorm, it["question"], a.m, a.resp_len, g1[i], random.Random(i), a.out, i))
            except Exception:
                import traceback
                rec["error"] = traceback.format_exc()[-800:]
                print(f"[q{i}] ERROR\n{rec['error']}", flush=True)
                torch.cuda.empty_cache()
            jl.write(json.dumps(rec, ensure_ascii=False) + "\n")
            jl.flush()
            sp = rec.get("spearman", {})
            print(f"[q{i}] {rec.get('total_s', 0):.0f}s same_resp={rec.get('resp_same_as_g1')} rho(inf,D)={sp.get('inf', float('nan')):+.2f} "
                  f"rho(att,D)={sp.get('att_resp', float('nan')):+.2f} peak={torch.cuda.max_memory_allocated()/2**30:.2f}GiB", flush=True)
            torch.cuda.empty_cache()
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
