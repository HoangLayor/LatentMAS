"""Shared helpers for the 'proposed method' study (role/question-adaptive pruning of the relayed latent KV).
Pre-registration (hypotheses, thresholds, decision rules): kv_relay/PROPOSAL_PREREG_VI.md  -- written before any result of these scripts was seen.

Only numpy is available in the study venv (no scipy / sklearn), so the small statistics toolbox lives here too.
"""
import json, math, os, random, sys, time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from kv_attn_probe import Probe, kl_and_flip, attn_profile, gini, spearman, mean      # noqa: E402  (also puts the LatentMAS repo on sys.path)

import numpy as np          # noqa: E402
import torch                # noqa: E402
from models import _past_length   # noqa: E402

SYSTEM = "You are Qwen, created by Alibaba Cloud. You are a helpful assistant."

# ----------------------------------------------------------------------------- receiver prompts used as controls for H2 (role dependence)
NEUTRAL = ("Question: {q}\n\nYou are a helpful assistant. Some earlier work on this question is available to you in latent (KV) form. "
           "Use it if it is helpful, then write the first steps of your reasoning towards the answer.\n\nNow write your reasoning below:\n")
CRITIC_PARA = ("Question: {q}\n\nAct as a reviewer. A solution plan for this question is stored in latent KV memory. "
               "Check whether the plan is right and suggest how to improve it.\n"
               "Write 'Original Plan:' followed by the plan, then 'Feedback:' followed by your suggestions.\n\nBegin your answer now:\n")


def encode_user(P, user):
    msgs = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": user}]
    text = P.tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=P.thinking)
    enc = P.tok(text, return_tensors="pt", add_special_tokens=False)
    return enc["input_ids"].to(P.device)


def receiver_ids(P, name, q):
    """token ids of the receiver prompt. critic / refiner / judger = the repo's prompts; neutral / critic_para = H2 controls."""
    if name in ("critic", "refiner", "judger"):
        return P.encode(name, q)[1]
    if name == "neutral":
        return encode_user(P, NEUTRAL.format(q=q))
    if name == "critic_para":
        return encode_user(P, CRITIC_PARA.format(q=q))
    raise ValueError(name)


def build_planner(P, q, m):
    """cache of the first sender only: [P_planner | Z_planner]"""
    text, ids, mask = P.encode("planner", q)
    prefix = len(P.tok(text[: text.index("You are a Planner Agent")], add_special_tokens=False)["input_ids"])
    past = P.mw.generate_latent_batch(ids, attention_mask=mask, latent_steps=m, past_key_values=None)
    n = ids.shape[1]
    return past, prefix, (prefix, n), (n, n + m)


# ----------------------------------------------------------------------------- visibility masks over cache slots
def vis_ones(T, dev):
    return torch.ones(T, dtype=torch.long, device=dev)


def vis_view(T, t_view, dev):
    v = torch.zeros(T, dtype=torch.long, device=dev)
    v[:t_view] = 1
    return v


def cut(vis, idx):
    v = vis.clone()
    if len(idx):
        v[torch.as_tensor(list(idx), device=vis.device, dtype=torch.long)] = 0
    return v


def kl_of(P, past, ids_r, resp, lp_full, vis, t_view):
    lp, _ = P.resp_logprobs(past, ids_r, resp, vis, t_view)
    return kl_and_flip(lp_full, lp)


def region_idx(seg, *names):
    out = []
    for n in names:
        out += list(range(seg[n][0], seg[n][1]))
    return out


def keep_rule_orders(delta, attn, m, rng):
    """orderings (best first) of the m latent positions of one region, for every selection rule"""
    od = {}
    if delta is not None:
        od["top_delta"] = list(np.argsort(-np.asarray(delta), kind="stable"))
    if attn is not None:
        od["top_attn"] = list(np.argsort(-np.asarray(attn), kind="stable"))
    od["last_k"] = list(range(m - 1, -1, -1))
    od["first_k"] = list(range(m))
    od["stride"] = None          # handled by pick()
    od["random"] = None
    return od


def pick(rule, order, k, m, rng):
    """positions (0..m-1) kept by `rule` at budget k"""
    if rule == "stride":
        return sorted(set(int(round(x)) for x in np.linspace(0, m - 1, k)))
    if rule == "random":
        return sorted(rng.sample(range(m), k))
    return sorted(int(j) for j in order[:k])


# ----------------------------------------------------------------------------- statistics (numpy only)
def boot_ci(x, stat=np.mean, B=10000, seed=0, alpha=0.05):
    x = np.asarray([v for v in x if v is not None and not (isinstance(v, float) and math.isnan(v))], dtype=np.float64)
    if len(x) == 0:
        return (float("nan"),) * 3
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(x), size=(B, len(x)))
    s = np.array([stat(x[i]) for i in idx]) if stat is not np.mean else x[idx].mean(1)
    return float(stat(x)), float(np.quantile(s, alpha / 2)), float(np.quantile(s, 1 - alpha / 2))


def boot_ratio_ci(num, den, B=10000, seed=0):
    """ratio of means, paired bootstrap over questions"""
    num, den = np.asarray(num, dtype=np.float64), np.asarray(den, dtype=np.float64)
    ok = ~(np.isnan(num) | np.isnan(den))
    num, den = num[ok], den[ok]
    if len(num) == 0:
        return (float("nan"),) * 3
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(num), size=(B, len(num)))
    r = num[idx].mean(1) / np.maximum(den[idx].mean(1), 1e-12)
    return float(num.mean() / max(den.mean(), 1e-12)), float(np.quantile(r, 0.025)), float(np.quantile(r, 0.975))


def binom_two_sided(k, n, p=0.5):
    """exact two-sided binomial p-value (sign test / McNemar exact)"""
    if n == 0:
        return 1.0
    pk = [math.comb(n, i) * p ** i * (1 - p) ** (n - i) for i in range(n + 1)]
    return float(min(1.0, sum(v for v in pk if v <= pk[k] * (1 + 1e-9))))


def mcnemar(a, b):
    """a, b: 0/1 sequences (paired). returns (a_only, b_only, p_exact)"""
    a, b = np.asarray(a), np.asarray(b)
    x, y = int(((a == 1) & (b == 0)).sum()), int(((a == 0) & (b == 1)).sum())
    return x, y, binom_two_sided(min(x, y), x + y)


def wilcoxon_p(d, B=20000, seed=0):
    """paired sign-flip permutation test on the mean of differences d (two-sided); exact enough for n>=8"""
    d = np.asarray([v for v in d if v is not None and not math.isnan(v)], dtype=np.float64)
    d = d[d != 0]
    if len(d) == 0:
        return 1.0
    rng = np.random.default_rng(seed)
    obs = abs(d.mean())
    sg = rng.choice([-1.0, 1.0], size=(B, len(d)))
    return float(((np.abs((sg * d).mean(1)) >= obs - 1e-15).sum() + 1) / (B + 1))


def holm(pvals):
    """Holm-Bonferroni adjusted p-values (same order as input)"""
    idx = sorted(range(len(pvals)), key=lambda i: pvals[i])
    adj, run = [0.0] * len(pvals), 0.0
    for r, i in enumerate(idx):
        run = max(run, min(1.0, (len(pvals) - r) * pvals[i]))
        adj[i] = run
    return adj


def ridge_cv(X, y, lams=(1e-1, 1e0, 1e1, 1e2, 1e3), folds=5, seed=0, classify=True):
    """closed-form ridge (dual form: n << d). classify: y = int labels -> one-hot targets, returns (accuracy, majority rate, per-item 0/1 correct); else (R^2, 0, per-item [res^2, tot^2]).
    lambda is chosen by an inner split on the training part of every fold (no leakage)."""
    X = np.asarray(X, dtype=np.float64)
    n = len(X)
    rng = np.random.default_rng(seed)
    perm = rng.permutation(n)
    parts = np.array_split(perm, folds)
    if classify:
        classes = sorted(set(int(v) for v in y))
        Y = np.zeros((n, len(classes)))
        for i, v in enumerate(y):
            Y[i, classes.index(int(v))] = 1.0
    else:
        Y = np.asarray(y, dtype=np.float64)[:, None]
    pred = np.zeros_like(Y)

    def fit_pred(tr, te, lam):
        mu, sd = X[tr].mean(0), X[tr].std(0) + 1e-6
        A, B_ = (X[tr] - mu) / sd, (X[te] - mu) / sd
        ym = Y[tr].mean(0)
        K = A @ A.T
        alpha = np.linalg.solve(K + lam * A.shape[1] / 100.0 * np.eye(len(tr)), Y[tr] - ym)
        return B_ @ (A.T @ alpha) + ym

    for f in range(folds):
        te = parts[f]
        tr = np.concatenate([parts[g] for g in range(folds) if g != f])
        # inner selection of lambda
        h = len(tr) // 4
        va, tr2 = tr[:h], tr[h:]
        best, best_lam = -1e18, lams[0]
        for lam in lams:
            p = fit_pred(tr2, va, lam)
            sc = (p.argmax(1) == Y[va].argmax(1)).mean() if classify else -((p - Y[va]) ** 2).mean()
            if sc > best:
                best, best_lam = sc, lam
        pred[te] = fit_pred(tr, te, best_lam)
    if classify:
        correct = (pred.argmax(1) == Y.argmax(1)).astype(np.float64)
        return float(correct.mean()), float(Y.mean(0).max()), correct
    res2 = ((pred - Y) ** 2).sum(1)
    tot2 = ((Y - Y.mean(0)) ** 2).sum(1)
    return 1.0 - float(res2.sum()) / max(float(tot2.sum()), 1e-12), 0.0, np.stack([res2, tot2], 1)


def load_jsonl(path):
    if not os.path.exists(path):
        return []
    out = []
    for line in open(path, encoding="utf-8"):
        line = line.strip()
        if line:
            try:
                out.append(json.loads(line))
            except json.JSONDecodeError:
                pass
    return out


def fmt_ci(t, nd=3, pct=False):
    v, lo, hi = t
    if pct:
        return f"{v*100:.1f}% [{lo*100:.1f}, {hi*100:.1f}]"
    return f"{v:.{nd}f} [{lo:.{nd}f}, {hi:.{nd}f}]"
