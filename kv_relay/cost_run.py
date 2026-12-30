"""COST: KV of the selected sentences vs their text -- time, memory, EM.   Design and thresholds: COST_PREREG_VI.md (frozen before any run).
Selections are the frozen ones of WIDE (configuration B in runs/wide/test/records.jsonl): nothing is chosen or tuned here.
usage: python cost_run.py --part selftest | e0 | e1 | e3 [--model 06b] | e4      [--n N: try the code on N items, writes to <part>_try]      resumable
logs in runs/cost/<part>/: records.jsonl   run.log   manifest.json"""
import argparse, datetime, random, re, subprocess
from collections import defaultdict

from transformers import DynamicCache

from loc_run import *                                        # noqa: F401,F403
import run_asym as RA                                        # noqa: E402
from trace_pilot import eos_ids                              # noqa: E402

RUN = os.path.join(HERE, "runs", "cost")
SEED = 1230
CONDS = [f"{k}@{b}" for b in ("10", "25") for k in ("KV", "TXT", "TITLE")] + ["KV@full", "TXT@full"]
REPS = 5                                                     # timed repeats, after one warm-up repeat
MEM_LIMIT = 3.8 * 2 ** 30                                     # reserved GPU memory above this: the 4 GB card is spilling
NS = [32, 64, 128, 256, 512, 1024, 2048]


# ------------------------------------------------------------------------------------------------ payload and receiver
def cut(past, idx):
    """the payload: a new cache that holds ONLY the columns idx of the sender's cache (keys keep the positions they were encoded at)"""
    c = DynamicCache()
    for l, lay in enumerate(past.layers):
        c.update(lay.keys.index_select(2, idx), lay.values.index_select(2, idx), l)
    return c


def nbytes(c):
    return sum(l.keys.numel() * l.keys.element_size() + l.values.numel() * l.values.element_size() for l in c.layers)


def forward(R, ids, cache, pos0, keep=1):
    n = cache.get_seq_length()
    return R.model(input_ids=ids, attention_mask=torch.ones((1, n + ids.shape[1]), dtype=torch.long, device=ids.device),
                   position_ids=pos0 + torch.arange(ids.shape[1], device=ids.device)[None], past_key_values=cache, use_cache=True, return_dict=True, logits_to_keep=keep)


@torch.no_grad()
def greedy(R, ids, cache, pos0, eos, cap=160):
    o, out, pos = forward(R, ids, cache, pos0), [], pos0 + ids.shape[1]
    while True:
        t = int(o.logits[0, -1].argmax())
        if t in eos:
            return out
        out.append(t)
        if len(out) >= cap:
            return out
        o = forward(R, torch.tensor([[t]], device=ids.device), o.past_key_values, pos)
        pos += 1


def titled(db, span):
    """the sentence with the title of its paragraph in front"""
    a, b = span
    k = db.rfind("\n\n", 0, a)
    start = k + 2 if k >= 0 else 0
    m = re.match(r"\[.*?\] ", db[start:])
    if not m:
        return db[a:b]
    if a < start + len(m.group(0)):                           # the sentence already begins with (part of) the title
        return db[start:max(b, start + len(m.group(0)))]
    return m.group(0) + db[a:b]


def payloads(X, rec):
    """condition -> (kind, columns of the sender cache | text, number of sentences).  rec None: only the whole passage"""
    db, dev = X["db"], X["ids"].device
    span = [X["spans"][s] for s in X["sents"]]
    sets = {} if rec is None else {b: rec["cond"][f"B@{b}"]["sent"] for b in ("10", "25")}
    sets["full"] = range(len(span))
    cols = torch.as_tensor(X["db_tok"], device=dev)
    out = {}
    for b, u in sets.items():
        u = sorted(u)
        idx = torch.cat([torch.as_tensor(X["prefix_tok"], device=dev), cols[X["M"][:, u].sum(1) > 0]])
        out[f"KV@{b}"] = ("kv", idx, len(u))
        if b == "full":
            out["TXT@full"] = ("txt", db, len(u))
        else:
            out[f"TXT@{b}"] = ("txt", "\n".join(db[span[j][0]:span[j][1]] for j in u), len(u))
            out[f"TITLE@{b}"] = ("txt", "\n".join(titled(db, span[j]) for j in u), len(u))
    return out


# ------------------------------------------------------------------------------------------------ measurement
@torch.no_grad()
def measure(R, X, kind, load):
    """one receiver run up to its first token.  Memory is counted from BEFORE the payload exists (the sender cache stays allocated in both paths)"""
    out = {}
    torch.cuda.synchronize()
    base = torch.cuda.memory_allocated()
    if kind == "kv":
        t = time.perf_counter()
        cache = cut(X["past"], load)
        torch.cuda.synchronize()
        out["slice"] = time.perf_counter() - t
        out["payload"] = nbytes(cache)
    torch.cuda.reset_peak_memory_stats()
    t = time.perf_counter()
    if kind == "kv":
        ids, pos0 = R.encode(RA.p_answer(X["q"]))[1], X["ids"].shape[1]
    else:
        ids, pos0 = R.encode(RA.p_answer(X["q"], db=load))[1], 0
        cache = DynamicCache()
    o = forward(R, ids, cache, pos0)
    out["first"] = int(o.logits[0, -1].argmax())             # reading the token waits for the GPU
    out["ttft"] = time.perf_counter() - t
    out["mem_peak"] = torch.cuda.max_memory_allocated() - base
    out["mem_after"] = torch.cuda.memory_allocated() - base
    out["tokens"] = o.past_key_values.get_seq_length()
    out["prompt"] = ids.shape[1]
    if kind == "txt":
        out["payload"] = len(load.encode("utf-8"))
    return out


@torch.no_grad()
def roundtrip(cache):
    """GPU -> host RAM -> GPU: the least two processes without shared GPU memory would pay (no serialisation, no IPC)"""
    torch.cuda.synchronize()
    t = time.perf_counter()
    host = [(l.keys.cpu(), l.values.cpu()) for l in cache.layers]
    back = [(k.to("cuda"), v.to("cuda")) for k, v in host]
    torch.cuda.synchronize()
    del back
    return time.perf_counter() - t


def timed_item(R, X, loads, rng):
    res = {c: defaultdict(list) for c in loads}
    for rep in range(REPS + 1):
        order = list(loads)
        rng.shuffle(order)
        for c in order:
            kind, load, n_sent = loads[c]
            m = measure(R, X, kind, load)
            if rep == 0:
                continue
            for k, v in m.items():
                res[c][k].append(v)
            res[c]["sentences"] = n_sent
            if kind == "kv":
                res[c]["host"].append(roundtrip(cut(X["past"], load)))
    res = {c: dict(v) for c, v in res.items()}
    for c, v in res.items():
        assert len(set(v["first"])) == 1, (c, v["first"])     # greedy: the repeats must agree
    return res


def smi(query):
    return subprocess.run(["nvidia-smi", f"--query-{query}", "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=60).stdout.strip()


def others():
    """compute processes on the GPU other than this one"""
    return [int(p) for p in smi("compute-apps=pid").split() if p.isdigit() and int(p) != os.getpid()]


# ------------------------------------------------------------------------------------------------ CPU check
def selftest():
    """the cut cache must give the same outputs as the 4-D mask used in earlier experiments (tiny random Qwen3 on the CPU)"""
    from transformers import Qwen3Config, Qwen3ForCausalLM
    torch.manual_seed(0)
    cfg = Qwen3Config(vocab_size=200, hidden_size=64, intermediate_size=96, num_hidden_layers=3, num_attention_heads=4, num_key_value_heads=2, head_dim=16,
                      max_position_embeddings=512, attn_implementation="sdpa", pad_token_id=0, eos_token_id=199)
    R = argparse.Namespace(model=Qwen3ForCausalLM(cfg).eval().float())
    worst = 0.0
    for trial in range(20):
        S, pos0 = 40, 40 + trial
        with torch.no_grad():
            past = R.model(input_ids=torch.randint(1, 199, (1, S)), use_cache=True).past_key_values
        idx = torch.tensor(sorted(random.Random(trial).sample(range(S), 17)))
        keep = torch.zeros(S, dtype=torch.long)
        keep[idx] = 1
        prompt, forced = torch.randint(1, 199, (1, 9)), torch.randint(1, 199, (4,)).tolist()
        mine = cut(past, idx)
        assert nbytes(mine) == 17 * 3 * 2 * 2 * 16 * 4 and past.get_seq_length() == S
        with torch.no_grad():
            A = packed(R, prompt, past, S, [keep], None, [forced], pos0=pos0)[0][0][0]
            o = forward(R, torch.cat([prompt, torch.tensor([forced])], 1), mine, pos0, keep=0)
            B = torch.log_softmax(o.logits[0, 8:].float(), -1)
            worst = max(worst, float((A - B).abs().max()))
            other = torch.tensor(sorted(random.Random(trial + 100).sample(range(S), 17)))
            o2 = forward(R, prompt, cut(past, other), pos0)
            assert float((torch.log_softmax(o2.logits[0, -1].float(), -1) - A[0]).abs().max()) > 1e-3, "the check cannot tell payloads apart"
            eos = {199}
            a = packed(R, prompt, past, S, [keep], eos, cap=12, pos0=pos0)[1][0]["ids"]
            b = greedy(R, prompt, cut(past, idx), pos0, eos, cap=12)
            assert a == b, (a, b)
    assert worst < 1e-4, worst
    db = "[A b] One. Two.\n\n[St. Louis] Three. Four."
    from prop_h5_asym import sentence_spans
    got = [titled(db, s) for s in sentence_spans(db)]
    assert got == ["[A b] One.", "[A b] Two.", "[St. Louis] ", "[St. Louis] Three.", "[St. Louis] Four."], got
    print(f"selftest passed: cut cache = mask (largest log-prob difference {worst:.2e}, 20 trials)")


# ------------------------------------------------------------------------------------------------ E4: answers
def e4(R, items, wide, eos, out, say):
    """all eight conditions, one prompt at a time (E0 did not pass, so no WIDE answer is reused); one line per distinct payload"""
    rp = os.path.join(out, "records.jsonl")
    done = defaultdict(set)
    for r in load_jsonl(rp):
        done[r["id"]].update(r["conds"])
    t0, k = time.time(), 0
    with open(rp, "a", encoding="utf-8") as f:
        for n, it in enumerate(items):
            if done[it["id"]] == set(CONDS):
                continue
            X, rec = prepare(R, it), wide[it["id"]]
            assert X["sents"] == rec["sents"] and [int(v) for v in X["lens"]] == rec["lens"], it["id"]
            same = {}
            for c, (kind, load, n_sent) in payloads(X, rec).items():
                same.setdefault((kind, tuple(load.tolist()) if kind == "kv" else load), ([], n_sent, load))[0].append(c)
            for (kind, _), (conds, n_sent, load) in same.items():
                if set(conds) <= done[it["id"]]:
                    continue
                if kind == "kv":
                    ids = R.encode(RA.p_answer(X["q"]))[1]
                    cache, pos0 = cut(X["past"], load), X["ids"].shape[1]
                    size, tokens = nbytes(cache), len(load)
                else:
                    ids = R.encode(RA.p_answer(X["q"], db=load))[1]
                    cache, pos0 = DynamicCache(), 0
                    size, tokens = len(load.encode("utf-8")), ids.shape[1]
                got = R.tok.decode(greedy(R, ids, cache, pos0, eos), skip_special_tokens=True).strip()
                pred, em, f1, _ = RA.score(got, it["gold"])
                f.write(json.dumps(dict(key=f"{it['id']}|{conds[0]}", id=it["id"], dataset=it["dataset"], conds=conds, sentences=n_sent, payload=size, tokens=tokens,
                                        prompt=ids.shape[1], output=got, pred=pred, em=em, f1=f1), ensure_ascii=False) + "\n")
                f.flush()
            del X
            torch.cuda.empty_cache()
            k += 1
            if k <= 3 or k % 25 == 0:
                left = sum(done[i["id"]] != set(CONDS) for i in items[n + 1:])
                say(f"{n+1}/{len(items)} left={(time.time()-t0)/k*left/60:.0f}min reserved={torch.cuda.memory_reserved()/2**30:.2f}GiB")


# ------------------------------------------------------------------------------------------------ run
class Plain:
    """Qwen3-0.6B bf16 with the same encode() as the Runner (no realignment matrix)"""
    encode = RA.Runner.encode

    def __init__(self, name):
        from transformers import AutoModelForCausalLM, AutoTokenizer
        self.tok = AutoTokenizer.from_pretrained(name)
        self.model = AutoModelForCausalLM.from_pretrained(name, dtype=torch.bfloat16).to("cuda").eval()
        self.thinking, self.device = False, "cuda"


def long_docs(R, items):
    """documents of n tokens cut from concatenated test passages, 5 per length"""
    pool = [i for i in items if i["dataset"] == "hotpot"]
    for n in NS:
        for k in range(5):
            big = "\n\n".join(i["database"] for i in pool[k * 20:k * 20 + 20])
            offs = R.tok(big, add_special_tokens=False, return_offsets_mapping=True)["offset_mapping"]
            assert len(offs) >= n
            yield dict(id=f"len{n}_{k}", dataset="length", question=pool[k]["question"], database=big[:offs[n - 1][1]], gold=pool[k]["gold"], n=n)


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", required=True, choices=["selftest", "e0", "e1", "e3", "e4"])
    ap.add_argument("--model", default="4b", choices=["4b", "06b"])
    ap.add_argument("--n", type=int, default=None)
    a = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    if a.part == "selftest":
        return selftest()
    assert a.model == "4b" or a.part == "e3", "0.6B is only for the length sweep"
    name = a.part + ("_06b" if a.model == "06b" else "") + ("_try" if a.n else "")
    out = os.path.join(RUN, name)
    os.makedirs(out, exist_ok=True)
    log = open(os.path.join(out, "run.log"), "a", encoding="utf-8")

    def say(s):
        s = f"[{datetime.datetime.now():%H:%M:%S}] {s}"
        print(s, flush=True); log.write(s + "\n"); log.flush()

    timing = a.part in ("e1", "e3")
    if timing and others():
        say(f"STOP: other GPU processes {others()}; timing needs a free GPU"); sys.exit(2)
    items = load_jsonl(os.path.join(HERE, "data", "wide_test.jsonl"))
    wide = {r["id"]: r for r in load_jsonl(os.path.join(HERE, "runs", "wide", "test", "records.jsonl"))}
    by = [[i for i in items if i["dataset"] == d] for d in ("hotpot", "musique")]
    if a.part in ("e0", "e1"):                               # random subset, the same number from both datasets
        by = [random.Random(SEED).sample(v, 50 if a.part == "e0" else 100) for v in by]
    todo = [i for p in zip(*by) for i in p]
    rp = os.path.join(out, "records.jsonl")
    done = {r["id"] for r in load_jsonl(rp)}

    if a.model == "4b":
        a2 = argparse.Namespace(model="Qwen/Qwen3-4B", quant="4bit")
        R = load_model(a2, say)
    else:
        RA.BOX = RA.BOX_TERSE
        R = Plain("Qwen/Qwen3-0.6B")
    eos = eos_ids(R)
    if a.part == "e3":
        todo = list(long_docs(R, items))
    if a.n:
        todo = todo[:a.n]
    with open(os.path.join(out, "manifest.json"), "a", encoding="utf-8") as f:
        f.write(json.dumps(dict(started=datetime.datetime.now().isoformat(timespec="seconds"), args=vars(a), already_done=len(done), pid=os.getpid(), torch=torch.__version__,
                                attention=R.model.config._attn_implementation, gpu=smi("gpu=name,driver_version"),
                                sha256={p: sha(os.path.join(HERE, p)) for p in ("COST_PREREG_VI.md", "cost_run.py", "loc_run.py", "data/wide_test.jsonl", "runs/wide/test/records.jsonl")}), indent=1) + "\n")

    rng = random.Random(SEED)
    for _ in range(20):                                      # bring the GPU out of its idle clocks
        forward(R, torch.randint(0, 1000, (1, 128), device="cuda"), DynamicCache(), 0)
    t0, k = time.time(), 0
    if a.part == "e4":
        e4(R, todo, wide, eos, out, say)
        say("DONE")
        return
    with open(rp, "a", encoding="utf-8") as jl:
        for it in todo:
            if it["id"] in done:
                continue
            t1 = time.time()
            X = prepare(R, it)
            past, N, pos0 = X["past"], X["qs"], X["ids"].shape[1]
            rec = None if a.part == "e3" else wide[it["id"]]
            if rec is not None:
                assert X["sents"] == rec["sents"] and [int(v) for v in X["lens"]] == rec["lens"], it["id"]
            loads = payloads(X, rec)
            row = dict(id=it["id"], dataset=it["dataset"], n_db=len(X["db_tok"]), n_prefix=len(X["prefix_tok"]))
            if a.part == "e0":
                ids = R.encode(RA.p_answer(X["q"]))[1]
                for b in ("10", "25"):
                    idx = loads[f"KV@{b}"][1]
                    keep = torch.zeros(N, dtype=torch.long, device=ids.device)
                    keep[idx] = 1
                    m = packed(R, ids, past, N, [keep], eos, pos0=pos0)[1][0]["ids"]
                    c = greedy(R, ids, cut(past, idx), pos0, eos)
                    row[b] = dict(mask=m, cut=c, mask_text=R.tok.decode(m, skip_special_tokens=True).strip(), cut_text=R.tok.decode(c, skip_special_tokens=True).strip(),
                                  wide_text=rec["cond"][f"B@{b}"]["output"])
            else:
                before = others()
                row["cond"] = timed_item(R, X, loads, rng)
                row["gpu"] = smi("gpu=clocks.sm,temperature.gpu,memory.used")
                row["reserved"] = torch.cuda.memory_reserved()
                if a.part == "e3":
                    row["n"] = it["n"]
                if before or others():
                    say(f"STOP: another process used the GPU while {it['id']} was timed; the item is not saved"); sys.exit(2)
            row["secs"] = round(time.time() - t1, 1)
            jl.write(json.dumps(row, ensure_ascii=False) + "\n"); jl.flush()
            del X, past, loads
            torch.cuda.empty_cache()
            k += 1
            if k <= 3 or k % 10 == 0:
                left = (time.time() - t0) / k * (len(todo) - len(done) - k) / 60
                say(f"{k+len(done)}/{len(todo)} {row['secs']}s reserved={torch.cuda.memory_reserved()/2**30:.2f}GiB left={left:.0f}min")
            if a.part == "e3" and row["reserved"] > MEM_LIMIT:
                say(f"length {row['n']}: GPU memory near the limit (spill to host RAM); longer documents are not run"); break
    say("DONE")


if __name__ == "__main__":
    main()
