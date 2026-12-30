"""BENCH data: head-finding set and test set for HotpotQA and MuSiQue, with the evidence annotated by the benchmark.   Rules: BENCH_PREREG_VI.md
Passage recipe = prep_asym_data.build_hotpot / prep_musique.py: all gold paragraphs + 2 distractors, shuffled.
Leakage rule: a test question shares no question id, paragraph title, paragraph text or (MuSiQue) single-hop sub-question with the finding set or with any question that an
earlier experiment ran.  Test questions may share a gold paragraph or sub-question with each other only where the 3-4 hop quota cannot be filled otherwise.
item["facts"]:  HotpotQA  {"span": [a, b]}                      characters of one supporting-fact sentence in the passage
                MuSiQue   {"span": [a, b], "answer": str}       characters of the supporting paragraph of one hop, and the answer of that hop
usage: python prep_bench.py       -> data/bench_find.jsonl  data/bench_test.jsonl
"""
import collections, hashlib, json, os, random, re

HERE = os.path.dirname(os.path.abspath(__file__))
D = lambda p: os.path.join(HERE, "data", p)
N_TEST, N_FIND, SEED = 100, 150, 20261230
MUSIQUE = "D:/Projects/a2i2/.latentmas_test/musique_raw/musique_ans_v1.0_dev.jsonl"
SHA = "15fa63794d18a94ce12411aca6e2327e65b6e83b0b1490efab3f1962e48abf3b"
load = lambda p: [json.loads(l) for l in open(p, encoding="utf-8")]
norm = lambda s: " ".join(s.lower().split())


def pars_of(db):
    """paragraph titles and texts of a stored passage"""
    out = set()
    for p in db.split("\n\n"):
        m = re.match(r"\[(.*?)\] (.*)", p, re.S)
        if m:
            out |= {("t", norm(m[1])), ("p", norm(m[2]))}
    return out


def hotpot_rows():
    from datasets import load_dataset
    for r in load_dataset("hotpotqa/hotpot_qa", "distractor", split="validation"):
        T, S = r["context"]["title"], r["context"]["sentences"]
        sf = list(zip(r["supporting_facts"]["title"], r["supporting_facts"]["sent_id"]))
        gold = [k for k, t in enumerate(T) if t in {t for t, _ in sf}]
        if len(gold) != 2 or any(t not in T or s >= len(S[T.index(t)]) for t, s in sf):
            continue
        yield dict(id="hotpot-" + r["id"], dataset="hotpot", question=r["question"], answers=[r["answer"]], P=[(T[k], "".join(S[k]).strip()) for k in range(len(T))], gold=gold,
                   hops=set(), sf=[(T.index(t), S[T.index(t)], s) for t, s in sf], stratum="all", meta=dict(type=r["type"], level=r["level"]))


def musique_rows():
    raw = open(MUSIQUE, "rb").read()
    assert hashlib.sha256(raw).hexdigest() == SHA
    for l in raw.decode("utf-8").splitlines():
        if not l.strip():
            continue
        r = json.loads(l)
        assert [p["idx"] for p in r["paragraphs"]] == list(range(len(r["paragraphs"])))
        yield dict(id="musique-" + r["id"], dataset="musique", question=r["question"], answers=[r["answer"]] + r["answer_aliases"],
                   P=[(p["title"], p["paragraph_text"].strip()) for p in r["paragraphs"]], gold=[k for k, p in enumerate(r["paragraphs"]) if p["is_supporting"]],
                   hops={("h", h) for h in re.findall(r"\d+", r["id"].split("__")[1])}, dec=[(h["paragraph_support_idx"], h["answer"]) for h in r["question_decomposition"]],
                   stratum=r["id"][0], meta=dict(type=r["id"].split("__")[0], decomposition=r["question_decomposition"]))


key = lambda p: {("t", norm(p[0])), ("p", norm(p[1]))}


def build(r, rng, blocked, max_words):
    """passage with distractors that are not blocked, or None"""
    free = [k for k in range(len(r["P"])) if k not in r["gold"] and not key(r["P"][k]) & blocked]
    if len(free) < 2:
        return None
    keep = r["gold"] + rng.sample(free, 2)
    rng.shuffle(keep)
    text, at = "", {}
    for k in keep:
        text += ("\n\n" if text else "") + f"[{r['P'][k][0]}] "
        at[k] = len(text)
        text += r["P"][k][1]
    if len(text.split()) > max_words:
        return None
    facts = []
    if r["dataset"] == "hotpot":
        for k, S, s in r["sf"]:
            lead = len("".join(S)) - len("".join(S).lstrip())
            a = at[k] + max(0, len("".join(S[:s])) - lead)
            b = min(at[k] + len(r["P"][k][1]), at[k] + len("".join(S[:s + 1])) - lead)
            while a < b and text[a].isspace():
                a += 1
            assert text[a:b].strip() == S[s].strip(), (text[a:b], S[s])
            facts.append(dict(span=[a, b]))
    else:
        facts = [dict(span=[at[k], at[k] + len(r["P"][k][1])], answer=ans) for k, ans in r["dec"]]
    return dict(id=r["id"], dataset=r["dataset"], question=r["question"], database=text, gold=r["answers"], facts=facts, meta=dict(r["meta"], n_words=len(text.split())))


def main():
    find, test = [], []
    for name, rows, max_words, old_idx in (("hotpot", hotpot_rows, 450, range(512)), ("musique", musique_rows, 800, [*range(130), *range(175, 300)])):
        old_all = load(D(f"{name}_n512.jsonl"))
        old = [old_all[i] for i in old_idx]                  # MuSiQue: only the 255 questions that were really run, otherwise few 3-4 hop questions remain
        old_id = {o["id"] for o in old}
        R = list(rows())
        used = set().union(*[pars_of(o["database"]) for o in old], *[r["hops"] for r in R if r["id"] in old_id])
        R = [r for r in R if r["id"] not in old_id]
        rng = random.Random(SEED)
        rng.shuffle(R)
        tot = collections.Counter(r["stratum"] for r in R)
        own = lambda r: r["hops"].union(*[key(r["P"][k]) for k in r["gold"]])

        def draw(n, blocked, exclusive):
            """same mix of 2/3/4-hop questions as the benchmark; rarest first"""
            left = {s: round(n * c / sum(tot.values())) for s, c in tot.items()}
            left[max(left, key=left.get)] += n - sum(left.values())
            print(name, "quota", left)
            got, seen = [], set()
            def fill(s, excl):
                nonlocal seen
                for r in R:
                    if left[s] and r["stratum"] == s and r["id"] not in taken and not own(r) & blocked and not (excl and own(r) & seen):
                        it = build(r, rng, blocked, max_words)
                        if it:
                            got.append(it); taken.add(r["id"]); seen |= own(r); left[s] -= 1
            for excl in ((True, False) if exclusive else (False,)):
                for s in sorted(left, key=lambda s: tot[s]):
                    fill(s, excl)
                print(name, "exclusive" if excl else "shared", "missing", left)
            big, rest = max(tot, key=tot.get), sum(left.values())   # what the leakage rule makes impossible is replaced by the most common question type
            if rest:
                left = dict.fromkeys(left, 0); left[big] = rest
                fill(big, exclusive)
                print(name, "replaced by", big, "-> still missing", left[big])
            rng.shuffle(got)
            return got
        taken = set()
        te = draw(N_TEST, used, True)
        by_id = {r["id"]: r for r in R}
        block = set().union(*[pars_of(i["database"]) | by_id[i["id"]]["hops"] for i in te])
        fi = draw(N_FIND, block, False)
        # ---- audit, from the finished passages
        keys = lambda X: set().union(*[pars_of(i["database"]) | by_id[i["id"]]["hops"] | {("q", norm(i["question"]))} for i in X])
        assert not keys(te) & keys(fi), "test and finding set overlap"
        assert not keys(te) & (used | {("q", norm(o["question"])) for o in old}), "test and earlier experiments overlap"
        assert len({i["id"] for i in te + fi}) == len(te) + len(fi)
        print(f"{name}: test {len(te)}, find {len(fi)}; leakage audit passed; types test {dict(collections.Counter(i['meta']['type'] for i in te))} find {dict(collections.Counter(i['meta']['type'] for i in fi))}; "
              f"mean words {sum(i['meta']['n_words'] for i in te)/len(te):.0f} / {sum(i['meta']['n_words'] for i in fi)/len(fi):.0f}")
        test += te; find += fi
    for p, X in (("bench_find.jsonl", find), ("bench_test.jsonl", test)):
        with open(D(p), "w", encoding="utf-8", newline="\n") as f:
            f.writelines(json.dumps(i, ensure_ascii=False) + "\n" for i in X)
        print(p, len(X), hashlib.sha256(open(D(p), "rb").read()).hexdigest()[:16])


if __name__ == "__main__":
    main()
