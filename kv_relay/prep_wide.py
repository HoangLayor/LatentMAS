"""WIDE data (rules: WIDE_PREREG_VI.md).   -> data/wide_find.jsonl (NEW finding questions only; the wide set = these + bench_find)   data/wide_test.jsonl"""
import collections, json, random
import prep_bench as P

SEED, N_TEST, N_NEW = 20261231, 500, 350


def main():
    find, test = [], []
    for name, rows, words, dev_idx, used_idx in (("hotpot", P.hotpot_rows, 450, range(512), range(512)), ("musique", P.musique_rows, 800, range(130), [*range(130), *range(175, 300)])):
        old = P.load(P.D(f"{name}_n512.jsonl"))
        bench = {s: [b for b in P.load(P.D(f"bench_{s}.jsonl")) if b["dataset"] == name] for s in ("find", "test")}
        R = list(P.musique_rows() if name == "musique" else rows()); by = {r["id"]: r for r in R}
        keys = lambda X: set().union(*[P.pars_of(i["database"]) | (by[i["id"]]["hops"] if i["id"] in by else set()) | {("q", P.norm(i["question"]))} for i in X])
        own = lambda r: r["hops"].union({("q", P.norm(r["question"]))}, *[P.key(r["P"][k]) for k in r["gold"]])
        fitted = bench["find"] + [old[i] for i in dev_idx]     # everything that was used to choose heads or settings
        gone = {i["id"] for i in fitted + bench["test"] + [old[i] for i in used_idx]}
        rng = random.Random(SEED); free = [r for r in R if r["id"] not in gone]; rng.shuffle(free)
        total = collections.Counter(r["stratum"] for r in R)

        def draw(n, blocked):
            pool = collections.defaultdict(list)
            for r in free:
                if r["id"] not in taken and not own(r) & blocked:
                    pool[r["stratum"]].append(r)
            left, got = {s: round(n * c / len(R)) for s, c in total.items()}, []
            big = max(total, key=total.get)
            for s in sorted(total, key=lambda s: s == big):    # the 2-hop questions fill what the rarer ones cannot
                want = n - len(got) if s == big else left[s]
                for r in pool[s]:
                    if want == 0:
                        break
                    it = P.build(r, rng, blocked, words)
                    if it:
                        got.append(it); taken.add(r["id"]); want -= 1
            assert len(got) == n, (name, len(got), n)
            rng.shuffle(got)
            return got
        taken = set()
        te = draw(N_TEST, keys(fitted))
        fi = draw(N_NEW, keys(te))
        assert not keys(te) & keys(fi + fitted), "leak"
        assert not {i["id"] for i in te} & (gone | {i["id"] for i in fi}) and len({i["id"] for i in te + fi}) == N_TEST + N_NEW
        print(name, "leakage audit passed; test", dict(collections.Counter(i["meta"]["type"] for i in te)), "| new finding", dict(collections.Counter(i["meta"]["type"] for i in fi)))
        find += fi; test += te
    for p, X in (("wide_find.jsonl", find), ("wide_test.jsonl", test)):
        open(P.D(p), "w", encoding="utf-8").write("".join(json.dumps(i, ensure_ascii=False) + "\n" for i in X))


if __name__ == "__main__":
    main()
