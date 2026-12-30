"""Three sentence labels for BENCH.  Sentences = our own splitter (the method never sees benchmark sentences or labels).
   string    sentence contains the final answer string (label used in LOC; made by us)
   evidence  sentence is evidence according to the benchmark: HotpotQA supporting_facts; MuSiQue: inside the supporting paragraph of a hop, contains the answer of that hop
   verified  string AND the benchmark confirms the place: inside a supporting fact (HotpotQA) / in the supporting paragraph of the last hop (MuSiQue)
facts: list of sentence lists; a fact counts as sent when ANY sentence of its list is sent (HotpotQA: the one sentence that covers most of the supporting fact)"""
from prop_h5_asym import sentence_spans
import run_asym as RA


def has(ans, text):
    a = RA._norm(ans)
    return bool(a) and f" {a} " in f" {RA._norm(text)} "


def labels(item, sents):
    """sents: indices into sentence_spans(database) of the sentences that own tokens (records.jsonl / prepare())"""
    db = item["database"]
    sp = [sentence_spans(db)[s] for s in sents]
    golds = [g for g in item["gold"] if RA._norm(g) not in ("", "yes", "no")]
    string = [any(has(g, db[a:b]) for g in golds) for a, b in sp]
    over = lambda s, f: max(0, min(s[1], f[1]) - max(s[0], f[0]))
    facts, inside = [], [False] * len(sp)
    for f in item["facts"]:
        o = [over(s, f["span"]) for s in sp]
        if item["dataset"] == "hotpot":
            facts.append([max(range(len(sp)), key=lambda i: o[i])] if max(o) else [])
            for i, v in enumerate(o):
                inside[i] |= v >= 0.5 * min(sp[i][1] - sp[i][0], f["span"][1] - f["span"][0]) and v > 0
        else:
            facts.append([i for i, v in enumerate(o) if v > 0 and has(f["answer"], db[sp[i][0]:sp[i][1]])])
    if item["dataset"] != "hotpot":
        inside = [over(s, item["facts"][-1]["span"]) > 0 for s in sp]
    ev = sorted({i for f in facts for i in f})
    return dict(string=string, evidence=[i in ev for i in range(len(sp))], verified=[a and b for a, b in zip(string, inside)], facts=[f for f in facts if f], n_facts=len(facts))
