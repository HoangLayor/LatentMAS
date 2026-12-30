"""MuSiQue-Ans v1.0 dev -> data/musique_n512.jsonl, same recipe as build_hotpot: ALL gold paragraphs (2-4) + 2 random distractors, shuffled.
source: huggingface.co/datasets/dgslibisey/MuSiQue @ c8f4f8c9, musique_ans_v1.0_dev.jsonl, sha256 15fa6379...
usage: python prep_musique.py <musique_ans_v1.0_dev.jsonl>"""
import collections, hashlib, json, os, random, sys

SHA = "15fa63794d18a94ce12411aca6e2327e65b6e83b0b1490efab3f1962e48abf3b"
MAX_WORDS, N, SEED, N_DIST = 800, 512, 7, 2
raw = open(sys.argv[1], "rb").read()
assert hashlib.sha256(raw).hexdigest() == SHA, "unexpected source file"
ds = [json.loads(l) for l in raw.decode("utf-8").splitlines() if l.strip()]
rng = random.Random(SEED)
rng.shuffle(ds)
items, skipped = [], 0
for r in ds:
    gold = [p for p in r["paragraphs"] if p["is_supporting"]]
    keep = gold + rng.sample([p for p in r["paragraphs"] if not p["is_supporting"]], N_DIST)
    rng.shuffle(keep)
    text = "\n\n".join(f"[{p['title']}] {p['paragraph_text'].strip()}" for p in keep)
    if len(text.split()) > MAX_WORDS:
        skipped += 1
        continue
    items.append(dict(id=f"musique-{r['id']}", dataset="musique", question=r["question"], database=text, gold=[r["answer"]] + r["answer_aliases"],
                      meta=dict(type=r["id"].split("__")[0], hops=len(gold), decomposition=r["question_decomposition"])))
    if len(items) >= N:
        break
out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "musique_n512.jsonl")
with open(out, "w", encoding="utf-8", newline="\n") as f:
    for it in items:
        f.write(json.dumps(it, ensure_ascii=False) + "\n")
for tag, x in (("all", items), ("first 50", items[:50])):
    w = [len(i["database"].split()) for i in x]
    print(tag, len(x), "words", min(w), sum(w) // len(w), max(w), dict(collections.Counter(i["meta"]["hops"] for i in x)))
print("skipped (too long):", skipped)
