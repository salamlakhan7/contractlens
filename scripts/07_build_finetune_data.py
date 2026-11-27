import json, os, random, sys
import numpy as np
sys.stdout.reconfigure(encoding="utf-8", errors="replace")
sys.path.insert(0, "src")
from contractlens.ingestion.loader import load_contracts, load_gold
from contractlens.ingestion.chunking import chunk_text
from contractlens.retrieval.bm25 import BM25Index
from contractlens.evaluation.metrics import is_hit
from contractlens.finetune.paraphrases import PARAPHRASES, TRAIN_IDX

SPLIT, SIZE, OVERLAP, SEED = "train", 800, 120, 42
assert all(len(v) == 8 for v in PARAPHRASES.values())

contracts = load_contracts(SPLIT)
gold = load_gold(SPLIT)  # answerable rows only
assert all(c["split"] == "train" for c in contracts.values())

chunks, offs, texts = {}, {}, []
for cid, c in contracts.items():
    ch = chunk_text(c["text"], SIZE, OVERLAP)
    chunks[cid] = ch
    offs[cid] = (len(texts), len(texts) + len(ch))
    texts += [x["text"] for x in ch]
print(f"train contracts={len(contracts)} chunks={len(texts)} answerable rows={len(gold)}")

bm = BM25Index(texts)
queries = sorted({PARAPHRASES[c][i] for c in PARAPHRASES for i in TRAIN_IDX})
bm_scores = {q: bm.scores(q) for q in queries}
print(f"BM25 scored {len(queries)} training phrasings")


def max_overlap(chunk, answers):
    return max((min(chunk["end"], a["end"]) - max(chunk["start"], a["start"]) for a in answers), default=0)


triples, skipped = [], 0
for g in gold:
    cid, cat = g["contract_id"], g["category"]
    ch = chunks[cid]
    ovs = [max_overlap(c, g["answers"]) for c in ch]
    pos_i = int(np.argmax(ovs))
    if not is_hit(ch[pos_i], g["answers"]):
        skipped += 1
        continue
    a, b = offs[cid]
    for idx in TRAIN_IDX:
        q = PARAPHRASES[cat][idx]
        order = np.argsort(-bm_scores[q][a:b], kind="stable")
        neg_i = next((int(i) for i in order if ovs[int(i)] <= 0), None)
        if neg_i is None:
            continue
        triples.append({"query": q, "positive": ch[pos_i]["text"], "negative": ch[neg_i]["text"],
                        "category": cat, "contract_id": cid})

random.Random(SEED).shuffle(triples)
os.makedirs(os.path.join("data", "finetune"), exist_ok=True)
out = os.path.join("data", "finetune", "train_triples.jsonl")
with open(out, "w", encoding="utf-8") as f:
    for t in triples:
        f.write(json.dumps(t, ensure_ascii=False) + "\n")

print(f"rows skipped (no clean positive chunk): {skipped}")
print(f"wrote {len(triples)} triples to {out} ({os.path.getsize(out) / 1e6:.1f} MB)")
print("avg chars: positive", int(np.mean([len(t['positive']) for t in triples])),
      "| negative", int(np.mean([len(t['negative']) for t in triples])))
print()
cnt = {}
for t in triples:
    cnt[t["category"]] = cnt.get(t["category"], 0) + 1
for k, v in sorted(cnt.items()):
    print(f"  {k:30} {v}")
print()
for t in triples[:2]:
    print("QUERY:   ", t["query"])
    print("POSITIVE:", t["positive"][:200].replace("\n", " "))
    print("NEGATIVE:", t["negative"][:200].replace("\n", " "))
    print("-----")