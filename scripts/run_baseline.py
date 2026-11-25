import json, sys, time
import numpy as np
sys.stdout.reconfigure(encoding="utf-8", errors="replace")
sys.path.insert(0, "src")
from contractlens.ingestion.chunking import chunk_text
from contractlens.retrieval.embedder import Embedder
from contractlens.evaluation.metrics import first_hit_rank, rank_metrics, bootstrap_ci

SPLIT, SIZE, OVERLAP = "dev", 800, 120

contracts = {}
for line in open(r"data\processed\contracts.jsonl", encoding="utf-8"):
    r = json.loads(line)
    if r["split"] == SPLIT:
        contracts[r["contract_id"]] = r
gold = [json.loads(l) for l in open(r"data\gold\gold_questions.jsonl", encoding="utf-8")]
gold = [g for g in gold if g["split"] == SPLIT and g["answerable"]]

chunks, offs, texts = {}, {}, []
for cid, c in contracts.items():
    ch = chunk_text(c["text"], SIZE, OVERLAP)
    chunks[cid] = ch
    offs[cid] = (len(texts), len(texts) + len(ch))
    texts += [x["text"] for x in ch]
print(f"split={SPLIT} | contracts={len(contracts)} | chunks={len(texts)} | answerable questions={len(gold)}")

emb = Embedder()
t0 = time.time()
vecs = emb.encode(texts, show_progress=True)
print(f"embedded {len(texts)} chunks in {time.time() - t0:.0f}s, vector size {vecs.shape[1]}")
qtexts = sorted({g["question"] for g in gold})
qvecs = dict(zip(qtexts, emb.encode(qtexts)))

rng = np.random.default_rng(0)
ranks = {"random": [], "dense": []}
groups, cats = [], []
for g in gold:
    cid = g["contract_id"]
    a, b = offs[cid]
    order = np.argsort(-(vecs[a:b] @ qvecs[g["question"]]))
    ranked = [chunks[cid][i] for i in order]
    ranks["dense"].append(first_hit_rank(ranked, g["answers"]))
    shuffled = [ranked[i] for i in rng.permutation(len(ranked))]
    ranks["random"].append(first_hit_rank(shuffled, g["answers"]))
    groups.append(cid)
    cats.append(g["category"])

print()
print(f"{'method':8} {'metric':10} {'mean':>7}   95% CI")
for name in ("random", "dense"):
    for metric, vals in rank_metrics(ranks[name]).items():
        m, lo, hi = bootstrap_ci(vals, groups)
        print(f"{name:8} {metric:10} {m:7.3f}   [{lo:.3f}, {hi:.3f}]")

print()
print("dense Recall@5 by category (descriptive only, small n):")
r5 = rank_metrics(ranks["dense"])["Recall@5"]
for cat in sorted(set(cats)):
    sel = [i for i, c in enumerate(cats) if c == cat]
    print(f"  {cat:30} n={len(sel):3}  Recall@5={r5[sel].mean():.2f}")