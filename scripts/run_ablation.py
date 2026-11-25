import csv, os, sys
import numpy as np
sys.stdout.reconfigure(encoding="utf-8", errors="replace")
sys.path.insert(0, "src")
from contractlens.ingestion.loader import load_contracts, load_gold
from contractlens.ingestion.chunking import chunk_text
from contractlens.retrieval.embedder import Embedder, DEFAULT_MODEL
from contractlens.retrieval.dense import cached_embeddings
from contractlens.retrieval.bm25 import BM25Index
from contractlens.retrieval.hybrid import rrf
from contractlens.evaluation.metrics import first_hit_rank, rank_metrics, bootstrap_ci

SPLIT, SIZE, OVERLAP = "dev", 800, 120
contracts = load_contracts(SPLIT)
gold = load_gold(SPLIT)

chunks, offs, texts = {}, {}, []
for cid, c in contracts.items():
    ch = chunk_text(c["text"], SIZE, OVERLAP)
    chunks[cid] = ch
    offs[cid] = (len(texts), len(texts) + len(ch))
    texts += [x["text"] for x in ch]
print(f"split={SPLIT} contracts={len(contracts)} chunks={len(texts)} questions={len(gold)}")

slug = DEFAULT_MODEL.split("/")[-1]
cache = os.path.join("data", "indexes", f"emb_{slug}_{SPLIT}_{SIZE}_{OVERLAP}.npy")
emb = Embedder()
vecs = cached_embeddings(emb, texts, cache)

questions = sorted({g["question"] for g in gold})
qvecs = dict(zip(questions, emb.encode(questions)))
bm = BM25Index(texts)
bm_scores = {q: bm.scores(q) for q in questions}

rng = np.random.default_rng(0)
methods = ["random", "dense", "bm25", "hybrid_rrf"]
ranks = {m: [] for m in methods}
groups, cats = [], []
for g in gold:
    cid = g["contract_id"]
    a, b = offs[cid]
    s_dense = vecs[a:b] @ qvecs[g["question"]]
    # tiny jitter so chunks with equal BM25 scores (e.g. 0) are ordered randomly
    s_bm = bm_scores[g["question"]][a:b] + 1e-9 * rng.random(b - a)
    scores = {"random": rng.random(b - a), "dense": s_dense, "bm25": s_bm,
              "hybrid_rrf": rrf([s_dense, s_bm])}
    for m, s in scores.items():
        order = np.argsort(-s, kind="stable")
        ranks[m].append(first_hit_rank([chunks[cid][i] for i in order], g["answers"]))
    groups.append(cid)
    cats.append(g["category"])

metrics = {m: rank_metrics(ranks[m]) for m in methods}
rows = []
print()
print(f"{'method':11} {'metric':9} {'mean':>6}   95% CI")
for m in methods:
    for name, vals in metrics[m].items():
        mean, lo, hi = bootstrap_ci(vals, groups)
        print(f"{m:11} {name:9} {mean:6.3f}   [{lo:.3f}, {hi:.3f}]")
        rows.append([m, name, round(mean, 4), round(lo, 4), round(hi, 4)])

print()
print("Paired difference vs dense (CI excluding 0 means a real difference):")
for m in ("bm25", "hybrid_rrf"):
    for name in ("Recall@5", "MRR@10"):
        d = metrics[m][name] - metrics["dense"][name]
        mean, lo, hi = bootstrap_ci(d, groups)
        print(f"{m:11} {name:9} {mean:+.3f}   [{lo:+.3f}, {hi:+.3f}]")

print()
print(f"{'Recall@5 by category':30} {'n':>4} {'dense':>6} {'bm25':>6} {'hybrid':>7}")
for cat in sorted(set(cats)):
    sel = [i for i, c in enumerate(cats) if c == cat]
    r = {m: metrics[m]["Recall@5"][sel].mean() for m in ("dense", "bm25", "hybrid_rrf")}
    print(f"{cat:30} {len(sel):4} {r['dense']:6.2f} {r['bm25']:6.2f} {r['hybrid_rrf']:7.2f}")

os.makedirs(os.path.join("experiments", "results"), exist_ok=True)
with open(os.path.join("experiments", "results", "ablation_dev.csv"), "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["method", "metric", "mean", "ci_lo", "ci_hi"])
    w.writerows(rows)