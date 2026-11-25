import csv, json, os, sys, time
import numpy as np
sys.stdout.reconfigure(encoding="utf-8", errors="replace")
sys.path.insert(0, "src")
from contractlens.ingestion.loader import load_contracts, load_gold
from contractlens.ingestion.chunking import chunk_text
from contractlens.retrieval.embedder import Embedder, DEFAULT_MODEL
from contractlens.retrieval.dense import cached_embeddings
from contractlens.retrieval.bm25 import BM25Index
from contractlens.retrieval.hybrid import rrf
from contractlens.retrieval.reranker import Reranker, DEFAULT_RERANKER
from contractlens.evaluation.metrics import first_hit_rank, rank_metrics, bootstrap_ci

SPLIT, SIZE, OVERLAP, POOL = "dev", 800, 120, 20

contracts = load_contracts(SPLIT)
gold = load_gold(SPLIT)
chunks, offs, texts = {}, {}, []
for cid, c in contracts.items():
    ch = chunk_text(c["text"], SIZE, OVERLAP)
    chunks[cid] = ch
    offs[cid] = (len(texts), len(texts) + len(ch))
    texts += [x["text"] for x in ch]
print(f"split={SPLIT} contracts={len(contracts)} chunks={len(texts)} questions={len(gold)} pool={POOL}")

slug = DEFAULT_MODEL.split("/")[-1]
emb = Embedder()
vecs = cached_embeddings(emb, texts, os.path.join("data", "indexes", f"emb_{slug}_{SPLIT}_{SIZE}_{OVERLAP}.npy"))
questions = sorted({g["question"] for g in gold})
qvecs = dict(zip(questions, emb.encode(questions)))
bm = BM25Index(texts)
bm_scores = {q: bm.scores(q) for q in questions}

# first-stage rankings (same random stream as run_ablation.py, so hybrid numbers must match it)
rng = np.random.default_rng(0)
rows = []
for g in gold:
    cid = g["contract_id"]
    a, b = offs[cid]
    s_dense = vecs[a:b] @ qvecs[g["question"]]
    s_bm = bm_scores[g["question"]][a:b] + 1e-9 * rng.random(b - a)
    rng.random(b - a)  # keeps the stream identical to run_ablation.py
    rows.append({"g": g, "cid": cid,
                 "order_dense": np.argsort(-s_dense, kind="stable"),
                 "order_hyb": np.argsort(-rrf([s_dense, s_bm]), kind="stable")})


def key(r, i):
    return f"{r['cid']}|{chunks[r['cid']][i]['start']}|{r['g']['question']}"


cache_path = os.path.join("data", "indexes", f"ce_{DEFAULT_RERANKER.split('/')[-1]}_{SPLIT}_{SIZE}_{OVERLAP}.json")
cache = json.load(open(cache_path, encoding="utf-8")) if os.path.exists(cache_path) else {}
missing, seen = [], set()
for r in rows:
    for i in r["order_hyb"][:POOL]:
        k = key(r, i)
        if k not in cache and k not in seen:
            seen.add(k)
            missing.append((k, r["g"]["question"], chunks[r["cid"]][i]["text"]))
print(f"pairs to score: {len(missing)} (already cached: {len(cache)})")

if missing:
    rr = Reranker()
    t0 = time.time()
    for s in range(0, len(missing), 400):
        block = missing[s:s + 400]
        scores = rr.score([(q, t) for _, q, t in block])
        for (k, _, _), v in zip(block, scores):
            cache[k] = float(v)
        tmp = cache_path + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(cache, f)
        os.replace(tmp, cache_path)
        done = min(s + 400, len(missing))
        el = time.time() - t0
        print(f"  scored {done}/{len(missing)} pairs | {el:.0f}s elapsed | ~{el / done * (len(missing) - done):.0f}s left", flush=True)

methods = ["dense", "hybrid_rrf", "hybrid+rerank"]
ranks = {m: [] for m in methods}
groups, cats = [], []
for r in rows:
    cid, g = r["cid"], r["g"]
    pool = r["order_hyb"][:POOL]
    ce = np.array([cache[key(r, i)] for i in pool])
    reranked = np.concatenate([pool[np.argsort(-ce, kind="stable")], r["order_hyb"][POOL:]])
    for m, order in (("dense", r["order_dense"]), ("hybrid_rrf", r["order_hyb"]), ("hybrid+rerank", reranked)):
        ranks[m].append(first_hit_rank([chunks[cid][i] for i in order], g["answers"]))
    groups.append(cid)
    cats.append(g["category"])

ceiling = (np.array(ranks["hybrid_rrf"]) <= POOL).mean()
print()
print(f"Re-ranking ceiling: hybrid finds the answer within its top {POOL} for {ceiling:.1%} of questions")

metrics = {m: rank_metrics(ranks[m]) for m in methods}
out = []
print()
print(f"{'method':14} {'metric':9} {'mean':>6}   95% CI")
for m in methods:
    for name, vals in metrics[m].items():
        mean, lo, hi = bootstrap_ci(vals, groups)
        print(f"{m:14} {name:9} {mean:6.3f}   [{lo:.3f}, {hi:.3f}]")
        out.append([m, name, round(mean, 4), round(lo, 4), round(hi, 4)])

print()
print("Paired difference (CI excluding 0 means a real difference):")
for base in ("hybrid_rrf", "dense"):
    for name in ("Recall@1", "Recall@5", "MRR@10"):
        d = metrics["hybrid+rerank"][name] - metrics[base][name]
        mean, lo, hi = bootstrap_ci(d, groups)
        print(f"rerank vs {base:11} {name:9} {mean:+.3f}   [{lo:+.3f}, {hi:+.3f}]")

print()
print(f"{'Recall@5 by category':30} {'n':>4} {'dense':>6} {'hybrid':>7} {'rerank':>7}")
for cat in sorted(set(cats)):
    sel = [i for i, c in enumerate(cats) if c == cat]
    v = {m: metrics[m]["Recall@5"][sel].mean() for m in methods}
    print(f"{cat:30} {len(sel):4} {v['dense']:6.2f} {v['hybrid_rrf']:7.2f} {v['hybrid+rerank']:7.2f}")

os.makedirs(os.path.join("experiments", "results"), exist_ok=True)
with open(os.path.join("experiments", "results", "ablation_dev_rerank.csv"), "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["method", "metric", "mean", "ci_lo", "ci_hi"])
    w.writerows(out)