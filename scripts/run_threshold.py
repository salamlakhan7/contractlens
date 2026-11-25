import json, os, sys, time
import numpy as np
from sklearn.metrics import roc_auc_score
sys.stdout.reconfigure(encoding="utf-8", errors="replace")
sys.path.insert(0, "src")
from contractlens.ingestion.loader import load_contracts, load_gold
from contractlens.ingestion.chunking import chunk_text
from contractlens.retrieval.embedder import Embedder, DEFAULT_MODEL
from contractlens.retrieval.dense import cached_embeddings
from contractlens.retrieval.bm25 import BM25Index
from contractlens.retrieval.hybrid import rrf
from contractlens.retrieval.reranker import Reranker, DEFAULT_RERANKER

SPLIT, SIZE, OVERLAP, POOL = "dev", 800, 120, 20

contracts = load_contracts(SPLIT)
# answerable first, in the same order as run_rerank.py, so cached scores are reused
gold = load_gold(SPLIT, answerable_only=True) + [
    g for g in load_gold(SPLIT, answerable_only=False) if not g["answerable"]
]
chunks, offs, texts = {}, {}, []
for cid, c in contracts.items():
    ch = chunk_text(c["text"], SIZE, OVERLAP)
    chunks[cid] = ch
    offs[cid] = (len(texts), len(texts) + len(ch))
    texts += [x["text"] for x in ch]
n_ans = sum(g["answerable"] for g in gold)
print(f"questions={len(gold)} answerable={n_ans} unanswerable={len(gold) - n_ans} pool={POOL}")

slug = DEFAULT_MODEL.split("/")[-1]
emb = Embedder()
vecs = cached_embeddings(emb, texts, os.path.join("data", "indexes", f"emb_{slug}_{SPLIT}_{SIZE}_{OVERLAP}.npy"))
questions = sorted({g["question"] for g in gold})
qvecs = dict(zip(questions, emb.encode(questions)))
bm = BM25Index(texts)
bm_scores = {q: bm.scores(q) for q in questions}

rng = np.random.default_rng(0)
rows = []
for g in gold:
    cid = g["contract_id"]
    a, b = offs[cid]
    s_dense = vecs[a:b] @ qvecs[g["question"]]
    s_bm = bm_scores[g["question"]][a:b] + 1e-9 * rng.random(b - a)
    rng.random(b - a)
    rows.append({"g": g, "cid": cid, "pool": np.argsort(-rrf([s_dense, s_bm]), kind="stable")[:POOL]})


def key(r, i):
    return f"{r['cid']}|{chunks[r['cid']][i]['start']}|{r['g']['question']}"


cache_path = os.path.join("data", "indexes", f"ce_{DEFAULT_RERANKER.split('/')[-1]}_{SPLIT}_{SIZE}_{OVERLAP}.json")
cache = json.load(open(cache_path, encoding="utf-8")) if os.path.exists(cache_path) else {}
missing, seen = [], set()
for r in rows:
    for i in r["pool"]:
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
        print(f"  scored {done}/{len(missing)} | {el:.0f}s elapsed | ~{el / done * (len(missing) - done):.0f}s left", flush=True)

y = np.array([int(r["g"]["answerable"]) for r in rows])
top = np.array([max(cache[key(r, i)] for i in r["pool"]) for r in rows])
cats = np.array([r["g"]["category"] for r in rows])

print()
print(f"Top re-ranker score: answerable mean {top[y == 1].mean():.2f} | unanswerable mean {top[y == 0].mean():.2f}")
print(f"Global AUROC (answerable vs unanswerable): {roc_auc_score(y, top):.3f}  (0.5 = no signal)")


def at(t):
    ans = top >= t
    kept = ans[y == 1].mean()
    refused = (~ans[y == 0]).mean()
    return kept, refused, (kept + refused) / 2


cands = np.unique(np.round(np.quantile(top, np.linspace(0.05, 0.95, 19)), 2))
best = max(cands, key=lambda t: at(t)[2])
print()
print(f"{'threshold':>10} {'answerable kept':>16} {'unanswerable refused':>21} {'balanced acc':>13}")
for t in cands[::2]:
    k, f, b = at(t)
    print(f"{t:10.2f} {k:16.1%} {f:21.1%} {b:13.3f}")
k, f, b = at(best)
print(f"\nBest threshold on dev (max balanced accuracy): {best:.2f} -> keeps {k:.1%} of answerable, refuses {f:.1%} of unanswerable")

print()
print(f"{'per-category AUROC':30} {'n_ans':>6} {'n_unans':>8} {'AUROC':>6}")
aucs = []
for cat in sorted(set(cats)):
    m = cats == cat
    na, nu = int(((y == 1) & m).sum()), int(((y == 0) & m).sum())
    if na >= 5 and nu >= 5:
        a_ = roc_auc_score(y[m], top[m])
        aucs.append(a_)
        print(f"{cat:30} {na:6} {nu:8} {a_:6.3f}")
if aucs:
    print(f"mean per-category AUROC: {np.mean(aucs):.3f}")
print("\nThreshold is chosen on dev only. Freeze it before touching the test split.")