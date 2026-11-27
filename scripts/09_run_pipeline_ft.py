import csv, json, os, sys, time, zlib
import numpy as np
sys.stdout.reconfigure(encoding="utf-8", errors="replace")
sys.path.insert(0, "src")
from contractlens.ingestion.loader import load_contracts, load_gold
from contractlens.ingestion.chunking import chunk_text
from contractlens.retrieval.embedder import Embedder, DEFAULT_MODEL
from contractlens.retrieval.dense import cached_embeddings
from contractlens.retrieval.bm25 import BM25Index
from contractlens.retrieval.hybrid import rank_positions
from contractlens.retrieval.reranker import Reranker, DEFAULT_RERANKER
from contractlens.evaluation.metrics import first_hit_rank, rank_metrics, bootstrap_ci
from contractlens.finetune.paraphrases import PARAPHRASES

SPLIT, SIZE, OVERLAP, POOL, K = "dev", 800, 120, 20, 60
FT_PATH = os.path.join("models", "minilm-contracts-ft")
SETS = {"original": 0, "heldout_A": 6, "heldout_B": 7}
WEIGHTS = (1, 2, 3)

contracts = load_contracts(SPLIT)
gold = load_gold(SPLIT)
chunks, offs, texts = {}, {}, []
for cid, c in contracts.items():
    ch = chunk_text(c["text"], SIZE, OVERLAP)
    chunks[cid] = ch
    offs[cid] = (len(texts), len(texts) + len(ch))
    texts += [x["text"] for x in ch]
print(f"split={SPLIT} contracts={len(contracts)} chunks={len(texts)} questions={len(gold)}")

qtext = {(g["qid"], s): PARAPHRASES[g["category"]][i] for g in gold for s, i in SETS.items()}
uniq = sorted(set(qtext.values()))

slug = DEFAULT_MODEL.split("/")[-1]
base_emb, ft_emb = Embedder(DEFAULT_MODEL), Embedder(FT_PATH)
base_vecs = cached_embeddings(base_emb, texts, os.path.join("data", "indexes", f"emb_{slug}_{SPLIT}_{SIZE}_{OVERLAP}.npy"))
ft_vecs = cached_embeddings(ft_emb, texts, os.path.join("data", "indexes", f"emb_minilm-contracts-ft_{SPLIT}_{SIZE}_{OVERLAP}.npy"))
base_q = dict(zip(uniq, base_emb.encode(uniq)))
ft_q = dict(zip(uniq, ft_emb.encode(uniq)))
bm = BM25Index(texts)
bm_scores = {q: bm.scores(q) for q in uniq}


def fuse(s_dense, s_bm, w):
    return w / (K + rank_positions(s_dense)) + 1.0 / (K + rank_positions(s_bm))


entries = []
for g in gold:
    cid = g["contract_id"]
    a, b = offs[cid]
    for s in SETS:
        q = qtext[(g["qid"], s)]
        jit = 1e-9 * np.random.default_rng(zlib.crc32((g["qid"] + s).encode())).random(b - a)
        s_bm = bm_scores[q][a:b] + jit
        s_ft = ft_vecs[a:b] @ ft_q[q]
        orders = {"ft_dense": np.argsort(-s_ft, kind="stable")}
        for w in WEIGHTS:
            orders[f"ft_hybrid_w{w}"] = np.argsort(-fuse(s_ft, s_bm, w), kind="stable")
        e = {"g": g, "s": s, "cid": cid, "q": q, "orders": orders,
             "pool": orders["ft_dense"][:POOL], "base_order": None}
        if s == "original":
            s_base = base_vecs[a:b] @ base_q[q]
            e["base_order"] = np.argsort(-fuse(s_base, s_bm, 1), kind="stable")
        entries.append(e)


def key(e, i):
    return f"{e['cid']}|{chunks[e['cid']][i]['start']}|{e['q']}"


cache_path = os.path.join("data", "indexes", f"ce_{DEFAULT_RERANKER.split('/')[-1]}_{SPLIT}_{SIZE}_{OVERLAP}.json")
cache = json.load(open(cache_path, encoding="utf-8")) if os.path.exists(cache_path) else {}
missing, seen = [], set()
for e in entries:
    idxs = list(e["pool"]) + (list(e["base_order"][:POOL]) if e["base_order"] is not None else [])
    for i in idxs:
        k = key(e, i)
        if k not in cache and k not in seen:
            seen.add(k)
            missing.append((k, e["q"], chunks[e["cid"]][i]["text"]))
print(f"pairs to score: {len(missing)} (already cached: {len(cache)})", flush=True)

if missing:
    rr = Reranker()
    t0 = time.time()
    for st in range(0, len(missing), 400):
        block = missing[st:st + 400]
        for (k, _, _), v in zip(block, rr.score([(q, t) for _, q, t in block])):
            cache[k] = float(v)
        with open(cache_path + ".tmp", "w", encoding="utf-8") as f:
            json.dump(cache, f)
        os.replace(cache_path + ".tmp", cache_path)
        done = min(st + 400, len(missing))
        el = time.time() - t0
        print(f"  scored {done}/{len(missing)} | {el:.0f}s | ~{el / done * (len(missing) - done):.0f}s left", flush=True)

ranks = {}
for e in entries:
    g, s, cid = e["g"], e["s"], e["cid"]

    def rk(order):
        return first_hit_rank([chunks[cid][i] for i in order], g["answers"])

    for m, o in e["orders"].items():
        ranks.setdefault((m, s), []).append(rk(o))
    pool = e["pool"]
    ce = np.array([cache[key(e, i)] for i in pool])
    rer = np.concatenate([pool[np.argsort(-ce, kind="stable")], e["orders"]["ft_dense"][POOL:]])
    ranks.setdefault(("ft_dense+rerank", s), []).append(rk(rer))
    if e["base_order"] is not None:
        bp = e["base_order"][:POOL]
        ceb = np.array([cache[key(e, i)] for i in bp])
        rerb = np.concatenate([bp[np.argsort(-ceb, kind="stable")], e["base_order"][POOL:]])
        ranks.setdefault(("base_hybrid+rerank", s), []).append(rk(rerb))

M = {k: rank_metrics(v) for k, v in ranks.items()}
groups = [g["contract_id"] for g in gold]
methods = ["ft_dense", "ft_hybrid_w1", "ft_hybrid_w2", "ft_hybrid_w3", "ft_dense+rerank", "base_hybrid+rerank"]

print()
print(f"{'set':10} {'method':19} {'R@1':>6} {'R@5':>6} {'MRR@10':>7}")
for s in SETS:
    for m in methods:
        if (m, s) in M:
            print(f"{s:10} {m:19} {M[(m, s)]['Recall@1'].mean():6.3f} {M[(m, s)]['Recall@5'].mean():6.3f} {M[(m, s)]['MRR@10'].mean():7.3f}")
print("(sanity: ft_hybrid_w1 on original must equal the last run: 0.657 / 0.863 / 0.749)")

out = []
print()
print("Paired differences (A - B), 95% CI; an interval excluding 0 is a real difference")
pairs = [("ft_hybrid_w1", "ft_dense"), ("ft_hybrid_w3", "ft_dense"), ("ft_dense+rerank", "ft_dense")]
for s in SETS:
    for a_, b_ in pairs:
        for metric in ("Recall@1", "Recall@5", "MRR@10"):
            mean, lo, hi = bootstrap_ci(M[(a_, s)][metric] - M[(b_, s)][metric], groups)
            print(f"{s:10} {a_ + ' - ' + b_:36} {metric:9} {mean:+.3f} [{lo:+.3f}, {hi:+.3f}]")
            out.append([s, a_, b_, metric, round(mean, 4), round(lo, 4), round(hi, 4)])
for metric in ("Recall@1", "Recall@5", "MRR@10"):
    mean, lo, hi = bootstrap_ci(M[("ft_dense+rerank", "original")][metric] - M[("base_hybrid+rerank", "original")][metric], groups)
    print(f"{'original':10} {'ft_dense+rerank - base_hybrid+rerank':36} {metric:9} {mean:+.3f} [{lo:+.3f}, {hi:+.3f}]")
    out.append(["original", "ft_dense+rerank", "base_hybrid+rerank", metric, round(mean, 4), round(lo, 4), round(hi, 4)])

os.makedirs(os.path.join("experiments", "results"), exist_ok=True)
with open(os.path.join("experiments", "results", "pipeline_ft_dev.csv"), "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["set", "A", "B", "metric", "diff", "ci_lo", "ci_hi"])
    w.writerows(out)