import csv, json, os, sys, time, zlib
import numpy as np
from sklearn.metrics import roc_auc_score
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

SPLIT, SIZE, OVERLAP, POOL, K = "test", 800, 120, 20, 60
FT_PATH = os.path.join("models", "minilm-contracts-ft")
SETS = {"original": 0, "heldout_A": 6, "heldout_B": 7}
cfg = json.load(open(os.path.join("configs", "abstain_dev.json"), encoding="utf-8"))
CONF, NF = cfg["confident_above"], cfg["not_found_below"]

contracts = load_contracts(SPLIT)
assert contracts and all(c["split"] == "test" for c in contracts.values())
gold_all = load_gold(SPLIT, answerable_only=False)
gold = [g for g in gold_all if g["answerable"]]
print(f"TEST split: contracts={len(contracts)} answerable={len(gold)} (expect 421) unanswerable={len(gold_all) - len(gold)} (expect 503)")

chunks, offs, texts = {}, {}, []
for cid, c in contracts.items():
    ch = chunk_text(c["text"], SIZE, OVERLAP)
    chunks[cid] = ch
    offs[cid] = (len(texts), len(texts) + len(ch))
    texts += [x["text"] for x in ch]
print(f"chunks={len(texts)}", flush=True)

slug = DEFAULT_MODEL.split("/")[-1]
base_emb, ft_emb = Embedder(DEFAULT_MODEL), Embedder(FT_PATH)
base_vecs = cached_embeddings(base_emb, texts, os.path.join("data", "indexes", f"emb_{slug}_{SPLIT}_{SIZE}_{OVERLAP}.npy"))
ft_vecs = cached_embeddings(ft_emb, texts, os.path.join("data", "indexes", f"emb_minilm-contracts-ft_{SPLIT}_{SIZE}_{OVERLAP}.npy"))

qtext = {(g["qid"], s): PARAPHRASES[g["category"]][i] for g in gold for s, i in SETS.items()}
uniq = sorted(set(qtext.values()) | {g["question"] for g in gold_all})
base_q = dict(zip(uniq, base_emb.encode(uniq)))
ft_q = dict(zip(uniq, ft_emb.encode(uniq)))
bm = BM25Index(texts)
bm_scores = {q: bm.scores(q) for q in uniq}


def fuse(s_dense, s_bm, w):
    return w / (K + rank_positions(s_dense)) + 1.0 / (K + rank_positions(s_bm))


def jitter(qid, s, n):
    return 1e-9 * np.random.default_rng(zlib.crc32((qid + s).encode())).random(n)


def desc(x):
    return np.argsort(-x, kind="stable")


entries = []
for g in gold:
    cid = g["contract_id"]
    a, b = offs[cid]
    for s in SETS:
        q = qtext[(g["qid"], s)]
        s_bm = bm_scores[q][a:b] + jitter(g["qid"], s, b - a)
        s_ft = ft_vecs[a:b] @ ft_q[q]
        s_base = base_vecs[a:b] @ base_q[q]
        o = {"base_dense": desc(s_base), "ft_dense": desc(s_ft), "ft_hybrid_w3": desc(fuse(s_ft, s_bm, 3))}
        if s == "original":
            o["base_hybrid"] = desc(fuse(s_base, s_bm, 1))
            o["random"] = np.random.default_rng(zlib.crc32(("r" + g["qid"]).encode())).permutation(b - a)
        entries.append({"g": g, "s": s, "cid": cid, "q": q, "o": o})


def key(cid, i, q):
    return f"{cid}|{chunks[cid][i]['start']}|{q}"


cpath = os.path.join("data", "indexes", f"ce_{DEFAULT_RERANKER.split('/')[-1]}_{SPLIT}_{SIZE}_{OVERLAP}.json")
cache = json.load(open(cpath, encoding="utf-8")) if os.path.exists(cpath) else {}
need = {}


def want(cid, i, q):
    k = key(cid, i, q)
    if k not in cache and k not in need:
        need[k] = (q, chunks[cid][i]["text"])


for e in entries:
    if e["s"] == "original":
        for i in e["o"]["ft_dense"][:POOL]:
            want(e["cid"], int(i), e["q"])
        for i in e["o"]["base_hybrid"][:POOL]:
            want(e["cid"], int(i), e["q"])
ab = []
for g in gold_all:
    cid, q = g["contract_id"], g["question"]
    a, b = offs[cid]
    i = int(np.argmax(ft_vecs[a:b] @ ft_q[q]))
    want(cid, i, q)
    ab.append((g, cid, i, q))

items = list(need.items())
print(f"re-ranker pairs to score: {len(items)} (cached: {len(cache)})", flush=True)
if items:
    rr = Reranker()
    t0 = time.time()
    for st in range(0, len(items), 400):
        blk = items[st:st + 400]
        for (k, _), v in zip(blk, rr.score([p for _, p in blk])):
            cache[k] = float(v)
        with open(cpath + ".tmp", "w", encoding="utf-8") as f:
            json.dump(cache, f)
        os.replace(cpath + ".tmp", cpath)
        done = min(st + 400, len(items))
        el = time.time() - t0
        print(f"  scored {done}/{len(items)} | {el:.0f}s | ~{el / done * (len(items) - done):.0f}s left", flush=True)

ranks = {}
for e in entries:
    g, s, cid = e["g"], e["s"], e["cid"]

    def rk(order):
        return first_hit_rank([chunks[cid][i] for i in order], g["answers"])

    for m, o in e["o"].items():
        ranks.setdefault((m, s), []).append(rk(o))
    if s == "original":
        for name, order0 in (("ft_dense+rerank", e["o"]["ft_dense"]), ("base_hybrid+rerank", e["o"]["base_hybrid"])):
            pool = order0[:POOL]
            ce = np.array([cache[key(cid, int(i), e["q"])] for i in pool])
            ranks.setdefault((name, s), []).append(rk(np.concatenate([pool[np.argsort(-ce, kind="stable")], order0[POOL:]])))

M = {k: rank_metrics(v) for k, v in ranks.items()}
groups = [g["contract_id"] for g in gold]
rows = []
print("\nTEST RETRIEVAL (answerable questions), mean [95% CI over contracts]")
for s, methods in (("original", ["random", "base_dense", "base_hybrid", "base_hybrid+rerank", "ft_dense", "ft_hybrid_w3", "ft_dense+rerank"]),
                   ("heldout_A", ["base_dense", "ft_dense", "ft_hybrid_w3"]),
                   ("heldout_B", ["base_dense", "ft_dense", "ft_hybrid_w3"])):
    print(f"\n[{s}]")
    for m in methods:
        out = []
        for metric in ("Recall@1", "Recall@5", "MRR@10"):
            mean, lo, hi = bootstrap_ci(M[(m, s)][metric], groups)
            out.append(f"{metric} {mean:.3f} [{lo:.3f},{hi:.3f}]")
            rows.append([s, m, metric, round(mean, 4), round(lo, 4), round(hi, 4)])
        print(f"  {m:20} " + " | ".join(out))

print("\nPAIRED DIFFERENCES (A - B); an interval excluding 0 is a real difference")
pairs = [("original", "ft_dense", "base_dense"), ("original", "ft_dense", "base_hybrid+rerank"),
         ("original", "ft_dense", "ft_dense+rerank"), ("original", "ft_hybrid_w3", "ft_dense"),
         ("heldout_A", "ft_dense", "base_dense"), ("heldout_B", "ft_dense", "base_dense"),
         ("heldout_A", "ft_hybrid_w3", "ft_dense"), ("heldout_B", "ft_hybrid_w3", "ft_dense")]
for s, a_, b_ in pairs:
    for metric in ("Recall@1", "Recall@5", "MRR@10"):
        mean, lo, hi = bootstrap_ci(M[(a_, s)][metric] - M[(b_, s)][metric], groups)
        print(f"  {s:10} {a_ + ' - ' + b_:34} {metric:9} {mean:+.3f} [{lo:+.3f}, {hi:+.3f}]")
        rows.append([s, f"{a_} - {b_}", metric, round(mean, 4), round(lo, 4), round(hi, 4)])

y = np.array([int(g["answerable"]) for g, *_ in ab])
sc = np.array([cache[key(cid, i, q)] for _, cid, i, q in ab])
ag = [cid for _, cid, _, _ in ab]
by_c = {}
for j, c in enumerate(ag):
    by_c.setdefault(c, []).append(j)
cids = list(by_c)
rng = np.random.default_rng(0)
vals = []
for _ in range(300):
    ix = np.concatenate([by_c[cids[p]] for p in rng.choice(len(cids), len(cids))])
    if 0 < y[ix].sum() < len(ix):
        vals.append(roc_auc_score(y[ix], sc[ix]))
print(f"\nTEST ABSTENTION (re-ranker logit on top-1 chunk of ft_dense; thresholds frozen on dev)")
print(f"AUROC {roc_auc_score(y, sc):.3f} [{np.percentile(vals, 2.5):.3f}, {np.percentile(vals, 97.5):.3f}]   (dev: 0.831 [0.799, 0.862])")
conf, nf = sc >= CONF, sc < NF
low = ~conf & ~nf
print(f"thresholds: confident >= {CONF} | not found < {NF}")
print(f"{'zone':28} {'answerable':>11} {'unanswerable':>13}   (dev: 77.7/26.7, 12.2/16.4, 10.1/57.0)")
for name, m in (("confident answer", conf), ("low confidence (show+warn)", low), ("not found", nf)):
    print(f"{name:28} {(m & (y == 1)).sum() / (y == 1).sum():11.1%} {(m & (y == 0)).sum() / (y == 0).sum():13.1%}")

os.makedirs(os.path.join("experiments", "results"), exist_ok=True)
with open(os.path.join("experiments", "results", "test_retrieval.csv"), "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["set", "method", "metric", "mean", "ci_lo", "ci_hi"])
    w.writerows(rows)
print("\nsaved experiments\\results\\test_retrieval.csv")