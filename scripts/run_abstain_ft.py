import json, os, sys
import numpy as np
from sklearn.metrics import roc_auc_score
sys.stdout.reconfigure(encoding="utf-8", errors="replace")
sys.path.insert(0, "src")
from contractlens.ingestion.loader import load_contracts, load_gold
from contractlens.ingestion.chunking import chunk_text
from contractlens.retrieval.embedder import Embedder
from contractlens.retrieval.dense import cached_embeddings
from contractlens.retrieval.reranker import Reranker, DEFAULT_RERANKER

SPLIT, SIZE, OVERLAP = "dev", 800, 120
FT_PATH = os.path.join("models", "minilm-contracts-ft")

contracts = load_contracts(SPLIT)
gold = load_gold(SPLIT, answerable_only=False)
chunks, offs, texts = {}, {}, []
for cid, c in contracts.items():
    ch = chunk_text(c["text"], SIZE, OVERLAP)
    chunks[cid] = ch
    offs[cid] = (len(texts), len(texts) + len(ch))
    texts += [x["text"] for x in ch]

ft_emb = Embedder(FT_PATH)
ft_vecs = cached_embeddings(ft_emb, texts, os.path.join("data", "indexes", f"emb_minilm-contracts-ft_{SPLIT}_{SIZE}_{OVERLAP}.npy"))
questions = sorted({g["question"] for g in gold})
ft_q = dict(zip(questions, ft_emb.encode(questions)))

rows = []
for g in gold:
    cid = g["contract_id"]
    a, b = offs[cid]
    s = ft_vecs[a:b] @ ft_q[g["question"]]
    i = int(np.argmax(s))
    rows.append({"g": g, "cid": cid, "cos": float(s[i]), "i": i})


def key(r):
    return f"{r['cid']}|{chunks[r['cid']][r['i']]['start']}|{r['g']['question']}"


cache_path = os.path.join("data", "indexes", f"ce_{DEFAULT_RERANKER.split('/')[-1]}_{SPLIT}_{SIZE}_{OVERLAP}.json")
cache = json.load(open(cache_path, encoding="utf-8")) if os.path.exists(cache_path) else {}
missing = [(key(r), r["g"]["question"], chunks[r["cid"]][r["i"]]["text"]) for r in rows if key(r) not in cache]
print(f"questions={len(rows)} | re-ranker pairs to score: {len(missing)} (cached: {len(rows) - len(missing)})", flush=True)
if missing:
    rr = Reranker()
    for (k, _, _), v in zip(missing, rr.score([(q, t) for _, q, t in missing], show_progress=True)):
        cache[k] = float(v)
    with open(cache_path + ".tmp", "w", encoding="utf-8") as f:
        json.dump(cache, f)
    os.replace(cache_path + ".tmp", cache_path)

y = np.array([int(r["g"]["answerable"]) for r in rows])
cats = np.array([r["g"]["category"] for r in rows])
groups = [r["cid"] for r in rows]
cos = np.array([r["cos"] for r in rows])
ce = np.array([cache[key(r)] for r in rows])


def zscore(x):
    z, stats = np.zeros(len(x)), {}
    for c in set(cats):
        m = cats == c
        mu, sd = float(x[m].mean()), float(x[m].std() + 1e-9)
        z[m] = (x[m] - mu) / sd
        stats[c] = [mu, sd]
    return z, stats


zc, st_cos = zscore(cos)
zce, st_ce = zscore(ce)
scorers = {"ft cosine": cos, "ft cosine, category z": zc, "re-ranker on top-1": ce,
           "re-ranker, category z": zce, "z cosine + z re-ranker": zc + zce}

by_c = {}
for i, c in enumerate(groups):
    by_c.setdefault(c, []).append(i)
cids = list(by_c)
rng = np.random.default_rng(0)
boots = [np.concatenate([by_c[cids[p]] for p in rng.choice(len(cids), len(cids))]) for _ in range(300)]


def auc_ci(x):
    v = [roc_auc_score(y[ix], x[ix]) for ix in boots]
    return roc_auc_score(y, x), np.percentile(v, 2.5), np.percentile(v, 97.5)


def mean_cat_auc(x):
    out = []
    for c in sorted(set(cats)):
        m = cats == c
        if ((y == 1) & m).sum() >= 5 and ((y == 0) & m).sum() >= 5:
            out.append(roc_auc_score(y[m], x[m]))
    return float(np.mean(out))


print()
print(f"{'scorer':26} {'global AUROC':>12}  95% CI           {'mean per-cat AUROC':>19}")
for name, x in scorers.items():
    a, lo, hi = auc_ci(x)
    print(f"{name:26} {a:12.3f}  [{lo:.3f}, {hi:.3f}] {mean_cat_auc(x):19.3f}")

best = max(scorers, key=lambda k: roc_auc_score(y, scorers[k]))
t = scorers[best]
print(f"\nBest scorer by global AUROC on dev: {best}")


def at(th):
    ans = t >= th
    kept, refused = ans[y == 1].mean(), (~ans[y == 0]).mean()
    return kept, refused, (kept + refused) / 2


cands = np.unique(np.round(np.quantile(t, np.linspace(0.05, 0.95, 37)), 3))
t_conf = float(max(cands, key=lambda th: at(th)[2]))
t_nf = float(np.quantile(t[y == 1], 0.10))
if t_nf >= t_conf:
    t_nf = t_conf - 1e-3
conf = t >= t_conf
nf = t < t_nf
low = ~conf & ~nf
print(f"thresholds on dev: confident >= {t_conf:.3f} | not found < {t_nf:.3f}")
print(f"{'zone':26} {'answerable':>11} {'unanswerable':>13}")
for name, m in (("confident answer", conf), ("low confidence (show+warn)", low), ("not found", nf)):
    print(f"{name:26} {(m & (y == 1)).sum() / (y == 1).sum():11.1%} {(m & (y == 0)).sum() / (y == 0).sum():13.1%}")

os.makedirs("configs", exist_ok=True)
with open(os.path.join("configs", "abstain_dev.json"), "w", encoding="utf-8") as f:
    json.dump({"scorer": best, "confident_above": t_conf, "not_found_below": t_nf,
               "stats_cos": st_cos, "stats_reranker": st_ce,
               "note": "chosen on dev only; per-category stats are unlabeled dev means/stds"}, f, indent=2)
print("saved configs\\abstain_dev.json")