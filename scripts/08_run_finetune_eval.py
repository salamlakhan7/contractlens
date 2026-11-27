import csv, os, sys, zlib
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
from contractlens.finetune.paraphrases import PARAPHRASES

SPLIT, SIZE, OVERLAP = "dev", 800, 120
FT_PATH = os.path.join("models", "minilm-contracts-ft")
SETS = {"original": 0, "heldout_A": 6, "heldout_B": 7}
assert os.path.exists(os.path.join(FT_PATH, "modules.json")), "fine-tuned model not found at " + FT_PATH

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
bm = BM25Index(texts)
bm_scores = {q: bm.scores(q) for q in uniq}

slug = DEFAULT_MODEL.split("/")[-1]
specs = {
    "base": (DEFAULT_MODEL, os.path.join("data", "indexes", f"emb_{slug}_{SPLIT}_{SIZE}_{OVERLAP}.npy")),
    "ft": (FT_PATH, os.path.join("data", "indexes", f"emb_minilm-contracts-ft_{SPLIT}_{SIZE}_{OVERLAP}.npy")),
}
models = {}
for name, (path, cache) in specs.items():
    print(f"embedding with {name} model (cached after first run) ...", flush=True)
    emb = Embedder(path)
    vecs = cached_embeddings(emb, texts, cache)
    models[name] = (vecs, dict(zip(uniq, emb.encode(uniq))))

ranks, groups = {}, []
for g in gold:
    cid = g["contract_id"]
    a, b = offs[cid]
    groups.append(cid)
    for s in SETS:
        q = qtext[(g["qid"], s)]
        jit = 1e-9 * np.random.default_rng(zlib.crc32((g["qid"] + s).encode())).random(b - a)
        s_bm = bm_scores[q][a:b] + jit
        for name, (vecs, qv) in models.items():
            s_dense = vecs[a:b] @ qv[q]
            for method, sc in (("dense", s_dense), ("hybrid", rrf([s_dense, s_bm]))):
                order = np.argsort(-sc, kind="stable")
                ranks.setdefault((name, method, s), []).append(
                    first_hit_rank([chunks[cid][i] for i in order], g["answers"]))

M = {k: rank_metrics(v) for k, v in ranks.items()}
b0 = M[("base", "dense", "original")]
print()
print("SANITY base dense on original question (earlier run: R@1 0.453, R@5 0.755, MRR 0.570):",
      f"R@1 {b0['Recall@1'].mean():.3f}, R@5 {b0['Recall@5'].mean():.3f}, MRR {b0['MRR@10'].mean():.3f}")
print()
print(f"{'question set':12} {'method':7} {'metric':9} {'base':>6} {'ft':>6}   paired diff (ft - base) 95% CI")
rows = []
for s in SETS:
    for method in ("dense", "hybrid"):
        for metric in ("Recall@1", "Recall@5", "MRR@10"):
            bv, fv = M[("base", method, s)][metric], M[("ft", method, s)][metric]
            mean, lo, hi = bootstrap_ci(fv - bv, groups)
            print(f"{s:12} {method:7} {metric:9} {bv.mean():6.3f} {fv.mean():6.3f}   {mean:+.3f} [{lo:+.3f}, {hi:+.3f}]")
            rows.append([s, method, metric, round(bv.mean(), 4), round(fv.mean(), 4), round(mean, 4), round(lo, 4), round(hi, 4)])

os.makedirs(os.path.join("experiments", "results"), exist_ok=True)
with open(os.path.join("experiments", "results", "finetune_dev.csv"), "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["question_set", "method", "metric", "base", "ft", "diff", "ci_lo", "ci_hi"])
    w.writerows(rows)