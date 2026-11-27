import os, sys
import numpy as np
from sklearn.metrics import roc_auc_score
sys.stdout.reconfigure(encoding="utf-8", errors="replace")
sys.path.insert(0, "src")
from contractlens.ingestion.loader import load_contracts, load_gold
from contractlens.ingestion.chunking import chunk_text
from contractlens.retrieval.embedder import Embedder, DEFAULT_MODEL
from contractlens.retrieval.dense import cached_embeddings
from contractlens.evaluation.metrics import first_hit_rank, rank_metrics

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
n_ans = sum(g["answerable"] for g in gold)
print(f"questions={len(gold)} answerable={n_ans} unanswerable={len(gold) - n_ans}")

slug = DEFAULT_MODEL.split("/")[-1]
base_emb, ft_emb = Embedder(DEFAULT_MODEL), Embedder(FT_PATH)
base_vecs = cached_embeddings(base_emb, texts, os.path.join("data", "indexes", f"emb_{slug}_{SPLIT}_{SIZE}_{OVERLAP}.npy"))
ft_vecs = cached_embeddings(ft_emb, texts, os.path.join("data", "indexes", f"emb_minilm-contracts-ft_{SPLIT}_{SIZE}_{OVERLAP}.npy"))
questions = sorted({g["question"] for g in gold})
base_q = dict(zip(questions, base_emb.encode(questions)))
ft_q = dict(zip(questions, ft_emb.encode(questions)))

rank = {"base": [], "ft": []}
ans_cats = []
top = {"base": [], "ft": []}
y, cats = [], []
for g in gold:
    cid = g["contract_id"]
    a, b = offs[cid]
    s_b = base_vecs[a:b] @ base_q[g["question"]]
    s_f = ft_vecs[a:b] @ ft_q[g["question"]]
    top["base"].append(float(s_b.max()))
    top["ft"].append(float(s_f.max()))
    y.append(int(g["answerable"]))
    cats.append(g["category"])
    if g["answerable"]:
        ans_cats.append(g["category"])
        for name, s in (("base", s_b), ("ft", s_f)):
            order = np.argsort(-s, kind="stable")
            rank[name].append(first_hit_rank([chunks[cid][i] for i in order], g["answers"]))

M = {k: rank_metrics(v) for k, v in rank.items()}
print()
print("SANITY original question, dense: base R@1 %.3f (expect 0.453) | ft R@1 %.3f (expect 0.775)"
      % (M["base"]["Recall@1"].mean(), M["ft"]["Recall@1"].mean()))
print()
print(f"{'category':30} {'n':>4} {'base R@1':>9} {'ft R@1':>7} {'base R@5':>9} {'ft R@5':>7}")
ac = np.array(ans_cats)
for cat in sorted(set(ans_cats)):
    m = ac == cat
    print(f"{cat:30} {int(m.sum()):4} {M['base']['Recall@1'][m].mean():9.2f} {M['ft']['Recall@1'][m].mean():7.2f} "
          f"{M['base']['Recall@5'][m].mean():9.2f} {M['ft']['Recall@5'][m].mean():7.2f}")

y = np.array(y)
cats = np.array(cats)
for name in ("base", "ft"):
    t = np.array(top[name])
    print(f"\n[{name}] top-1 cosine: answerable mean {t[y == 1].mean():.3f} | unanswerable mean {t[y == 0].mean():.3f}"
          f" | AUROC {roc_auc_score(y, t):.3f}")

t = np.array(top["ft"])


def at(th):
    ans = t >= th
    kept, refused = ans[y == 1].mean(), (~ans[y == 0]).mean()
    return kept, refused, (kept + refused) / 2


cands = np.unique(np.round(np.quantile(t, np.linspace(0.05, 0.95, 19)), 3))
print()
print(f"{'ft threshold':>12} {'answerable kept':>16} {'unanswerable refused':>21} {'balanced acc':>13}")
for th in cands[::2]:
    k, f, b = at(th)
    print(f"{th:12.3f} {k:16.1%} {f:21.1%} {b:13.3f}")
best = max(cands, key=lambda th: at(th)[2])
k, f, b = at(best)
print(f"\nBest ft threshold on dev (max balanced accuracy): {best:.3f} -> keeps {k:.1%}, refuses {f:.1%}")

print()
print(f"{'per-category AUROC (ft cosine)':32} {'n_ans':>6} {'n_unans':>8} {'AUROC':>6}")
aucs = []
for cat in sorted(set(cats)):
    m = cats == cat
    na, nu = int(((y == 1) & m).sum()), int(((y == 0) & m).sum())
    if na >= 5 and nu >= 5:
        v = roc_auc_score(y[m], t[m])
        aucs.append(v)
        print(f"{cat:32} {na:6} {nu:8} {v:6.3f}")
print(f"mean per-category AUROC: {np.mean(aucs):.3f}")