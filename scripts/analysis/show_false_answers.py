import json, os, re, sys
import numpy as np
sys.stdout.reconfigure(encoding="utf-8", errors="replace")
sys.path.insert(0, "src")
from contractlens.ingestion.loader import load_contracts, load_gold
from contractlens.ingestion.chunking import chunk_text
from contractlens.retrieval.embedder import Embedder
from contractlens.retrieval.dense import cached_embeddings
from contractlens.evaluation.metrics import is_hit

SPLIT, SIZE, OVERLAP, TOP_K = "dev", 800, 120, 5
FT_PATH = os.path.join("models", "minilm-contracts-ft")

recs = [json.loads(l) for l in open(os.path.join("data", "indexes", "gen_dev.jsonl"), encoding="utf-8")]
contracts = load_contracts(SPLIT)
gold = {g["qid"]: g for g in load_gold(SPLIT, answerable_only=False)}
chunks, offs, texts = {}, {}, []
for cid, c in contracts.items():
    ch = chunk_text(c["text"], SIZE, OVERLAP)
    chunks[cid] = ch
    offs[cid] = (len(texts), len(texts) + len(ch))
    texts += [x["text"] for x in ch]
emb = Embedder(FT_PATH)
vecs = cached_embeddings(emb, texts, os.path.join("data", "indexes", f"emb_minilm-contracts-ft_{SPLIT}_{SIZE}_{OVERLAP}.npy"))


def top5(g):
    a, b = offs[g["contract_id"]]
    qv = emb.encode([g["question"]])[0]
    order = np.argsort(-(vecs[a:b] @ qv), kind="stable")[:TOP_K]
    return [chunks[g["contract_id"]][i] for i in order]


cases = []
for r in recs:
    if not (r["called"] and r["verdict"] == "FOUND"):
        continue
    g = gold[r["qid"]]
    tc = top5(g)
    cited = [c for c in r["cited"] if 1 <= c <= len(tc)]
    if not g["answerable"]:
        cases.append(("FALSE ANSWER (annotators found no such clause)", r, g, tc, cited))
    elif not any(is_hit(tc[c - 1], g["answers"]) for c in cited):
        cases.append(("ANSWERABLE BUT CITED PASSAGE MISSES THE GOLD SPAN", r, g, tc, cited))

print(f"{len(cases)} cases to read\n")
for n, (label, r, g, tc, cited) in enumerate(cases, 1):
    print("=" * 100)
    print(f"[{n}] {label} | {g['category']} | {g['qid']}")
    print("QUESTION:", g["question"])
    print("MODEL SAID:", re.sub(r"\s+", " ", r["raw"])[:420])
    if g["answerable"]:
        print("GOLD ANSWER (annotators):", re.sub(r"\s+", " ", g["answers"][0]["text"])[:300])
    for c in cited[:1]:
        print(f"CITED PASSAGE [{c}]:", re.sub(r"\s+", " ", tc[c - 1]["text"])[:700])