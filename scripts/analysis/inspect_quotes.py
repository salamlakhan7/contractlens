import json, os, re, sys
from collections import Counter
from difflib import SequenceMatcher
import numpy as np
sys.stdout.reconfigure(encoding="utf-8", errors="replace")
sys.path.insert(0, "src")
from contractlens.ingestion.loader import load_contracts, load_gold
from contractlens.ingestion.chunking import chunk_text
from contractlens.retrieval.embedder import Embedder
from contractlens.retrieval.dense import cached_embeddings

SPLIT, SIZE, OVERLAP, TOP_K = "dev", 800, 120, 5
FT_PATH = os.path.join("models", "minilm-contracts-ft")

recs = [json.loads(l) for l in open(os.path.join("data", "indexes", "gen_dev.jsonl"), encoding="utf-8")]
bad = [r for r in recs if r["called"] and r["verdict"] == "FOUND" and not r["quote_ok"]]
found = [r for r in recs if r["called"] and r["verdict"] == "FOUND"]
print(f"FOUND answers: {len(found)} | quote not verified by the strict check: {len(bad)}")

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


def norm(s):
    s = (s.replace("\u2019", "'").replace("\u2018", "'").replace("\u201c", '"')
          .replace("\u201d", '"').replace("\u2013", "-").replace("\u2014", "-"))
    return re.sub(r"\s+", " ", s).lower().strip()


cats, coverages, examples = Counter(), [], []
for r in bad:
    g = gold[r["qid"]]
    cid = g["contract_id"]
    a, b = offs[cid]
    qv = emb.encode([g["question"]])[0]
    order = np.argsort(-(vecs[a:b] @ qv), kind="stable")[:TOP_K]
    passages = [norm(chunks[cid][i]["text"]) for i in order]
    m = re.search(r'QUOTE:\s*["\u201c](.*?)["\u201d]\s*(?:\[(\d+)\])?', r["raw"], re.S)
    if not m:
        cats["no_quote_parsed"] += 1
        continue
    qt = norm(m.group(1))
    n = int(m.group(2)) if m.group(2) else None
    parts = [p.strip() for p in re.split(r"\.\.\.|\u2026", qt) if p.strip()]
    if n is not None and not (1 <= n <= len(passages)):
        cats["cited_number_out_of_range"] += 1
    elif n is not None and qt in passages[n - 1]:
        cats["verbatim_parser_too_strict"] += 1
    elif any(qt in p for p in passages):
        cats["verbatim_but_number_missing_or_wrong"] += 1
    elif parts and all(any(pt in p for p in passages) for pt in parts):
        cats["verbatim_fragments_joined_by_ellipsis"] += 1
    else:
        cats["not_verbatim_anywhere"] += 1
        best = max(SequenceMatcher(None, qt, p, autojunk=False).find_longest_match(0, len(qt), 0, len(p)).size
                   for p in passages)
        coverages.append(best / max(len(qt), 1))
        examples.append((g["question"], qt[:260], round(best / max(len(qt), 1), 2), g["answerable"]))

print()
for k, v in cats.most_common():
    print(f"  {k:40} {v}")
if coverages:
    print(f"\nnot_verbatim_anywhere: longest contiguous verbatim stretch covers {np.mean(coverages):.0%} of the quote on average "
          f"(median {np.median(coverages):.0%}); high = near-verbatim with small edits, low = largely not in the passages")
    for q, qt, cov, ans in examples[:4]:
        print(f"\nQ: {q}  [answerable={ans}]\nQUOTE: {qt}\nlongest verbatim stretch: {cov:.0%}")