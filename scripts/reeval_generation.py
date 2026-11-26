import json, os, re, sys
import numpy as np
sys.stdout.reconfigure(encoding="utf-8", errors="replace")
sys.path.insert(0, "src")
from contractlens.ingestion.loader import load_contracts, load_gold
from contractlens.ingestion.chunking import chunk_text
from contractlens.retrieval.embedder import Embedder
from contractlens.retrieval.dense import cached_embeddings
from contractlens.evaluation.metrics import is_hit, bootstrap_ci

SPLIT, SIZE, OVERLAP, TOP_K = "dev", 800, 120, 5
FT_PATH = os.path.join("models", "minilm-contracts-ft")
recs = {}
for line in open(os.path.join("data", "indexes", "gen_dev.jsonl"), encoding="utf-8"):
    r = json.loads(line)
    recs[r["qid"]] = r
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
qs = sorted({gold[q]["question"] for q in recs})
qv = dict(zip(qs, emb.encode(qs)))


def top5(g):
    a, b = offs[g["contract_id"]]
    order = np.argsort(-(vecs[a:b] @ qv[g["question"]]), kind="stable")[:TOP_K]
    return [chunks[g["contract_id"]][i] for i in order]


def norm(s):
    for a, b in (("\u2011", "-"), ("\u2010", "-"), ("\u2013", "-"), ("\u2014", "-"), ("\u2018", "'"),
                 ("\u2019", "'"), ("\u201c", '"'), ("\u201d", '"'), ("\u2026", "...")):
        s = s.replace(a, b)
    return re.sub(r"\s+", " ", s).lower().strip()


CITE = re.compile(r"[\[\u3010](\d+)[\]\u3011]")
END_CITE = re.compile(r"[\[\u3010](\d+)[\]\u3011]\s*$")


def quote_tier(part, passages):
    part = part.strip()
    m = END_CITE.search(part)
    n = int(m.group(1)) if m else None
    q = part[:m.start()].strip() if m else part
    q = norm(q.strip('"\u201c\u201d ').replace('\\"', '"'))
    if not q or q == "none":
        return 3
    pool = [norm(passages[n - 1])] if n and 1 <= n <= len(passages) else [norm(p) for p in passages]
    if any(q in p for p in pool):
        return 1
    frags = [f.strip(' ."') for f in q.split("...") if f.strip(' ."')]
    if "..." in q and frags and all(any(f in p for p in pool) for f in frags):
        return 2
    return 3


def overlap_any(c, answers):
    return any(min(c["end"], a["end"]) - max(c["start"], a["start"]) > 0 for a in answers)


old_g, new_g, new_s, un_found = [], [], [], 0
grp, tiers, kept_q = [], [], []
n_un = 0
for qid, r in recs.items():
    g = gold[qid]
    tc = top5(g)
    found = r["zone"] != "not_found" and r["verdict"] == "FOUND"
    body = r["raw"].split("VERDICT:", 1)[-1] if r["raw"] else ""
    cited_new = sorted({int(x) for x in CITE.findall(body) if 1 <= int(x) <= len(tc)})
    cited_old = [c for c in r["cited"] if 1 <= c <= len(tc)]
    if g["answerable"]:
        old_g.append(found and any(is_hit(tc[c - 1], g["answers"]) for c in cited_old))
        new_g.append(found and any(is_hit(tc[c - 1], g["answers"]) for c in cited_new))
        new_s.append(found and any(overlap_any(tc[c - 1], g["answers"]) for c in cited_new))
        grp.append(g["contract_id"])
    else:
        n_un += 1
        un_found += int(found)
    if found and r["called"]:
        parts = r["raw"].split("QUOTE:")[1:]
        t = min((quote_tier(p, [c["text"] for c in tc]) for p in parts), default=3)
        tiers.append(t)
        kept_q.append((g["answerable"], g["question"], parts[0].strip()[:220] if parts else ""))

print(f"SANITY old definition: grounded-correct {np.mean(old_g):.1%} (printed earlier: 67.5%) | unanswerable false answers {un_found}/{n_un} (earlier: 14/119)")
m, lo, hi = bootstrap_ci(np.array(new_g, float), grp)
print(f"\ngrounded-correct, primary definition, fixed citation parser: {m:.1%} [{lo:.1%}, {hi:.1%}]")
m, lo, hi = bootstrap_ci(np.array(new_s, float), grp)
print(f"sensitivity: cited chunk overlaps the gold span at all:       {m:.1%} [{lo:.1%}, {hi:.1%}]")
t = np.array(tiers)
print(f"\nQuote check on {len(t)} FOUND answers (normalized hyphens/quotes):")
print(f"  tier 1 exact quote in the cited passage:        {np.mean(t == 1):.1%}")
print(f"  tier 2 fragments joined by '...' all verbatim:  {np.mean(t == 2):.1%}")
print(f"  tier 3 not verified:                            {np.mean(t == 3):.1%}")
print("\nTier-3 quotes (first 6):")
k = 0
for ans, q, part in kept_q:
    if k >= 6:
        break
    if quote_tier(part, [part]) == 3 and False:
        continue
    k += 1