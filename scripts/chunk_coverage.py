import json, sys, statistics
sys.stdout.reconfigure(encoding="utf-8", errors="replace")
sys.path.insert(0, "src")
from contractlens.ingestion.chunking import chunk_text

contracts = {}
for line in open(r"data\processed\contracts.jsonl", encoding="utf-8"):
    r = json.loads(line)
    contracts[r["contract_id"]] = r
gold = [json.loads(l) for l in open(r"data\gold\gold_questions.jsonl", encoding="utf-8")]
gold = [g for g in gold if g["answerable"] and g["split"] in ("train", "dev")]
print("answerable questions used (train+dev only):", len(gold))


def best_coverage(chunks, answers):
    best = 0.0
    for a in answers:
        span = a["end"] - a["start"]
        if span <= 0:
            continue
        for c in chunks:
            ov = min(c["end"], a["end"]) - max(c["start"], a["start"])
            if ov > 0:
                best = max(best, ov / span)
    return best


# sanity check: chunks must cover the whole text with no gaps
t0 = contracts["c000"]["text"]
ch0 = chunk_text(t0)
assert ch0[0]["start"] == 0 and ch0[-1]["end"] == len(t0)
assert all(ch0[i]["start"] <= ch0[i - 1]["end"] for i in range(1, len(ch0)))
assert all(c["text"] == t0[c["start"]:c["end"]] for c in ch0)
print("sanity check on c000: ok (", len(ch0), "chunks )")
print()

print(f"{'size/overlap':>13} {'chunks/contract':>16} {'avg chars':>10} {'answer fully in 1 chunk':>24} {'>=50% in 1 chunk':>17}")
for size, ov in [(400, 60), (800, 120), (1200, 180), (1600, 240)]:
    cache = {}
    for g in gold:
        cid = g["contract_id"]
        if cid not in cache:
            cache[cid] = chunk_text(contracts[cid]["text"], size, ov)
    per_contract = [len(v) for v in cache.values()]
    avg_chars = statistics.mean(len(c["text"]) for v in cache.values() for c in v)
    cov = [best_coverage(cache[g["contract_id"]], g["answers"]) for g in gold]
    full = sum(c >= 0.999 for c in cov) / len(cov)
    half = sum(c >= 0.5 for c in cov) / len(cov)
    print(f"{str(size)+'/'+str(ov):>13} {int(statistics.median(per_contract)):>16} {avg_chars:>10.0f} {full:>23.1%} {half:>17.1%}")
