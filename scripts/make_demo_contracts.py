"""Pick 8 test-split contracts for the public demo (CC BY 4.0, credited in ATTRIBUTION.md).
Chosen for variety (many clause types present) and moderate length, NOT as a representative sample."""
import json
import os
from collections import defaultdict

rows = [json.loads(l) for l in open("data/processed/contracts.jsonl", encoding="utf-8")]
gold = [json.loads(l) for l in open("data/gold/gold_questions.jsonl", encoding="utf-8")]
present = defaultdict(set)
for g in gold:
    if g["answerable"]:
        present[g["contract_id"]].add(g["category"])

cands = [r for r in rows if r["split"] == "test" and 8000 <= len(r["text"]) <= 60000]
cands.sort(key=lambda r: (-len(present[r["contract_id"]]), r["contract_id"]))
pick = sorted(cands[:8], key=lambda r: r["contract_id"])

os.makedirs("data/demo", exist_ok=True)
with open("data/demo/contracts.jsonl", "w", encoding="utf-8") as f:
    for r in pick:
        f.write(json.dumps(r, ensure_ascii=False) + "\n")

total = 0
for r in pick:
    total += len(r["text"])
    print(f"{r['contract_id']}  clause types present: {len(present[r['contract_id']]):2d}  chars: {len(r['text']):6d}  {r['title'][:60]}")
print(f"\nwrote data/demo/contracts.jsonl ({total / 1e3:.0f}K characters in total)")