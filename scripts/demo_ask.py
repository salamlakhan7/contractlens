import argparse
import json
import sys

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
sys.path.insert(0, "src")
from contractlens.pipeline import ContractLens

p = argparse.ArgumentParser(description="Ask a question about one contract from data/processed/contracts.jsonl")
p.add_argument("--contract", required=True, help="contract id, for example c000")
p.add_argument("--question", required=True)
a = p.parse_args()

text = title = None
with open("data/processed/contracts.jsonl", encoding="utf-8") as f:
    for line in f:
        r = json.loads(line)
        if r["contract_id"] == a.contract:
            text, title = r["text"], r["title"]
            break
if text is None:
    sys.exit(f"contract {a.contract} not found")

cl = ContractLens()
res = cl.ask(cl.index(text), a.question)
print(f"\nCONTRACT: {title}\nQUESTION: {a.question}")
print(f"ZONE: {res['zone']} (re-ranker score {res['rerank_score']:.2f})  VERDICT: {res['verdict']}  QUOTE CHECK TIER: {res['quote_tier']}")
print(f"\nANSWER:\n{res['answer']}")
print("\nSOURCE PASSAGES (read the original text, not just the model's quote):")
for k, c in enumerate(res["passages"], 1):
    mark = "  <- cited" if k in res["cited"] else ""
    print(f"\n[{k}] chars {c['start']}-{c['end']}{mark}\n{c['text'][:500]}")