import argparse
import json
import re
import sys

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
sys.path.insert(0, "src")
from contractlens.pipeline import ContractLens

REPL = (("\u2011", "-"), ("\u2010", "-"), ("\u2013", "-"), ("\u2014", "-"),
        ("\u2018", "'"), ("\u2019", "'"), ("\u201c", '"'), ("\u201d", '"'))


def quotes_from(raw):
    return re.findall(r'QUOTE:\s*["\u201c](.*?)["\u201d]\s*(?:[\[\u3010]\d+[\]\u3011])?', raw or "", re.S)


def highlight(passage, quote):
    q = quote
    for a, b in REPL:
        q = q.replace(a, b)
    out = passage
    for frag in [f.strip(' ."') for f in re.split(r"\.\.\.|\u2026", q) if f.strip(' ."')]:
        pat = r"\s+".join(re.escape(w) for w in frag.split())
        out = re.sub(pat, lambda m: ">>>" + m.group(0) + "<<<", out, count=1, flags=re.I)
    return out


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
print(f"\nMODEL ANSWER:\n{res['answer']}")
qs = quotes_from(res["answer"])
print("\nSOURCE PASSAGES (the original contract text; the model's quoted words are marked >>> <<<):")
for k, c in enumerate(res["passages"], 1):
    if k in res["cited"]:
        body = c["text"]
        for q in qs:
            body = highlight(body, q)
        print(f"\n[{k}] CITED, chars {c['start']}-{c['end']}\n{body}")
    else:
        print(f"\n[{k}] not cited, chars {c['start']}-{c['end']}\n{c['text'][:300]}...")