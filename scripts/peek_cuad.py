import json, sys
sys.stdout.reconfigure(encoding="utf-8", errors="replace")

p = r"data\raw\cuad\CUAD_v1\CUAD_v1.json"
d = json.load(open(p, encoding="utf-8"))

total = sum(len(pa["qas"]) for c in d["data"] for pa in c["paragraphs"])
with_ans = sum(1 for c in d["data"] for pa in c["paragraphs"] for q in pa["qas"] if q["answers"])
print("paragraphs per contract (first):", len(d["data"][0]["paragraphs"]))
print("ALL contracts: total question slots =", total, "| with an answer =", with_ans)
print()

c = d["data"][0]
para = c["paragraphs"][0]
ctx = para["context"]
print("TITLE:", c["title"])
print("CONTEXT length (characters):", len(ctx))
answered = [q for q in para["qas"] if q["answers"]]
print("this contract: questions WITH answer =", len(answered), "| without =", len(para["qas"]) - len(answered))
print()
print("EXAMPLE QUESTION TEXT:")
print(para["qas"][0]["question"])
print()
for q in answered[:3]:
    a = q["answers"][0]
    start = a["answer_start"]
    ok = ctx[start:start + len(a["text"])] == a["text"]
    print("ID:", q["id"])
    print("ANSWER START:", start, "| span matches contract text:", ok)
    print("ANSWER TEXT:", a["text"][:300].replace("\n", " "))
    print("-----")
