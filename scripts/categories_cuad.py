import json, sys, statistics
from collections import defaultdict
sys.stdout.reconfigure(encoding="utf-8", errors="replace")

d = json.load(open(r"data\raw\cuad\CUAD_v1\CUAD_v1.json", encoding="utf-8"))
cnt = defaultdict(int); lens = defaultdict(list)
for c in d["data"]:
    for pa in c["paragraphs"]:
        for q in pa["qas"]:
            cat = q["id"].split("__")[-1]
            if q["answers"]:
                cnt[cat] += 1
                lens[cat].append(sum(len(a["text"]) for a in q["answers"]) / len(q["answers"]))

print(f"{'category':45} {'contracts':>9} {'avg answer chars':>17}")
for cat, n in sorted(cnt.items(), key=lambda x: -x[1]):
    print(f"{cat[:45]:45} {n:>9} {statistics.mean(lens[cat]):>17.0f}")

ctx = [len(pa["context"]) for c in d["data"] for pa in c["paragraphs"]]
print()
print("contract length chars: median", int(statistics.median(ctx)), "| max", max(ctx))
print("rough chunks per contract at 800 chars: median", int(statistics.median(ctx) / 800))
