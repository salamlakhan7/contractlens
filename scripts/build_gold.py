import json, random, os
from collections import Counter

JSON_PATH = r"data\raw\cuad\CUAD_v1\CUAD_v1.json"
SEED = 42

QUESTIONS = {
    "Governing Law": "Which state's or country's law governs this contract?",
    "Expiration Date": "When does this contract expire or end?",
    "Anti-Assignment": "Can a party assign this contract to someone else without consent?",
    "Cap On Liability": "Is there a limit on how much a party can be liable for?",
    "Uncapped Liability": "Is any liability left unlimited or excluded from the cap?",
    "Audit Rights": "Can a party audit the other's books or records?",
    "Termination For Convenience": "Can a party terminate this contract early without cause?",
    "Exclusivity": "Does the contract give exclusive rights or restrict dealing with others?",
    "Renewal Term": "Does the contract renew automatically, and for how long?",
    "Insurance": "What insurance must a party maintain?",
    "Change Of Control": "What happens if a party is acquired or changes control?",
    "Non-Compete": "Is a party restricted from competing with the other?",
}

data = json.load(open(JSON_PATH, encoding="utf-8"))["data"]
n = len(data)

idx = list(range(n))
random.Random(SEED).shuffle(idx)
n_train, n_dev = int(0.70 * n), int(0.15 * n)
split_of = {}
for rank, i in enumerate(idx):
    split_of[i] = "train" if rank < n_train else ("dev" if rank < n_train + n_dev else "test")

os.makedirs(os.path.join("data", "processed"), exist_ok=True)
os.makedirs(os.path.join("data", "gold"), exist_ok=True)

rows, seen_cats = [], set()
with open(os.path.join("data", "processed", "contracts.jsonl"), "w", encoding="utf-8") as fc:
    for i, c in enumerate(data):
        cid = f"c{i:03d}"
        para = c["paragraphs"][0]
        fc.write(json.dumps({"contract_id": cid, "title": c["title"],
                             "split": split_of[i], "text": para["context"]},
                            ensure_ascii=False) + "\n")
        for q in para["qas"]:
            cat = q["id"].split("__")[-1]
            if cat not in QUESTIONS:
                continue
            seen_cats.add(cat)
            answers = [{"start": a["answer_start"],
                        "end": a["answer_start"] + len(a["text"]),
                        "text": a["text"]} for a in q["answers"]]
            rows.append({"qid": f"{cid}__{cat}", "contract_id": cid, "split": split_of[i],
                         "category": cat, "question": QUESTIONS[cat],
                         "answerable": len(answers) > 0, "answers": answers})

with open(os.path.join("data", "gold", "gold_questions.jsonl"), "w", encoding="utf-8") as fg:
    for r in rows:
        fg.write(json.dumps(r, ensure_ascii=False) + "\n")

missing = set(QUESTIONS) - seen_cats
print("categories not found in data:", missing if missing else "none")
print("contracts per split:", dict(Counter(split_of.values())))
print("question rows:", len(rows), "| answerable:", sum(r["answerable"] for r in rows),
      "| unanswerable:", sum(not r["answerable"] for r in rows))
print()
print(f"{'category':30} {'test answerable':>16} {'test unanswerable':>18}")
for cat in QUESTIONS:
    a = sum(1 for r in rows if r["split"] == "test" and r["category"] == cat and r["answerable"])
    u = sum(1 for r in rows if r["split"] == "test" and r["category"] == cat and not r["answerable"])
    print(f"{cat:30} {a:>16} {u:>18}")
