import json


def load_contracts(split, path=r"data\processed\contracts.jsonl"):
    out = {}
    with open(path, encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            if r["split"] == split:
                out[r["contract_id"]] = r
    return out


def load_gold(split, answerable_only=True, path=r"data\gold\gold_questions.jsonl"):
    rows = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            g = json.loads(line)
            if g["split"] == split and (g["answerable"] or not answerable_only):
                rows.append(g)
    return rows