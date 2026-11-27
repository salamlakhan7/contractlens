import os, json, zipfile

ZIP_PATH = os.path.join(os.path.expanduser("~"), "Downloads", "CUAD_v1.zip")
DEST = os.path.abspath(os.path.join("data", "raw", "cuad"))

def long_path(p):
    p = os.path.abspath(p)
    if os.name == "nt" and not p.startswith("\\\\?\\"):
        p = "\\\\?\\" + p
    return p

extracted = skipped = 0
with zipfile.ZipFile(ZIP_PATH) as z:
    for info in z.infolist():
        name = info.filename
        if name.startswith("__MACOSX") or "full_contract_pdf" in name.lower():
            skipped += 1
            continue
        target = long_path(os.path.join(DEST, name))
        if info.is_dir():
            os.makedirs(target, exist_ok=True)
            continue
        os.makedirs(os.path.dirname(target), exist_ok=True)
        with z.open(info) as src, open(target, "wb") as out:
            out.write(src.read())
        extracted += 1

print("files extracted:", extracted, "| skipped (PDFs etc.):", skipped)

json_path = txt_count = None
txt_count = 0
for root, dirs, files in os.walk(long_path(DEST)):
    for f in files:
        if f == "CUADv1.json":
            json_path = os.path.join(root, f)
        if f.lower().endswith(".txt"):
            txt_count += 1

print("text contracts found:", txt_count)
if json_path:
    with open(json_path, encoding="utf-8") as fh:
        data = json.load(fh)
    print("annotation file found. contracts in JSON:", len(data["data"]))
    print("first contract title:", data["data"][0]["title"])
else:
    print("CUADv1.json NOT found")
