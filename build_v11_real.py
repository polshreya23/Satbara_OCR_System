import csv, json
from pathlib import Path
ROOT = Path(r"C:\Satbara_OCR_Project")
v = json.loads((ROOT / "04_checkpoints/vocab_v2.json").read_text(encoding="utf-8"))
c2i = set(v.get("char_to_idx", {}).keys())
def res(s):
    p0 = Path(s)
    for c in [p0, ROOT / p0, ROOT / "02_gold_dataset/crops" / p0.name, ROOT / "02_crops_165pdfs_pool" / p0.name, ROOT / "04_checkpoints" / p0.name, ROOT / "synthetic_satbara_crops" / p0.name]:
        if c.exists(): return c
    return None
val_b = {Path((r.get("img_path") or r.get("crop_path") or r.get("image_path") or "").strip()).name.lower() for r in csv.DictReader((ROOT / "04_checkpoints/val_crops_v2.csv").open("r", encoding="utf-8-sig")) if (r.get("img_path") or r.get("crop_path") or r.get("image_path") or "").strip()}
seen = set(); rows = []
for rel, col in [("04_checkpoints/train_crops_v7.csv", "img_path"), ("04_checkpoints/train_crops_v9.csv", "img_path"), ("04_checkpoints/gold_plus_pool_labels.csv", "crop_path")]:
    fp = ROOT / rel
    if not fp.exists(): continue
    for r in csv.DictReader(fp.open("r", encoding="utf-8-sig")):
        raw = (r.get(col) or r.get("img_path") or r.get("crop_path") or r.get("image_path") or "").strip()
        lbl = (r.get("label") or r.get("text") or "").strip()
        if not raw or not lbl: continue
        bn = Path(raw).name.lower()
        if bn in val_b or bn in seen: continue
        if not all(ch in c2i for ch in lbl): continue
        ip = res(raw)
        if not ip: continue
        seen.add(bn)
        rows.append({"img_path": str(ip), "label": lbl, "src": rel})
out = ROOT / "04_checkpoints/train_crops_v11_real.csv"
with out.open("w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, fieldnames=["img_path", "label", "src"])
    w.writeheader(); w.writerows(rows)
print("Rebuilt", out, "rows=", len(rows))
