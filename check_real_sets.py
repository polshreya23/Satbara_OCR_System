import csv
from pathlib import Path
ROOT = Path(r"C:\Satbara_OCR_Project")
def imgs(p):
    if not p.exists(): return set()
    return {(r.get("img_path") or r.get("image_path") or "").strip().lower() for r in csv.DictReader(p.open("r", encoding="utf-8-sig")) if (r.get("img_path") or r.get("image_path") or "").strip()}
val_s = imgs(ROOT / "04_checkpoints/val_crops_v2.csv")
v7_s = imgs(ROOT / "04_checkpoints/train_crops_v7.csv")
cands = ["04_checkpoints/train_crops_v9.csv", "04_checkpoints/combined_invocab_train.csv", "04_checkpoints/gold_plus_pool_labels.csv", "02_crops_165pdfs_pool/satbara_6fields_final_ready.csv"]
for rel in cands:
    fp = ROOT / rel
    if not fp.exists(): continue
    rows = list(csv.DictReader(fp.open("r", encoding="utf-8-sig")))
    s = imgs(fp)
    print(rel, "n=", len(rows), "cols=", list(rows[0].keys()) if rows else [], "val_ov=", len(s & val_s), "v7_ov=", len(s & v7_s), "sample=", rows[0] if rows else {})