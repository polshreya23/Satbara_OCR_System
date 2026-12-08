import csv, cv2, numpy as np
from pathlib import Path
ROOT = Path(r"C:\Satbara_OCR_Project")
def res(s):
    p = Path(s)
    if p.exists(): return p
    for b in (ROOT, ROOT / "synthetic_satbara_crops", ROOT / "04_checkpoints"):
        if (b / p).exists(): return b / p
        if (b / p.name).exists(): return b / p.name
    return p
def stats(csv_p):
    if not csv_p.exists(): return (0, 0, 0, 0)
    hs, ws, ls = [], [], []
    for r in csv.DictReader(csv_p.open("r", encoding="utf-8-sig")):
        ip = res((r.get("img_path") or r.get("image_path") or "").strip())
        lbl = (r.get("label") or r.get("text") or "").strip()
        if ip.exists() and lbl:
            g = cv2.imread(str(ip), cv2.IMREAD_GRAYSCALE)
            if g is not None: hs.append(g.shape[0]); ws.append(g.shape[1]); ls.append(len(lbl))
    if not hs: return (0, 0, 0, 0)
    return len(hs), round(float(np.mean(hs)), 1), round(float(np.mean(ws)), 1), round(float(np.mean(ls)), 1)
print("SYN:", stats(ROOT / "synthetic_satbara_crops" / "synthetic_train.csv"))
print("VAL:", stats(ROOT / "04_checkpoints" / "val_crops_v2.csv"))
print("REAL_TR:", stats(ROOT / "04_checkpoints" / "train_crops_v7.csv"))