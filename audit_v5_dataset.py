import re
from collections import Counter
from pathlib import Path
import pandas as pd

ROOT = Path(r"C:\Satbara_OCR_Project")
CKPT_DIR = ROOT / "04_checkpoints"
TRAIN_V5 = CKPT_DIR / "train_crops_v5.csv"
VAL_CSV = CKPT_DIR / "val_crops_v2.csv"

df = pd.read_csv(TRAIN_V5, encoding="utf-8-sig").fillna("")
img_col = "img_path" if "img_path" in df.columns else df.columns[0]
lbl_col = "label" if "label" in df.columns else df.columns[1]

print(f"Total rows in {TRAIN_V5.name}: {len(df)}")
print(f"Columns: {list(df.columns)}\n")

def infer_doc_source(p_str: str) -> str:
    fn = Path(str(p_str)).name
    m_p = re.match(r"^(p\d+)_", fn, re.IGNORECASE)
    if m_p:
        return m_p.group(1).lower()
    m_pdf = re.match(r"^(pdf\d+)_", fn, re.IGNORECASE)
    if m_pdf:
        return m_pdf.group(1).lower()
    m_num = re.match(r"^(\d+)_p\d+", fn, re.IGNORECASE)
    if m_num:
        return f"set_{m_num.group(1)}"
    parent = Path(str(p_str)).parent.name
    return parent if parent else "unknown"

doc_counts = Counter(infer_doc_source(p) for p in df[img_col])
print("Source distribution across training crops:")
for src, cnt in doc_counts.most_common():
    print(f"  {src:18s}: {cnt:3d} ({100.0 * cnt / max(1, len(df)):5.1f}%)")

char_counts = Counter()
for txt in df[lbl_col]:
    for ch in str(txt).strip():
        char_counts[ch] += 1

print(f"\nUnique characters in train_crops_v5.csv: {len(char_counts)} (total chars: {sum(char_counts.values())})")
print("\nTop 25 most frequent characters:")
for ch, cnt in char_counts.most_common(25):
    print(f"  {ch!r:8s} (U+{ord(ch):04X}): {cnt:3d}")

print("\nBottom 25 least frequent characters (count <= 2):")
rare = [(ch, cnt) for ch, cnt in sorted(char_counts.items(), key=lambda x: (x[1], x[0])) if cnt <= 2]
for ch, cnt in rare[:25]:
    print(f"  {ch!r:8s} (U+{ord(ch):04X}): {cnt:3d}")

top5_fns = {
    "1_p02_w0019.png",
    "p165_116_pg1_111.png",
    "2_p01_w0049.png",
    "p165_114_pg1_111.png",
    "p165_156_pg1_067.png",
}
df_val = pd.read_csv(VAL_CSV, encoding="utf-8-sig").fillna("")
vi_col = "img_path" if "img_path" in df_val.columns else df_val.columns[0]
vl_col = "label" if "label" in df_val.columns else df_val.columns[1]

print("\nCharacter support in train_crops_v5.csv for top-5 validation error GT labels:")
for _, r in df_val.iterrows():
    fn = Path(str(r[vi_col])).name
    if fn in top5_fns:
        gt = str(r[vl_col]).strip()
        support = [(ch, char_counts.get(ch, 0)) for ch in gt]
        min_ch, min_c = min(support, key=lambda x: x[1])
        zero_chs = sorted({ch for ch, c in support if c == 0})
        print(f"  {fn:22s} | GT={gt!r} | zero_in_train={zero_chs} | min_freq={min_ch!r}:{min_c}")
