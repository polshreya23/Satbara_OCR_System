import json
from pathlib import Path
import pandas as pd

ROOT = Path(r"C:\Satbara_OCR_Project")
CKPT_DIR = ROOT / "04_checkpoints"
TRAIN_V7 = CKPT_DIR / "train_crops_v7.csv"
CAND_CSV = CKPT_DIR / "v8_165_candidates_to_label.csv"
VOCAB_PATH = CKPT_DIR / "vocab_v2.json"
OUT_V8_CSV = CKPT_DIR / "train_crops_v8.csv"

# Crisp single-line labels visually verified from v8_165_candidates_part1.png
# (Excludes watermark-heavy/split table cells; any extra labels added to
#  v8_165_candidates_to_label.csv by the user are automatically merged too.)
VERIFIED_PART1_LABELS = {
    "corpus165_line_01_doc1_pg1.png": "गाव(Village) *",
    "corpus165_line_02_doc1_pg1.png": "जिल्हा(District)",
    "corpus165_line_03_doc1_pg1.png": "भाषा निवडा(Select language) *",
    "corpus165_line_05_doc1_pg1.png": "पाहिले नाव(First Name) *",
    "corpus165_line_06_doc1_pg1.png": "क-प्रत(K-Prat)",
    "corpus165_line_07_doc1_pg1.png": "अमरावती",
    "corpus165_line_08_doc1_pg1.png": "नाव(Name)",
    "corpus165_line_09_doc1_pg1.png": "७/१२(7/12)",
    "corpus165_line_10_doc1_pg1.png": "७/१२ माहिती (7/12 Details)",
    "corpus165_line_13_doc1_pg1.png": "सौंदळी हिरापूर",
    "corpus165_line_14_doc1_pg1.png": "८अ(8A)",
    "corpus165_line_15_doc1_pg1.png": "पाहिले नाव",
    "corpus165_line_17_doc1_pg1.png": "अधिकार अभिलेखाचा प्रकार निवडा(Select Record of Right)",
    "corpus165_line_19_doc1_pg1.png": "कुळ, खंड व इतर अधिकार",
}


def is_clean_marathi_label(txt: str) -> bool:
    s = (txt or "").strip()
    if len(s) < 2:
        return False
    if not any("\u0900" <= ch <= "\u097f" for ch in s):
        return False
    if "http" in s.lower() or "www." in s.lower() or ".gov.in" in s.lower():
        return False
    return True


def main():
    df_base = pd.read_csv(TRAIN_V7, encoding="utf-8-sig").fillna("")
    img_col = "img_path" if "img_path" in df_base.columns else df_base.columns[0]
    lbl_col = "label" if "label" in df_base.columns else df_base.columns[1]

    clean_base_rows = []
    seen_paths = set()
    for _, r in df_base.iterrows():
        p = str(r[img_col]).strip()
        lbl = str(r[lbl_col]).strip()
        if p and Path(p).exists() and p not in seen_paths and is_clean_marathi_label(lbl):
            seen_paths.add(p)
            clean_base_rows.append({img_col: p, lbl_col: lbl})

    merged = dict(VERIFIED_PART1_LABELS)
    cand_map = {}
    if CAND_CSV.exists():
        cdf = pd.read_csv(CAND_CSV, encoding="utf-8-sig").fillna("")
        for _, r in cdf.iterrows():
            cname = str(r.get("crop_name", "")).strip()
            ipath = str(r.get("img_path", "")).strip()
            ulbl = str(r.get("manual_marathi_label", "")).strip()
            if cname and ipath:
                cand_map[cname] = ipath
            if cname and ulbl:
                merged[cname] = ulbl

    added = 0
    for cname, lbl in merged.items():
        if not is_clean_marathi_label(lbl):
            continue
        p = cand_map.get(cname, "")
        if not p or not Path(p).exists():
            matches = list(ROOT.rglob(cname))
            p = str(matches[0]) if matches else ""
        if p and Path(p).exists() and p not in seen_paths:
            seen_paths.add(p)
            clean_base_rows.append({img_col: p, lbl_col: lbl})
            added += 1

    df_v8 = pd.DataFrame(clean_base_rows)
    df_v8.to_csv(OUT_V8_CSV, index=False, encoding="utf-8-sig")
    print(f"Built {OUT_V8_CSV.name}: {len(df_v8)} clean Marathi rows ({len(clean_base_rows) - added} from v7 + {added} newly labelled from 165-PDF corpus)")


if __name__ == "__main__":
    main()
