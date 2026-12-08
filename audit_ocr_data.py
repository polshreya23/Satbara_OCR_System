import csv
import re
from collections import Counter
from pathlib import Path
from PIL import Image

ROOT = Path(r"C:\Satbara_OCR_Project")
CSV_PATH = ROOT / "04_checkpoints" / "val_crops_v2.csv"

IMG_COLS = ("img_path", "image_path", "path", "crop_path", "file_path", "filename", "file", "image")
LBL_COLS = ("label", "text", "gt", "ground_truth", "target", "transcript", "ocr_text")


def classify_line(text: str) -> str:
    t = text.strip()
    if re.search(r"\b\d{6}\b", t) or any(k in t for k in ["ता.", "जि.", "गाव"]):
        return "header_or_pin"
    if re.search(r"\d+\s*/\s*\d+|\b(गट|सर्वे)\b", t):
        return "gat_or_survey"
    if re.search(r"\d+\.\d+|हे\.?आर|वर्ग|खाते|कलम", t):
        return "tenure_or_area"
    if re.search(r"[0-9०-९]", t):
        return "numeric_other"
    return "marathi_text_or_name"


def pick_col(row: dict, candidates: tuple) -> str:
    for col in candidates:
        val = row.get(col)
        if val is not None and str(val).strip():
            return str(val).strip()
    return ""


def resolve_image_file(raw_path: str, index_map: dict) -> Path | None:
    if not raw_path:
        return None
    p = Path(raw_path)
    for c in (p, ROOT / p, CSV_PATH.parent / p):
        try:
            if c.is_file():
                return c
        except OSError:
            continue
    if p.name in index_map:
        return index_map[p.name]
    return None


def main():
    if not CSV_PATH.exists():
        print("CSV not found:", CSV_PATH)
        return

    with CSV_PATH.open("r", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        rows = list(reader)
        cols = reader.fieldnames or []

    print("CSV columns:", cols)
    if not rows:
        print("No rows found in:", CSV_PATH)
        return

    image_index = {}
    for ext in ("*.png", "*.jpg", "*.jpeg", "*.bmp", "*.tif", "*.tiff"):
        for fp in ROOT.rglob(ext):
            if "synthetic_satbara_crops" in fp.parts:
                continue
            try:
                if fp.is_file():
                    image_index.setdefault(fp.name, fp)
            except OSError:
                continue

    field_counts = Counter()
    char_counts = Counter()
    widths, heights, means = [], [], []
    group_counts = Counter()
    missing = 0
    sample_missing = []

    for row in rows:
        img_raw = pick_col(row, IMG_COLS)
        label = pick_col(row, LBL_COLS)

        field_counts[classify_line(label)] += 1
        for ch in label:
            if not ch.isspace():
                char_counts[ch] += 1

        grp = (
            row.get("source")
            or row.get("pdf_id")
            or row.get("doc_id")
            or Path(img_raw).parent.name
            or "unknown"
        )
        group_counts[str(grp).strip()] += 1

        img_file = resolve_image_file(img_raw, image_index)
        if img_file is None:
            missing += 1
            if len(sample_missing) < 5:
                sample_missing.append(img_raw)
            continue

        try:
            with Image.open(img_file) as raw_im:
                im = raw_im.convert("L")
                w, h = im.size
                widths.append(w)
                heights.append(h)
                px = list(im.getdata())
                means.append(sum(px) / max(1, len(px)))
        except OSError:
            missing += 1

    print("Total rows:", len(rows), "| Missing images:", missing)
    if sample_missing:
        print("Sample img_path values:", sample_missing)
    print("Field distribution:", dict(field_counts))
    print("Top 15 characters:", char_counts.most_common(15))
    print("Rarest 15 characters:", char_counts.most_common()[:-16:-1])
    if widths:
        print(f"Width min/avg/max: {min(widths)} / {sum(widths)/len(widths):.1f} / {max(widths)}")
        print(f"Height min/avg/max: {min(heights)} / {sum(heights)/len(heights):.1f} / {max(heights)}")
        print(f"Grayscale mean min/avg/max: {min(means):.1f} / {sum(means)/len(means):.1f} / {max(means):.1f}")
    print("Unique groups / top 5 group sizes:", len(group_counts), group_counts.most_common(5))


if __name__ == "__main__":
    main()