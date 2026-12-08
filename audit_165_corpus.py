import json
import re
from collections import Counter
from pathlib import Path
import cv2
import numpy as np
import pandas as pd

ROOT = Path(r"C:\Satbara_OCR_Project")
CKPT_DIR = ROOT / "04_checkpoints"
VOCAB_PATH = CKPT_DIR / "vocab_v2.json"
TRAIN_V7 = CKPT_DIR / "train_crops_v7.csv"
VAL_CSV = CKPT_DIR / "val_crops_v2.csv"

MINED_DIR = ROOT / "08_corpus_165_crops"
OUT_AUDIT_JSON = CKPT_DIR / "corpus_165_audit.json"
OUT_CAND_CSV = CKPT_DIR / "v8_165_candidates_to_label.csv"
OUT_SHEET_1 = CKPT_DIR / "v8_165_candidates_part1.png"
OUT_SHEET_2 = CKPT_DIR / "v8_165_candidates_part2.png"


def is_clean_marathi_label(txt: str) -> bool:
    s = (txt or "").strip()
    if len(s) < 2:
        return False
    dev_chars = sum(1 for ch in s if "\u0900" <= ch <= "\u097f")
    if dev_chars == 0:
        return False
    # Exclude obvious URLs or heavy punctuation/symbol noise
    if "http" in s.lower() or "www." in s.lower() or ".gov.in" in s.lower():
        return False
    ratio_dev_or_space_num = sum(
        1 for ch in s if ("\u0900" <= ch <= "\u097f") or ch.isdigit() or ch.isspace() or ch in ":-/()"
    ) / max(1, len(s))
    return ratio_dev_or_space_num >= 0.75


def render_pdf_pages(pdf_path: Path, dpi: int = 200):
    pages = []
    try:
        import pymupdf as fitz_mod
    except ImportError:
        import fitz as fitz_mod
    doc = fitz_mod.open(str(pdf_path))
    mat = fitz_mod.Matrix(dpi / 72.0, dpi / 72.0)
    for idx, page in enumerate(doc, start=1):
        pix = page.get_pixmap(matrix=mat, colorspace=fitz_mod.csGRAY)
        arr = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width)
        pages.append((f"{pdf_path.stem}_pg{idx}", arr))
    return pages


def extract_single_line_crops(gray: np.ndarray, page_tag: str):
    h, w = gray.shape[:2]
    if h < 100 or w < 100:
        return []
    blur = cv2.GaussianBlur(gray, (3, 3), 0)
    thresh = cv2.adaptiveThreshold(
        blur, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, 31, 15
    )
    # Remove long table gridlines
    vk = cv2.getStructuringElement(cv2.MORPH_RECT, (1, max(16, int(h * 0.035))))
    hk = cv2.getStructuringElement(cv2.MORPH_RECT, (max(16, int(w * 0.035)), 1))
    grid = cv2.add(cv2.morphologyEx(thresh, cv2.MORPH_OPEN, vk), cv2.morphologyEx(thresh, cv2.MORPH_OPEN, hk))
    clean_bin = cv2.subtract(thresh, grid)

    lk = cv2.getStructuringElement(cv2.MORPH_RECT, (max(12, w // 70), 2))
    dilated = cv2.dilate(clean_bin, lk, iterations=1)
    contours, _ = cv2.findContours(dilated, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    out = []
    seen = []
    for cnt in contours:
        x, y, bw, bh = cv2.boundingRect(cnt)
        if bh < 16 or bh > 54 or bw < 55 or bw > int(w * 0.68):
            continue
        aspect = bw / float(bh)
        if aspect < 1.6 or aspect > 13.0:
            continue

        overlap = False
        for sx1, sy1, sx2, sy2 in seen:
            ix1, iy1 = max(x, sx1), max(y, sy1)
            ix2, iy2 = min(x + bw, sx2), min(y + bh, sy2)
            if ix2 > ix1 and iy2 > iy1:
                inter = (ix2 - ix1) * (iy2 - iy1)
                if inter / max(1.0, float(bw * bh)) > 0.35:
                    overlap = True
                    break
        if overlap:
            continue

        px = max(4, int(bw * 0.02))
        py = max(3, int(bh * 0.18))
        x1, y1 = max(0, x - px), max(0, y - py)
        x2, y2 = min(w, x + bw + px), min(h, y + bh + py)
        crop = gray[y1:y2, x1:x2]

        mean_v = float(crop.mean())
        std_v = float(crop.std())
        lap_v = float(cv2.Laplacian(crop, cv2.CV_64F).var())
        if mean_v < 115.0 or mean_v > 249.0 or std_v < 15.0 or lap_v < 65.0:
            continue

        thumb = cv2.resize(crop, (64, 16), interpolation=cv2.INTER_AREA).astype(np.float32)
        thumb = (thumb - thumb.mean()) / (thumb.std() + 1e-6)
        seen.append((x1, y1, x2, y2))
        out.append({
            "page": page_tag,
            "H": int(crop.shape[0]),
            "W": int(crop.shape[1]),
            "aspect": round(aspect, 2),
            "sharpness": round(lap_v, 1),
            "thumb": thumb,
            "crop": crop,
        })

    out.sort(key=lambda d: d["sharpness"], reverse=True)
    return out


def build_contact_sheet(items, out_path: Path, cols: int = 2, cell_w: int = 740, cell_h: int = 104):
    if not items:
        return
    rows_n = int(np.ceil(len(items) / float(cols)))
    canvas = np.full((rows_n * cell_h + 20, cols * cell_w + 20, 3), 245, dtype=np.uint8)
    for idx, item in enumerate(items):
        r = idx // cols
        c = idx % cols
        x0 = 10 + c * cell_w
        y0 = 10 + r * cell_h
        cv2.rectangle(canvas, (x0, y0), (x0 + cell_w - 6, y0 + cell_h - 6), (205, 205, 205), 1)
        hdr = f"#{idx+1:02d} {item['crop_name']} | {item['W']}x{item['H']} asp={item['aspect']} sharp={item['sharpness']}"
        cv2.putText(canvas, hdr, (x0 + 8, y0 + 17), cv2.FONT_HERSHEY_SIMPLEX, 0.43, (30, 30, 30), 1)

        bgr = cv2.cvtColor(item["crop"], cv2.COLOR_GRAY2BGR)
        sc = min((cell_w - 20) / float(bgr.shape[1]), (cell_h - 30) / float(bgr.shape[0]))
        nw = max(1, int(round(bgr.shape[1] * sc)))
        nh = max(1, int(round(bgr.shape[0] * sc)))
        rsz = cv2.resize(bgr, (nw, nh), interpolation=cv2.INTER_CUBIC)
        canvas[y0 + 25 : y0 + 25 + nh, x0 + 10 : x0 + 10 + nw] = rsz
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_path), canvas)


def main():
    print("=== 1. AUDITING ALL PDFs & EXISTING DATASETS ===")
    all_pdfs = sorted(ROOT.rglob("*.pdf"))
    all_png_crops = sorted(ROOT.rglob("*.png"))
    all_csvs = sorted(ROOT.rglob("*.csv"))
    all_ckpts = sorted(ROOT.rglob("*.pt"))

    print(f"  Total PDFs found under {ROOT}: {len(all_pdfs)}")
    print(f"  Total PNG files found: {len(all_png_crops)} | CSVs: {len(all_csvs)} | Checkpoints (.pt): {len(all_ckpts)}")

    vocab_data = json.loads(VOCAB_PATH.read_text(encoding="utf-8")) if VOCAB_PATH.exists() else {}
    char_to_idx = vocab_data.get("char_to_idx", {})

    df_tr = pd.read_csv(TRAIN_V7, encoding="utf-8-sig").fillna("") if TRAIN_V7.exists() else pd.DataFrame()
    df_va = pd.read_csv(VAL_CSV, encoding="utf-8-sig").fillna("") if VAL_CSV.exists() else pd.DataFrame()

    clean_tr = []
    noisy_tr = []
    seen_tr_paths = set()
    train_char_counts = Counter()

    for _, r in df_tr.iterrows():
        p = str(r.iloc[0]).strip()
        lbl = str(r.iloc[1]).strip()
        exists = Path(p).exists() if p else False
        dup = p in seen_tr_paths
        seen_tr_paths.add(p)
        if exists and not dup and is_clean_marathi_label(lbl):
            clean_tr.append((p, lbl))
            for ch in lbl:
                train_char_counts[ch] += 1
        else:
            noisy_tr.append({"path": p, "label": lbl, "exists": exists, "dup": dup})

    clean_va = []
    for _, r in df_va.iterrows():
        p = str(r.iloc[0]).strip()
        lbl = str(r.iloc[1]).strip()
        if p and Path(p).exists() and is_clean_marathi_label(lbl):
            clean_va.append((p, lbl))

    print(f"  Train v7 audit: total={len(df_tr)} | clean_marathi={len(clean_tr)} | filtered/excluded={len(noisy_tr)}")
    print(f"  Val v2 audit  : total={len(df_va)} | clean_marathi={len(clean_va)}")
    print(f"  Unique characters in clean Marathi train set: {len(train_char_counts)} | Vocab size: {len(char_to_idx)}")

    # Identify underrepresented or missing Devanagari characters in clean_tr
    dev_all = [ch for ch in char_to_idx.keys() if "\u0900" <= ch <= "\u097f"]
    rare_or_missing_dev = [ch for ch in dev_all if train_char_counts[ch] < 3]
    print(f"  Devanagari chars with <3 occurrences in clean train set ({len(rare_or_missing_dev)}): {rare_or_missing_dev[:35]}")

    print("\n=== 2. MINING ADDITIONAL SINGLE-LINE CROPS FROM EXISTING PDF CORPUS ===")
    MINED_DIR.mkdir(parents=True, exist_ok=True)
    existing_basenames = {Path(p).name for p in seen_tr_paths if p}

    raw_candidates = []
    corrupt_pdfs = []
    total_pages_scanned = 0

    for pdf_p in all_pdfs:
        try:
            pages = render_pdf_pages(pdf_p, dpi=180)
            total_pages_scanned += len(pages)
            for ptag, pgray in pages:
                raw_candidates.extend(extract_single_line_crops(pgray, ptag))
        except Exception as exc:
            corrupt_pdfs.append((str(pdf_p), str(exc)))

    print(f"  Scanned {len(all_pdfs)} PDFs ({total_pages_scanned} pages total); unreadable/corrupt PDFs={len(corrupt_pdfs)}")
    print(f"  Raw crisp single-line candidates before deduplication: {len(raw_candidates)}")

    # Keep visually distinct single-line crops (up to 40 for two clean contact sheets)
    distinct = []
    kept_thumbs = []
    for item in raw_candidates:
        t = item["thumb"]
        is_dup = False
        for kt in kept_thumbs:
            if kt.shape == t.shape and float(np.mean(np.abs(kt - t))) < 0.26:
                is_dup = True
                break
        if not is_dup:
            kept_thumbs.append(t)
            distinct.append(item)
        if len(distinct) >= 40:
            break

    manifest_rows = []
    for i, item in enumerate(distinct, 1):
        fname = f"corpus165_line_{i:02d}_{item['page']}.png"
        if fname in existing_basenames:
            fname = f"corpus165_new_{i:02d}_{item['page']}.png"
        fpath = MINED_DIR / fname
        cv2.imwrite(str(fpath), item["crop"])
        item["crop_name"] = fname
        manifest_rows.append({
            "rank": i,
            "crop_name": fname,
            "img_path": str(fpath),
            "page": item["page"],
            "H": item["H"],
            "W": item["W"],
            "aspect": item["aspect"],
            "sharpness": item["sharpness"],
            "manual_marathi_label": "",
        })

    if manifest_rows:
        pd.DataFrame(manifest_rows).to_csv(OUT_CAND_CSV, index=False, encoding="utf-8-sig")
        build_contact_sheet(distinct[:20], OUT_SHEET_1)
        build_contact_sheet(distinct[20:40], OUT_SHEET_2)
        print(f"  Saved {len(manifest_rows)} distinct single-line crops to {MINED_DIR}")
        print(f"  Saved labelling manifest to {OUT_CAND_CSV}")
        print(f"  Saved contact sheets: {OUT_SHEET_1.name} and {OUT_SHEET_2.name}")

    audit_summary = {
        "total_pdfs": len(all_pdfs),
        "total_pages_scanned": total_pages_scanned,
        "corrupt_pdfs": corrupt_pdfs,
        "train_v7_total": len(df_tr),
        "clean_marathi_train_count": len(clean_tr),
        "clean_marathi_val_count": len(clean_va),
        "unique_chars_in_clean_train": len(train_char_counts),
        "rare_or_missing_dev_chars": rare_or_missing_dev,
        "mined_candidates_saved": len(manifest_rows),
        "mined_dir": str(MINED_DIR),
        "manifest_csv": str(OUT_CAND_CSV),
        "contact_sheets": [str(OUT_SHEET_1), str(OUT_SHEET_2)],
    }
    OUT_AUDIT_JSON.write_text(json.dumps(audit_summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"  Saved audit summary to {OUT_AUDIT_JSON}")


if __name__ == "__main__":
    main()
