import argparse
import json
import re
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

ROOT = Path(r"C:\Satbara_OCR_Project")
CKPT_DIR = ROOT / "04_checkpoints"
V7_CKPT = CKPT_DIR / "crnn_satbara_step5_v7_best.pt"
VOCAB_PATH = CKPT_DIR / "vocab_v2.json"
TRAIN_V8_CSV = CKPT_DIR / "train_crops_v8.csv"

TARGET_CROPS_DIR = ROOT / "09_v8_targeted_crops"
MANIFEST_CSV = CKPT_DIR / "v8_targeted_to_label.csv"
SHEET_1 = CKPT_DIR / "v8_targeted_sheet_1.png"
SHEET_2 = CKPT_DIR / "v8_targeted_sheet_2.png"
SUMMARY_JSON = CKPT_DIR / "extracted_summaries.json"

MARATHI_DIGITS = set("०१२३४५६७८९")
AREA_HINTS = ["क्षेत्र", "हे.आर", "चौ.मी", "आकारणी", "लागवड", "अढसाळी", "ऊस", "कापूस", "हंगाम", "निर्भेळ", "हेक्टर", "आर"]
GAT_HINTS = ["गट", "क्रमांक", "उपविभाग", "भूमापन", "खाता", "सर्वे", "७/१२", "८अ"]
OWNER_HINTS = ["पाटील", "शिंदे", "देशमुख", "जाधव", "राव", "बाई", "भोगवटादार", "नाव", "कुळ", "अधिकार", "तळोकार"]
PLACE_HINTS = ["इजोरा", "वाशी", "धाराशिव", "घाराशिव", "गेवराई", "आंधृड", "अजमपूर", "अमरावती", "दर्यापुर", "जिल्हा", "तालुका", "गाव"]


def render_pages(pdf_path: Path, dpi: int = 200):
    try:
        import pymupdf as fitz_mod
    except ImportError:
        import fitz as fitz_mod

    doc = fitz_mod.open(str(pdf_path))
    mat = fitz_mod.Matrix(dpi / 72.0, dpi / 72.0)
    pages = []
    for idx, page in enumerate(doc, start=1):
        pix = page.get_pixmap(matrix=mat, colorspace=fitz_mod.csGRAY)
        arr = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width)
        pages.append((f"{pdf_path.stem}_p{idx}", arr))
    return pages


def mine_line_candidates(gray: np.ndarray, page_tag: str, min_aspect: float = 1.2, max_aspect: float = 13.0):
    h, w = gray.shape[:2]
    if h < 120 or w < 120:
        return []

    blur = cv2.GaussianBlur(gray, (3, 3), 0)
    bw = cv2.adaptiveThreshold(
        blur, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, 31, 15
    )

    vk = cv2.getStructuringElement(cv2.MORPH_RECT, (1, max(18, int(h * 0.035))))
    hk = cv2.getStructuringElement(cv2.MORPH_RECT, (max(18, int(w * 0.035)), 1))
    grid = cv2.add(
        cv2.morphologyEx(bw, cv2.MORPH_OPEN, vk),
        cv2.morphologyEx(bw, cv2.MORPH_OPEN, hk),
    )
    clean = cv2.subtract(bw, grid)

    lk = cv2.getStructuringElement(cv2.MORPH_RECT, (max(10, w // 90), 2))
    dil = cv2.dilate(clean, lk, iterations=1)
    contours, _ = cv2.findContours(dil, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    candidates = []
    boxes = []
    for cnt in contours:
        x, y, cw, ch = cv2.boundingRect(cnt)
        if ch < 15 or ch > 45 or cw < 32 or cw > int(w * 0.55):
            continue
        aspect = cw / float(ch)
        if aspect < min_aspect or aspect > max_aspect:
            continue

        overlap = False
        for x1s, y1s, x2s, y2s in boxes:
            ix1, iy1 = max(x, x1s), max(y, y1s)
            ix2, iy2 = min(x + cw, x2s), min(y + ch, y2s)
            if ix2 > ix1 and iy2 > iy1:
                inter = (ix2 - ix1) * (iy2 - iy1)
                if inter / max(1.0, float(cw * ch)) > 0.30:
                    overlap = True
                    break
        if overlap:
            continue

        px = max(4, int(cw * 0.02))
        py = max(3, int(ch * 0.15))
        x1, y1 = max(0, x - px), max(0, y - py)
        x2, y2 = min(w, x + cw + px), min(h, y + ch + py)
        crop = gray[y1:y2, x1:x2]

        mean_val = float(crop.mean())
        std_val = float(crop.std())
        sharp = float(cv2.Laplacian(crop, cv2.CV_64F).var())

        if mean_val < 160.0 or mean_val > 248.0 or std_val < 18.0 or sharp < 105.0:
            continue

        norm_small = cv2.resize(crop, (64, 16), interpolation=cv2.INTER_AREA).astype(np.float32)
        norm_small = (norm_small - norm_small.mean()) / (norm_small.std() + 1e-6)
        boxes.append((x1, y1, x2, y2))

        candidates.append({
            "page": page_tag,
            "W": int(crop.shape[1]),
            "H": int(crop.shape[0]),
            "sharpness": round(sharp, 1),
            "mean_gray": round(mean_val, 1),
            "y_pos": int(y1),
            "norm_small": norm_small,
            "crop": crop,
        })

    # Prefer lower-half table cells (often area/crop/numeric columns) mixed with sharp lines
    candidates.sort(key=lambda item: (item["y_pos"] > int(h * 0.45), item["sharpness"]), reverse=True)
    return candidates


def make_contact_sheet(items, out_png: Path, prefix: str, cols: int = 2, cell_w: int = 740, cell_h: int = 104):
    if not items:
        return
    rows = int(np.ceil(len(items) / float(cols)))
    sheet = np.full((rows * cell_h + 20, cols * cell_w + 20, 3), 245, dtype=np.uint8)
    for idx, item in enumerate(items):
        r = idx // cols
        c = idx % cols
        x0 = 10 + c * cell_w
        y0 = 10 + r * cell_h
        cv2.rectangle(sheet, (x0, y0), (x0 + cell_w - 6, y0 + cell_h - 6), (200, 200, 200), 1)
        label = f"{prefix}{idx+1:02d} {item['crop_name']} | {item['W']}x{item['H']} sharp={item['sharpness']}"
        cv2.putText(sheet, label, (x0 + 8, y0 + 17), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (25, 25, 25), 1)
        bgr = cv2.cvtColor(item["crop"], cv2.COLOR_GRAY2BGR)
        scale = min((cell_w - 20) / float(bgr.shape[1]), (cell_h - 30) / float(bgr.shape[0]))
        nw = max(1, int(round(bgr.shape[1] * scale)))
        nh = max(1, int(round(bgr.shape[0] * scale)))
        resized = cv2.resize(bgr, (nw, nh), interpolation=cv2.INTER_CUBIC)
        sheet[y0 + 25 : y0 + 25 + nh, x0 + 10 : x0 + 10 + nw] = resized
    out_png.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_png), sheet)


def cmd_mine(start_pdf: int = 0, max_pdfs: int = 80, max_crops: int = 32, append_manifest: bool = False):
    all_pdfs = sorted(ROOT.rglob("*.pdf"))
    existing_paths = set()
    if TRAIN_V8_CSV.exists():
        df_v8 = pd.read_csv(TRAIN_V8_CSV, encoding="utf-8-sig").fillna("")
        if len(df_v8.columns) >= 1:
            for p in df_v8[df_v8.columns[0]]:
                s = str(p).strip()
                if s and Path(s).exists():
                    existing_paths.add(str(Path(s).resolve()))

    existing_manifest = pd.DataFrame()
    if append_manifest and MANIFEST_CSV.exists():
        existing_manifest = pd.read_csv(MANIFEST_CSV, encoding="utf-8-sig").fillna("")
        for p in existing_manifest.get("img_path", []):
            s = str(p).strip()
            if s:
                existing_paths.add(str(Path(s).resolve()))

    TARGET_CROPS_DIR.mkdir(parents=True, exist_ok=True)
    pool = []
    subset = all_pdfs[start_pdf : start_pdf + max_pdfs]
    for pdf_file in subset:
        try:
            for ptag, pgray in render_pages(pdf_file, dpi=200):
                pool.extend(mine_line_candidates(pgray, ptag))
        except Exception:
            continue

    selected = []
    seen_thumbs = []
    for item in pool:
        t = item["norm_small"]
        if any(st.shape == t.shape and float(np.mean(np.abs(st - t))) < 0.25 for st in seen_thumbs):
            continue
        seen_thumbs.append(t)
        selected.append(item)
        if len(selected) >= max_crops:
            break

    start_id = int(existing_manifest["id"].max()) + 1 if (not existing_manifest.empty and "id" in existing_manifest.columns) else 1
    records = []
    for offset, item in enumerate(selected):
        rec_id = start_id + offset
        fname = f"targeted_{rec_id:02d}_{item['page']}.png"
        fpath = TARGET_CROPS_DIR / fname
        if str(fpath.resolve()) in existing_paths:
            continue
        cv2.imwrite(str(fpath), item["crop"])
        item["crop_name"] = fname
        records.append({
            "id": rec_id,
            "crop_name": fname,
            "img_path": str(fpath),
            "page": item["page"],
            "W": item["W"],
            "H": item["H"],
            "sharpness": item["sharpness"],
            "suggested_focus": "area/digits/gat/owner (verify visually)",
            "manual_marathi_label": "",
        })

    if records:
        df_new = pd.DataFrame(records)
        df_out = pd.concat([existing_manifest, df_new], ignore_index=True) if append_manifest and not existing_manifest.empty else df_new
        df_out.to_csv(MANIFEST_CSV, index=False, encoding="utf-8-sig")
        half = max(1, len(selected) // 2)
        make_contact_sheet(selected[:half], SHEET_1, "S1_")
        make_contact_sheet(selected[half:], SHEET_2, "S2_")

    print(f"Scanned PDFs slice: {start_pdf}..{start_pdf + len(subset)} (total PDFs={len(all_pdfs)})")
    print(f"Saved {len(records)} new clean single-line crops -> {TARGET_CROPS_DIR}")
    print(f"Manifest CSV -> {MANIFEST_CSV}")
    print(f"Contact sheets -> {SHEET_1.name}, {SHEET_2.name}")


def classify_line_role(text: str):
    t = text.strip()
    if any(k in t for k in AREA_HINTS) or re.search(r"\b\d+\.\d+\b", t):
        return "area_or_crop"
    if any(k in t for k in GAT_HINTS) or re.search(r"\d+\s*/\s*\S+", t):
        return "survey_or_gat"
    if any(k in t for k in OWNER_HINTS):
        return "owner_or_tenure"
    if any(k in t for k in PLACE_HINTS):
        return "location_header"
    return "other_or_header"


def is_line_uncertain(txt: str, conf: float) -> bool:
    s = txt.strip()
    if not s or conf < 0.65:
        return True
    if len(s) <= 3 and not any(k in s for k in PLACE_HINTS):
        return True
    if s.count("ा") > 4 or s.count("े") > 4 or s.count("ी") > 4:
        return True
    return False


def _resolve_pdfs(pdf_names):
    targets = []
    for name in pdf_names:
        p = Path(name)
        if not p.exists():
            matches = list(ROOT.rglob(name))
            if matches:
                p = matches[0]
        if p.exists():
            targets.append(p)
        else:
            print(f"[WARN] PDF not found: {name}")
    return targets


def cmd_extract(pdf_names):
    sys.path.insert(0, str(ROOT))
    import satbara_ocr_pipeline as pipe_mod

    pipe = pipe_mod.SatbaraOCRInferencePipeline(V7_CKPT, VOCAB_PATH)
    for pdf_path in _resolve_pdfs(pdf_names):
        res = pipe.run_on_file(pdf_path)
        print(f"\n================ {pdf_path.name} ================")
        for pg in res.get("pages", []):
            print(f"--- {pg.get('page', 'page')} ---")
            for line in pg.get("lines", []):
                txt = str(line.get("text", "")).strip()
                conf = float(line.get("confidence", 0.0))
                role = classify_line_role(txt)
                prefix = "[UNVERIFIED] " if is_line_uncertain(txt, conf) else "[VERIFIED_CANDIDATE] "
                print(f"{prefix}[{role}] {txt} (conf={conf:.2f})")


def cmd_summarize(pdf_names, write_json: bool = False):
    sys.path.insert(0, str(ROOT))
    import satbara_ocr_pipeline as pipe_mod

    pipe = pipe_mod.SatbaraOCRInferencePipeline(V7_CKPT, VOCAB_PATH)
    saved_payload = json.loads(SUMMARY_JSON.read_text(encoding="utf-8")) if (write_json and SUMMARY_JSON.exists()) else {}

    for pdf_path in _resolve_pdfs(pdf_names):
        res = pipe.run_on_file(pdf_path)
        buckets = {
            "location_header": [],
            "survey_or_gat": [],
            "owner_or_tenure": [],
            "area_or_crop": [],
        }
        seen_texts = {k: set() for k in buckets}
        structured_records = []

        for pg in res.get("pages", []):
            pg_name = pg.get("page", "page")
            for line in pg.get("lines", []):
                txt = str(line.get("text", "")).strip()
                conf = float(line.get("confidence", 0.0))
                role = classify_line_role(txt)
                uncertain = is_line_uncertain(txt, conf)
                tag = "[UNVERIFIED] " if uncertain else "[VERIFIED_CANDIDATE] "
                if role in buckets and txt and txt not in seen_texts[role]:
                    seen_texts[role].add(txt)
                    buckets[role].append(f"{tag}{txt} (conf={conf:.2f})")
                if role in buckets and txt:
                    structured_records.append({
                        "page": pg_name,
                        "field": role,
                        "text": txt,
                        "confidence": round(conf, 2),
                        "verified": not uncertain,
                    })

        print(f"\n================ SUMMARY: {pdf_path.name} ================")
        for role, items in buckets.items():
            print(f"[{role}]")
            if not items:
                print("  [UNVERIFIED] None detected reliably")
            else:
                for it in items[:8]:
                    print(f"  {it}")

        if write_json:
            saved_payload[pdf_path.name] = {
                "checkpoint": V7_CKPT.name,
                "fields": structured_records,
            }

    if write_json:
        SUMMARY_JSON.write_text(json.dumps(saved_payload, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"\nSaved structured summaries -> {SUMMARY_JSON}")


def cmd_merge_check():
    if not MANIFEST_CSV.exists():
        print(f"Manifest not found: {MANIFEST_CSV}")
        return
    df = pd.read_csv(MANIFEST_CSV, encoding="utf-8-sig").fillna("")
    labeled = df[df["manual_marathi_label"].astype(str).str.strip() != ""]
    mar_digit_rows = sum(any(ch in MARATHI_DIGITS for ch in str(s)) for s in labeled["manual_marathi_label"])
    print(f"Total manifest rows: {len(df)} | Manually labeled: {len(labeled)} | With Marathi digits (०-९): {mar_digit_rows}")
    for _, r in labeled.iterrows():
        print(f"  {r['crop_name']} -> {r['manual_marathi_label']}")


def main():
    parser = argparse.ArgumentParser(description="Targeted crop miner & [UNVERIFIED]-gated Satbara extractor")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_mine = sub.add_parser("mine", help="Mine clean single-line crops from existing PDFs")
    p_mine.add_argument("--start-pdf", type=int, default=0)
    p_mine.add_argument("--max-pdfs", type=int, default=80)
    p_mine.add_argument("--max-crops", type=int, default=32)
    p_mine.add_argument("--append", action="store_true", help="Append new crops to existing v8_targeted_to_label.csv")

    p_ext = sub.add_parser("extract", help="Run v7 inference with [UNVERIFIED] gating on target PDFs")
    p_ext.add_argument("pdfs", nargs="+", help="PDF filenames or paths (e.g. 8.pdf 9.pdf)")

    p_sum = sub.add_parser("summarize", help="Group extracted fields per PDF with [UNVERIFIED] gating")
    p_sum.add_argument("pdfs", nargs="+", help="PDF filenames or paths (e.g. 8.pdf 9.pdf)")
    p_sum.add_argument("--save-json", action="store_true", help="Save structured summary JSON")

    sub.add_parser("merge-check", help="Inspect manually labeled rows in v8_targeted_to_label.csv")

    args = parser.parse_args()
    if args.cmd == "mine":
        cmd_mine(args.start_pdf, args.max_pdfs, args.max_crops, args.append)
    elif args.cmd == "extract":
        cmd_extract(args.pdfs)
    elif args.cmd == "summarize":
        cmd_summarize(args.pdfs, args.save_json)
    elif args.cmd == "merge-check":
        cmd_merge_check()


if __name__ == "__main__":
    main()