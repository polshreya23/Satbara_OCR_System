import json
from pathlib import Path
import cv2
import numpy as np
import pandas as pd

ROOT = Path(r"C:\Satbara_OCR_Project")
CKPT_DIR = ROOT / "04_checkpoints"
RAW_DIR = ROOT / "01_raw_pdfs"
OCR_JSON = CKPT_DIR / "ocr_test_output.json"
OUT_CSV = CKPT_DIR / "v7_candidates_to_label.csv"
OUT_SHEET = CKPT_DIR / "v7_candidates.png"
CROPS_OUT = ROOT / "06_v7_candidate_crops"


def render_pdf_gray(pdf_path: Path, dpi: int = 240):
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


def extract_clean_single_line_crops(page_gray: np.ndarray, page_tag: str):
    h, w = page_gray.shape[:2]
    blur = cv2.GaussianBlur(page_gray, (3, 3), 0)
    thresh = cv2.adaptiveThreshold(
        blur, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, 31, 15
    )
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (max(20, w // 48), 2))
    dilated = cv2.dilate(thresh, kernel, iterations=1)
    contours, _ = cv2.findContours(dilated, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    candidates = []
    seen_boxes = []
    for cnt in contours:
        x, y, bw, bh = cv2.boundingRect(cnt)
        # Strict single-line filters: avoid tiny noise & tall multi-line table cells
        if bh < 20 or bh > 58 or bw < 55 or bw > int(w * 0.72):
            continue
        aspect = bw / float(bh)
        if aspect < 1.8 or aspect > 12.5:
            continue

        # Skip overlapping boxes
        overlap = False
        for sx1, sy1, sx2, sy2 in seen_boxes:
            ix1, iy1 = max(x, sx1), max(y, sy1)
            ix2, iy2 = min(x + bw, sx2), min(y + bh, sy2)
            if ix2 > ix1 and iy2 > iy1:
                inter = (ix2 - ix1) * (iy2 - iy1)
                area = bw * bh
                if inter / max(1.0, float(area)) > 0.45:
                    overlap = True
                    break
        if overlap:
            continue

        pad_y = max(4, int(bh * 0.22))
        pad_x = max(6, int(bw * 0.03))
        x1 = max(0, x - pad_x)
        y1 = max(0, y - pad_y)
        x2 = min(w, x + bw + pad_x)
        y2 = min(h, y + bh + pad_y)
        crop = page_gray[y1:y2, x1:x2]

        mean_val = float(crop.mean())
        std_val = float(crop.std())
        lap_var = float(cv2.Laplacian(crop, cv2.CV_64F).var())
        # Filter out faint watermarks, blank regions, or blurry crops
        if mean_val < 110 or mean_val > 250 or std_val < 14.0 or lap_var < 60.0:
            continue

        seen_boxes.append((x1, y1, x2, y2))
        candidates.append({
            "page": page_tag,
            "bbox": [int(x1), int(y1), int(x2), int(y2)],
            "H": int(crop.shape[0]),
            "W": int(crop.shape[1]),
            "aspect": round(crop.shape[1] / float(crop.shape[0]), 2),
            "sharpness": round(lap_var, 1),
            "std": round(std_val, 1),
            "crop": crop,
        })

    # Rank crisp single-line candidates
    candidates.sort(key=lambda item: (item["sharpness"] * min(item["aspect"], 8.0)), reverse=True)
    return candidates


def build_contact_sheet(items, out_path: Path, cols: int = 2, cell_w: int = 720, cell_h: int = 110):
    rows_n = int(np.ceil(len(items) / float(cols)))
    canvas = np.full((rows_n * cell_h + 20, cols * cell_w + 20, 3), 245, dtype=np.uint8)
    for idx, item in enumerate(items):
        r = idx // cols
        c = idx % cols
        x0 = 10 + c * cell_w
        y0 = 10 + r * cell_h
        cv2.rectangle(canvas, (x0, y0), (x0 + cell_w - 6, y0 + cell_h - 6), (200, 200, 200), 1)
        header = f"#{idx+1:02d} {item['crop_name']} | {item['W']}x{item['H']} asp={item['aspect']} sharp={item['sharpness']}"
        cv2.putText(canvas, header, (x0 + 8, y0 + 18), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (30, 30, 30), 1)

        crop_bgr = cv2.cvtColor(item["crop"], cv2.COLOR_GRAY2BGR)
        max_cw = cell_w - 20
        max_ch = cell_h - 32
        scale = min(max_cw / float(crop_bgr.shape[1]), max_ch / float(crop_bgr.shape[0]))
        nw = max(1, int(round(crop_bgr.shape[1] * scale)))
        nh = max(1, int(round(crop_bgr.shape[0] * scale)))
        resized = cv2.resize(crop_bgr, (nw, nh), interpolation=cv2.INTER_CUBIC)
        canvas[y0 + 26 : y0 + 26 + nh, x0 + 10 : x0 + 10 + nw] = resized

    out_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_path), canvas)


def main():
    if OCR_JSON.exists():
        data = json.loads(OCR_JSON.read_text(encoding="utf-8"))
        total_lines = sum(p.get("num_segmented_lines", 0) for p in data.get("pages", []))
        non_empty = [ln for p in data.get("pages", []) for ln in p.get("lines", []) if ln.get("text")]
        print(f"Audited {OCR_JSON.name}: total_lines={total_lines}, non_empty_preds={len(non_empty)}")

    CROPS_OUT.mkdir(parents=True, exist_ok=True)
    all_cands = []
    sources = sorted(RAW_DIR.rglob("*.pdf")) + sorted(RAW_DIR.rglob("*.png")) + sorted(RAW_DIR.rglob("*.jpg"))
    for src in sources[:8]:
        if src.suffix.lower() == ".pdf":
            pages = render_pdf_gray(src, dpi=220)
        else:
            img = cv2.imread(str(src), cv2.IMREAD_GRAYSCALE)
            pages = [(src.stem, img)] if img is not None else []
        for ptag, pgray in pages:
            all_cands.extend(extract_clean_single_line_crops(pgray, ptag))

    all_cands.sort(key=lambda x: x["sharpness"], reverse=True)
    selected = all_cands[:20]
    manifest_rows = []
    for i, item in enumerate(selected, start=1):
        fname = f"v7_cand_{i:02d}_{item['page']}.png"
        fpath = CROPS_OUT / fname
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
            "verified_marathi_label": "",
        })

    if manifest_rows:
        pd.DataFrame(manifest_rows).to_csv(OUT_CSV, index=False, encoding="utf-8-sig")
        build_contact_sheet(selected, OUT_SHEET)
        print(f"Saved {len(manifest_rows)} clean single-line candidates to {OUT_CSV}")
        print(f"Saved contact sheet to {OUT_SHEET}")
    else:
        print("No raw PDFs/images found under", RAW_DIR)


if __name__ == "__main__":
    main()
