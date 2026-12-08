from pathlib import Path
import cv2
import numpy as np
import pandas as pd

ROOT = Path(r"C:\Satbara_OCR_Project")
CKPT_DIR = ROOT / "04_checkpoints"
RAW_DIR = ROOT / "01_raw_pdfs"
V7_CANDS = CKPT_DIR / "v7_candidates_to_label.csv"
OUT_CSV = CKPT_DIR / "v8_candidates_to_label.csv"
OUT_SHEET = CKPT_DIR / "v8_candidates.png"
CROPS_OUT = ROOT / "07_v8_candidate_crops"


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


def mine_diverse_lines(page_gray: np.ndarray, page_tag: str):
    h, w = page_gray.shape[:2]
    blur = cv2.GaussianBlur(page_gray, (3, 3), 0)
    thresh = cv2.adaptiveThreshold(
        blur, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, 31, 15
    )
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (max(16, w // 55), 2))
    dilated = cv2.dilate(thresh, kernel, iterations=1)
    contours, _ = cv2.findContours(dilated, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    items = []
    seen = []
    for cnt in contours:
        x, y, bw, bh = cv2.boundingRect(cnt)
        if bh < 18 or bh > 56 or bw < 45 or bw > int(w * 0.70):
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
                if inter / max(1.0, float(bw * bh)) > 0.40:
                    overlap = True
                    break
        if overlap:
            continue

        pad_y = max(4, int(bh * 0.22))
        pad_x = max(5, int(bw * 0.03))
        x1 = max(0, x - pad_x)
        y1 = max(0, y - pad_y)
        x2 = min(w, x + bw + pad_x)
        y2 = min(h, y + bh + pad_y)
        crop = page_gray[y1:y2, x1:x2]

        mean_v = float(crop.mean())
        std_v = float(crop.std())
        lap_v = float(cv2.Laplacian(crop, cv2.CV_64F).var())
        if mean_v < 110 or mean_v > 250 or std_v < 14.0 or lap_v < 55.0:
            continue

        # Thumbnail signature to avoid visually identical repeated banners
        thumb = cv2.resize(crop, (64, 16), interpolation=cv2.INTER_AREA).astype(np.float32)
        thumb = (thumb - thumb.mean()) / (thumb.std() + 1e-6)
        seen.append((x1, y1, x2, y2))
        items.append({
            "page": page_tag,
            "H": int(crop.shape[0]),
            "W": int(crop.shape[1]),
            "aspect": round(aspect, 2),
            "sharpness": round(lap_v, 1),
            "thumb": thumb,
            "crop": crop,
        })

    items.sort(key=lambda d: d["sharpness"], reverse=True)
    return items


def build_sheet(items, out_path: Path, cols: int = 2, cell_w: int = 720, cell_h: int = 108):
    rows_n = int(np.ceil(len(items) / float(cols)))
    canvas = np.full((rows_n * cell_h + 20, cols * cell_w + 20, 3), 245, dtype=np.uint8)
    for idx, item in enumerate(items):
        r = idx // cols
        c = idx % cols
        x0 = 10 + c * cell_w
        y0 = 10 + r * cell_h
        cv2.rectangle(canvas, (x0, y0), (x0 + cell_w - 6, y0 + cell_h - 6), (200, 200, 200), 1)
        hdr = f"#{idx+1:02d} {item['crop_name']} | {item['W']}x{item['H']} asp={item['aspect']} sharp={item['sharpness']}"
        cv2.putText(canvas, hdr, (x0 + 8, y0 + 18), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (30, 30, 30), 1)

        bgr = cv2.cvtColor(item["crop"], cv2.COLOR_GRAY2BGR)
        scale = min((cell_w - 20) / float(bgr.shape[1]), (cell_h - 32) / float(bgr.shape[0]))
        nw = max(1, int(round(bgr.shape[1] * scale)))
        nh = max(1, int(round(bgr.shape[0] * scale)))
        resized = cv2.resize(bgr, (nw, nh), interpolation=cv2.INTER_CUBIC)
        canvas[y0 + 26 : y0 + 26 + nh, x0 + 10 : x0 + 10 + nw] = resized

    out_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_path), canvas)


def main():
    CROPS_OUT.mkdir(parents=True, exist_ok=True)
    existing_names = set()
    if V7_CANDS.exists():
        v7_df = pd.read_csv(V7_CANDS, encoding="utf-8-sig").fillna("")
        for _, r in v7_df.iterrows():
            p = str(r.get("img_path", "")).strip()
            if p and Path(p).exists():
                existing_names.add(Path(p).name)

    sources = sorted(RAW_DIR.rglob("*.pdf")) + sorted(RAW_DIR.rglob("*.png")) + sorted(RAW_DIR.rglob("*.jpg"))
    raw_cands = []
    for src in sources:
        if src.suffix.lower() == ".pdf":
            pages = render_pdf_gray(src, dpi=220)
        else:
            img = cv2.imread(str(src), cv2.IMREAD_GRAYSCALE)
            pages = [(src.stem, img)] if img is not None else []
        for ptag, pgray in pages:
            raw_cands.extend(mine_diverse_lines(pgray, ptag))

    # Deduplicate visually similar crops so every candidate brings fresh text
    diverse = []
    kept_thumbs = []
    for item in raw_cands:
        t = item["thumb"]
        is_dup = False
        for kt in kept_thumbs:
            if kt.shape == t.shape:
                diff = float(np.mean(np.abs(kt - t)))
                if diff < 0.28:
                    is_dup = True
                    break
        if not is_dup:
            kept_thumbs.append(t)
            diverse.append(item)
        if len(diverse) >= 24:
            break

    manifest = []
    for idx, item in enumerate(diverse, start=1):
        fname = f"v8_cand_{idx:02d}_{item['page']}.png"
        fpath = CROPS_OUT / fname
        cv2.imwrite(str(fpath), item["crop"])
        item["crop_name"] = fname
        manifest.append({
            "rank": idx,
            "crop_name": fname,
            "img_path": str(fpath),
            "page": item["page"],
            "H": item["H"],
            "W": item["W"],
            "aspect": item["aspect"],
            "sharpness": item["sharpness"],
            "verified_marathi_label": "",
        })

    if manifest:
        pd.DataFrame(manifest).to_csv(OUT_CSV, index=False, encoding="utf-8-sig")
        build_sheet(diverse, OUT_SHEET)
        print(f"Saved {len(manifest)} non-duplicate v8 candidates to {OUT_CSV}")
        print(f"Saved v8 contact sheet to {OUT_SHEET}")
    else:
        print("No raw PDFs/images found under", RAW_DIR)


if __name__ == "__main__":
    main()
