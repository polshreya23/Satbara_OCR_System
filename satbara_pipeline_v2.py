import argparse, json, re, sys, time, unicodedata
from pathlib import Path
import cv2, numpy as np, torch
sys.path.insert(0, r"C:\Satbara_OCR_Project")
from run_v7_finetune import SatbaraCRNN, prep_48_exp, ctc_decode
ROOT = Path(r"C:\Satbara_OCR_Project")
DEFAULT_CKPT = ROOT / "04_checkpoints/crnn_satbara_step5_v7_best.pt"
DEFAULT_VOCAB = ROOT / "04_checkpoints/vocab_v2.json"
DEFAULT_OUT = ROOT / "05_pipeline_v2_outputs"
def render_pdf(pdf_path, dpi=200):
    for name in ["fitz", "pypdfium2"]:
        try:
            if name == "fitz":
                import fitz
                doc = fitz.open(str(pdf_path))
                mat = fitz.Matrix(dpi / 72.0, dpi / 72.0)
                return [np.frombuffer(pg.get_pixmap(matrix=mat, colorspace=fitz.csGRAY).samples, dtype=np.uint8).reshape(pg.get_pixmap(matrix=mat, colorspace=fitz.csGRAY).height, pg.get_pixmap(matrix=mat, colorspace=fitz.csGRAY).width) for pg in doc], "pymupdf"
            import pypdfium2 as pdfium
            pdf = pdfium.PdfDocument(str(pdf_path))
            return [np.asarray(pdf[i].render(scale=dpi / 72.0).to_pil().convert("L"), dtype=np.uint8) for i in range(len(pdf))], "pdfium"
        except Exception:
            continue
    return [], "none"
def find_crops(stem):
    for fld in [ROOT / "02_crops_165pdfs_pool", ROOT / "02_gold_dataset/crops"]:
        if fld.exists():
            hits = sorted([q for q in fld.glob("*.png") if stem.lower() in q.stem.lower()])
            if hits: return hits
    return []
def seg_lines(gray):
    h, w = gray.shape[:2]
    if h < 16 or w < 16: return [(0, 0, w, h, gray)]
    _, bw = cv2.threshold(cv2.GaussianBlur(gray, (3, 3), 0), 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    closed = cv2.dilate(bw, cv2.getStructuringElement(cv2.MORPH_RECT, (max(15, w // 25), 2)), iterations=1)
    act = (closed > 0).sum(axis=1) >= max(3, int(0.04 * w))
    bands, st = [], None
    for y, val in enumerate(act):
        if val and st is None: st = y
        elif not val and st is not None:
            if y - st >= 12: bands.append((max(0, st - 3), min(h, y + 3)))
            st = None
    if st is not None and h - st >= 12: bands.append((max(0, st - 3), h))
    if not bands: return [(0, 0, w, h, gray)]
    mg = [bands[0]]
    for y0, y1 in bands[1:]:
        if y0 - mg[-1][1] <= 6: mg[-1] = (mg[-1][0], y1)
        else: mg.append((y0, y1))
    return [(i, 0, y0, w, y1, gray[y0:y1, :]) for i, (y0, y1) in enumerate(mg) if gray[y0:y1, :].size > 0]
def ftype_of(t):
    s = t.strip()
    if re.search(r"[/\-]\s*[क-हa-zA-Z0-9]+", s) and re.search(r"[0-9०-९]", s): return "survey_or_gat_no"
    if any(k in s for k in ["हे.आर", "चौ.मी", "हेक्टर", "आर", "क्षेत्र", "आकार"]): return "land_area"
    if any(k in s for k in ["गाव", "मौजे", "तालुका", "जिल्हा", "सजा"]): return "village_or_admin"
    if re.fullmatch(r"[0-9०-९./\s-]+", s) and len(s) >= 1: return "numeric_or_area"
    return "owner_or_general_text"
def norm_line(raw, conf, thr=0.65):
    txt = re.sub(r"\s+", " ", unicodedata.normalize("NFC", raw or "").strip())
    ft = ftype_of(txt); reasons = []
    if not txt: return {"text": "[UNVERIFIED]", "raw_text": raw, "field_type": ft, "confidence": round(conf, 4), "verified": False, "reasons": ["empty"]}
    if ft in ("survey_or_gat_no", "numeric_or_area", "land_area"):
        txt = re.sub(r"\s*/\s*", "/", txt); txt = re.sub(r"\s*-\s*", "-", txt)
    if conf < thr: reasons.append("low_conf")
    if "?" in txt: reasons.append("bad_char")
    if ft == "survey_or_gat_no" and not re.search(r"[0-9०-९]", txt): reasons.append("no_digit")
    ok = len(reasons) == 0
    return {"text": txt if ok else txt + " [UNVERIFIED]", "raw_text": raw, "field_type": ft, "confidence": round(conf, 4), "verified": ok, "reasons": reasons}
def pred_crop(m, gray, i2c, blank, dev, thr=0.65):
    ten = prep_48_exp(gray, pad_x=24, smart_interp=True, augment=False).unsqueeze(0).to(dev)
    with torch.no_grad():
        lg = m(ten); mp = lg.softmax(dim=-1).max(dim=-1).values[:, 0]; dec = ctc_decode(lg, i2c, blank=blank)[0]
    return norm_line(dec, float(mp.mean().item()) if mp.numel() > 0 else 0.0, thr)
def run_one(path, m, i2c, blank, dev, out_dir, thr=0.65):
    t0 = time.time(); pages = []; st = "ok"; err = ""
    try:
        if path.suffix.lower() == ".pdf":
            imgs, rdr = render_pdf(path)
            if imgs:
                for pi, pim in enumerate(imgs, 1):
                    lns = [{**pred_crop(m, c, i2c, blank, dev, thr), "line_index": li, "bbox": [x0, y0, x1, y1]} for li, x0, y0, x1, y1, c in seg_lines(pim)]
                    pages.append({"page_number": pi, "source_mode": "pdf_" + rdr, "lines": lns})
            else:
                fb = find_crops(path.stem)
                if fb:
                    lns = [{**pred_crop(m, cv2.imread(str(cp), cv2.IMREAD_GRAYSCALE), i2c, blank, dev, thr), "line_index": li, "crop_file": cp.name} for li, cp in enumerate(fb)]
                    pages.append({"page_number": 1, "source_mode": "crops_fallback", "lines": lns})
                else: st = "failed"; err = "no_renderer_or_crops"
        else:
            g = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
            if g is None: st = "failed"; err = "unreadable_image"
            else:
                lns = [{**pred_crop(m, c, i2c, blank, dev, thr), "line_index": li, "bbox": [x0, y0, x1, y1]} for li, x0, y0, x1, y1, c in seg_lines(g)]
                pages.append({"page_number": 1, "source_mode": "image", "lines": lns})
    except Exception as e: st = "failed"; err = str(e)
    all_l = [ln for pg in pages for ln in pg["lines"]]; vc = sum(1 for ln in all_l if ln.get("verified"))
    ac = round(sum(ln.get("confidence", 0.0) for ln in all_l) / max(1, len(all_l)), 4) if all_l else 0.0
    doc = {"document": path.name, "source_path": str(path), "status": st, "error": err, "elapsed_sec": round(time.time() - t0, 3), "total_lines": len(all_l), "verified_lines": vc, "unverified_lines": len(all_l) - vc, "mean_confidence": ac, "pages": pages}
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / (path.stem + ".json")).write_text(json.dumps(doc, ensure_ascii=False, indent=2), encoding="utf-8")
    tl = ["DOC " + path.name + " ST " + st + f" CONF {ac:.4f}"] + ([f"ERR {err}"] if err else []) + [f"L{ln['line_index']:03d} c={ln['confidence']:.2f} [{ln['field_type']}] " + ln["text"] for pg in pages for ln in pg["lines"]]
    (out_dir / (path.stem + ".txt")).write_text("\n".join(tl) + "\n", encoding="utf-8")
    return doc
def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--input", required=True); ap.add_argument("--out-dir", default=str(DEFAULT_OUT))
    ap.add_argument("--checkpoint", default=str(DEFAULT_CKPT)); ap.add_argument("--vocab", default=str(DEFAULT_VOCAB)); ap.add_argument("--conf-threshold", type=float, default=0.65)
    args = ap.parse_args(); dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    v = json.loads(Path(args.vocab).read_text(encoding="utf-8")); i2c = {int(k): str(val) for k, val in v["idx_to_char"].items()}
    blank = int(v.get("blank_idx", 0)); n_cls = int(v.get("num_classes") or max(i2c.keys()) + 1)
    ck = torch.load(args.checkpoint, map_location=dev); m = SatbaraCRNN(n_cls).to(dev)
    m.load_state_dict(ck["model_state"] if isinstance(ck, dict) and "model_state" in ck else ck, strict=True); m.eval()
    inp = Path(args.input); out_dir = Path(args.out_dir)
    tgs = sorted([p for p in inp.rglob("*") if p.suffix.lower() in {".pdf", ".png", ".jpg", ".jpeg", ".tif", ".tiff"}]) if inp.is_dir() else ([inp] if inp.exists() else [])
    if not tgs: print("No valid inputs at", inp); sys.exit(1)
    sm = []
    for i, tp in enumerate(tgs, 1):
        r = run_one(tp, m, i2c, blank, dev, out_dir, args.conf_threshold)
        sm.append({k: r[k] for k in ["document","status","error","elapsed_sec","total_lines","verified_lines","unverified_lines","mean_confidence"]})
        if i % 30 == 0 or i == len(tgs): print(f"Done {i}/{len(tgs)}: {tp.name} st={r['status']} conf={r['mean_confidence']:.4f}")
    (out_dir / "batch_summary.json").write_text(json.dumps(sm, ensure_ascii=False, indent=2), encoding="utf-8")
    ok = sum(1 for x in sm if x["status"] == "ok"); tl = sum(x["total_lines"] for x in sm); vl = sum(x["verified_lines"] for x in sm)
    print(f"BATCH total={len(sm)} ok={ok} fail={len(sm)-ok} lines={tl} ver={vl}/{max(1,tl)} mean_conf={sum(x['mean_confidence'] for x in sm)/max(1,len(sm)):.4f}")
if __name__ == "__main__": main()
