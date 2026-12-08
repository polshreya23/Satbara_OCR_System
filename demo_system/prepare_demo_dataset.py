import argparse, csv, hashlib, json, sys
from pathlib import Path
import pandas as pd

ROOT = Path(r"C:\Satbara_OCR_Project")
DEMO_DIR = ROOT / "demo_system"
REF_CSV = DEMO_DIR / "demo_reference.csv"
CACHE_DIR = DEMO_DIR / "_live_ocr_cache"
COLS = ["document_id", "pdf_filename", "pdf_sha256", "page_number", "line_id", "field_type", "raw_ocr_text", "verified_text", "confidence", "verification_status"]

if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()

def ensure_ref_csv(csv_path: Path = REF_CSV) -> pd.DataFrame:
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    if csv_path.exists():
        df = pd.read_csv(csv_path, encoding="utf-8-sig", dtype={"document_id": str, "pdf_filename": str, "pdf_sha256": str, "line_id": str, "field_type": str, "raw_ocr_text": str, "verified_text": str, "verification_status": str})
        for c in COLS:
            if c not in df.columns:
                df[c] = ""
        return df[COLS].fillna("")
    df = pd.DataFrame(columns=COLS)
    df.to_csv(csv_path, index=False, encoding="utf-8-sig")
    return df

print("PREP_MODULE_PART1_OK")

def load_or_run_ocr_json(pdf_path: Path, cache_dir: Path = CACHE_DIR, conf_threshold: float = 0.65) -> dict:
    existing_json = ROOT / "05_pipeline_v2_outputs" / f"{pdf_path.stem}.json"
    cached_json = cache_dir / f"{pdf_path.stem}.json"
    if cached_json.exists():
        return json.loads(cached_json.read_text(encoding="utf-8"))
    if existing_json.exists():
        return json.loads(existing_json.read_text(encoding="utf-8"))
    cache_dir.mkdir(parents=True, exist_ok=True)
    import satbara_pipeline_v2 as pipe
    for fn_name in ["run_pipeline", "process_path", "process_pdf", "main"]:
        if hasattr(pipe, fn_name):
            fn = getattr(pipe, fn_name)
            try:
                fn(str(pdf_path), str(cache_dir), conf_threshold)
                if cached_json.exists():
                    return json.loads(cached_json.read_text(encoding="utf-8"))
            except TypeError:
                pass
    raise RuntimeError(f"Could not invoke satbara_pipeline_v2 automatically for {pdf_path}; run satbara_pipeline_v2.py --input {pdf_path} --out-dir {cache_dir} --conf-threshold {conf_threshold}")

def register_pdf(pdf_path: Path, doc_id: str = "", conf_threshold: float = 0.65) -> int:
    pdf_path = pdf_path.resolve()
    digest = sha256_file(pdf_path)
    df = ensure_ref_csv()
    if not df.empty and (df["pdf_sha256"] == digest).any():
        return 0
    data = load_or_run_ocr_json(pdf_path, CACHE_DIR, conf_threshold)
    stem_id = doc_id.strip() or pdf_path.stem
    new_rows = []
    for pg in data.get("pages", []):
        pnum = int(pg.get("page_number", 1))
        for idx, ln in enumerate(pg.get("lines", [])):
            new_rows.append({
                "document_id": stem_id,
                "pdf_filename": pdf_path.name,
                "pdf_sha256": digest,
                "page_number": pnum,
                "line_id": str(ln.get("line_index", idx)),
                "field_type": str(ln.get("field_type", "unknown")),
                "raw_ocr_text": str(ln.get("text", "")),
                "verified_text": "",
                "confidence": float(ln.get("confidence", 0.0)),
                "verification_status": "UNVERIFIED_PENDING_HUMAN_REVIEW",
            })
    if new_rows:
        out_df = pd.concat([df, pd.DataFrame(new_rows, columns=COLS)], ignore_index=True)
        out_df.to_csv(REF_CSV, index=False, encoding="utf-8-sig")
    return len(new_rows)

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--pdf", nargs="*", default=[])
    ap.add_argument("--doc-id", default="")
    ap.add_argument("--conf-threshold", type=float, default=0.65)
    args = ap.parse_args()
    ensure_ref_csv()
    added = 0
    for item in args.pdf:
        added += register_pdf(Path(item), args.doc_id if len(args.pdf) == 1 else "", args.conf_threshold)
    print("REF_CSV_READY:", REF_CSV, "ADDED_ROWS:", added)
