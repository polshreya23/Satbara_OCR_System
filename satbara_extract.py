import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from satbara_ocr_pipeline import SatbaraOCRInferencePipeline


def main():
    parser = argparse.ArgumentParser(description="Simple Satbara OCR Runner (PDF or Image -> Marathi Text)")
    parser.add_argument("file_path", help="Path to Satbara PDF or image file")
    parser.add_argument(
        "--checkpoint",
        default=r"C:\Satbara_OCR_Project\04_checkpoints\crnn_satbara_step5_v7_best.pt",
        help="Path to best model checkpoint",
    )
    parser.add_argument(
        "--vocab",
        default=r"C:\Satbara_OCR_Project\04_checkpoints\vocab_v2.json",
        help="Path to vocabulary JSON",
    )
    parser.add_argument(
        "--out-dir",
        default=r"C:\Satbara_OCR_Project\04_checkpoints\ocr_exports",
        help="Directory to save extracted .txt and .json outputs",
    )
    parser.add_argument("--dpi", type=int, default=220, help="DPI when rendering PDF pages")
    args = parser.parse_args()

    in_path = Path(args.file_path)
    if not in_path.exists():
        raise FileNotFoundError(f"Input file not found: {in_path}")

    ckpt_path = Path(args.checkpoint)
    if not ckpt_path.exists():
        ckpt_path = Path(r"C:\Satbara_OCR_Project\04_checkpoints\crnn_satbara_step5_best.pt")

    pipe = SatbaraOCRInferencePipeline(
        checkpoint_path=ckpt_path,
        vocab_path=Path(args.vocab),
    )
    result = pipe.run_on_file(in_path, dpi=args.dpi)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = in_path.stem
    json_out = out_dir / f"{stem}_ocr.json"
    txt_out = out_dir / f"{stem}_marathi.txt"

    json_out.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")

    report_lines = []
    for pg in result.get("pages", []):
        report_lines.append(f"=== {pg.get('page', 'page')} ===")
        for ln in pg.get("lines", []):
            txt = (ln.get("text") or "").strip()
            if txt:
                report_lines.append(f"[Line {ln.get('line_id')} | conf={ln.get('confidence', 0.0):.4f}] {txt}")

    txt_out.write_text("\n".join(report_lines) + "\n", encoding="utf-8")
    print(f"Saved text : {txt_out}")
    print(f"Saved JSON : {json_out}")
    print("\n--- Extracted Marathi Text ---")
    print(result["extracted_text"])


if __name__ == "__main__":
    main()
