import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from satbara_ocr_pipeline import SatbaraOCRInferencePipeline


def main():
    parser = argparse.ArgumentParser(description="Evaluate Best Satbara OCR Checkpoint on Unseen Document")
    parser.add_argument("--input", required=True, help="Path to unseen Satbara PDF or image")
    parser.add_argument(
        "--checkpoint",
        default=r"C:\Satbara_OCR_Project\04_checkpoints\crnn_satbara_step5_v7_best.pt",
        help="Path to best checkpoint (.pt)",
    )
    parser.add_argument(
        "--vocab",
        default=r"C:\Satbara_OCR_Project\04_checkpoints\vocab_v2.json",
        help="Path to vocabulary JSON",
    )
    parser.add_argument(
        "--output-json",
        default=r"C:\Satbara_OCR_Project\04_checkpoints\unseen_8_v7_output.json",
        help="Path to save OCR JSON",
    )
    parser.add_argument("--dpi", type=int, default=220, help="Render DPI for PDFs")
    args = parser.parse_args()

    ckpt_p = Path(args.checkpoint)
    if not ckpt_p.exists():
        ckpt_p = Path(r"C:\Satbara_OCR_Project\04_checkpoints\crnn_satbara_step5_best.pt")

    pipe = SatbaraOCRInferencePipeline(
        checkpoint_path=ckpt_p,
        vocab_path=Path(args.vocab),
    )
    result = pipe.run_on_file(Path(args.input), dpi=args.dpi)

    out_p = Path(args.output_json)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")

    total_lines = sum(p["num_segmented_lines"] for p in result["pages"])
    valid_q = sum(1 for p in result["pages"] for ln in p["lines"] if ln["quality_valid"])
    confs = [ln["confidence"] for p in result["pages"] for ln in p["lines"] if ln["text"]]
    avg_conf = round(sum(confs) / len(confs), 4) if confs else 0.0

    print(f"Checkpoint used : {ckpt_p.name} (meta={result.get('checkpoint_meta')})")
    print(f"Unseen file     : {args.input}")
    print(f"Pages / Lines   : {len(result['pages'])} page(s), {total_lines} lines ({valid_q} quality-valid), avg_conf={avg_conf}")
    print(f"Saved JSON to   : {out_p}")
    print("--- Extracted Marathi Text ---")
    print(result["extracted_text"])


if __name__ == "__main__":
    main()
