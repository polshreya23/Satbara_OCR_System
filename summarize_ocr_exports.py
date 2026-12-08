import argparse
import json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description="Summarize all exported Satbara OCR JSON/TXT files")
    parser.add_argument(
        "--exports-dir",
        default=r"C:\Satbara_OCR_Project\04_checkpoints\ocr_exports",
        help="Folder containing exported *_ocr.json and *_marathi.txt files",
    )
    args = parser.parse_args()

    exp_dir = Path(args.exports_dir)
    json_files = sorted(exp_dir.glob("*_ocr.json")) if exp_dir.exists() else []
    if not json_files:
        print(f"No *_ocr.json files found in {exp_dir}")
        return

    print(f"Found {len(json_files)} exported OCR run(s) in {exp_dir}:")
    for jf in json_files:
        data = json.loads(jf.read_text(encoding="utf-8"))
        pages_n = len(data.get("pages", []))
        lines = [ln for pg in data.get("pages", []) for ln in pg.get("lines", [])]
        non_empty = [ln for ln in lines if (ln.get("text") or "").strip()]
        confs = [float(ln.get("confidence", 0.0)) for ln in non_empty]
        avg_conf = round(sum(confs) / len(confs), 4) if confs else 0.0
        ckpt_name = Path(data.get("checkpoint", "")).name
        print(
            f"  - {jf.name}: ckpt={ckpt_name} | pages={pages_n} | lines={len(lines)} "
            f"(non_empty={len(non_empty)}) | avg_conf={avg_conf}"
        )


if __name__ == "__main__":
    main()
