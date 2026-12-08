import argparse
import json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description="Export readable Marathi text & summary from Satbara OCR JSON")
    parser.add_argument("--json-in", required=True, help="Path to OCR result JSON")
    parser.add_argument("--txt-out", required=True, help="Path to write extracted Marathi .txt")
    args = parser.parse_args()

    data = json.loads(Path(args.json_in).read_text(encoding="utf-8"))
    out_txt = Path(args.txt_out)
    out_txt.parent.mkdir(parents=True, exist_ok=True)

    lines_for_file = []
    for pg in data.get("pages", []):
        lines_for_file.append(f"=== {pg.get('page', 'page')} ===")
        for ln in pg.get("lines", []):
            txt = (ln.get("text") or "").strip()
            conf = ln.get("confidence", 0.0)
            q_ok = ln.get("quality_valid", True)
            if txt:
                lines_for_file.append(f"[line {ln.get('line_id')} | conf={conf:.4f} | q_ok={q_ok}] {txt}")

    out_txt.write_text("\n".join(lines_for_file) + "\n", encoding="utf-8")
    print(f"Exported readable Marathi report to {out_txt} ({len(lines_for_file)} lines)")


if __name__ == "__main__":
    main()
