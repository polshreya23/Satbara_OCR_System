import csv, json, shutil
from pathlib import Path
out = Path(r"C:\Satbara_OCR_Project\05_pipeline_v2_outputs")
rev = out / "reviewed_outputs"
rev.mkdir(parents=True, exist_ok=True)
for jf in out.glob("doc*.json"): shutil.copy2(jf, rev / jf.name)
fixes = {}
for q in ["unverified_review_queue.csv", "prioritized_review_queue.csv"]:
    p = out / q
    if p.exists():
        for r in csv.DictReader(p.open("r", encoding="utf-8-sig")):
            vt = (r.get("verified_text") or "").strip()
            if vt: fixes[(Path(r["doc"]).stem, int(r["page"]), int(r["line"]))] = vt
cnt = 0
for jf in rev.glob("doc*.json"):
    d = json.loads(jf.read_text(encoding="utf-8"))
    chg = False
    for pg in d.get("pages", []):
        for ln in pg.get("lines", []):
            k = (jf.stem, int(pg["page_number"]), int(ln["line_index"]))
            if k in fixes:
                ln["text"] = fixes[k]; ln["verified"] = True; ln["manual_review"] = "human_verified"; chg = True; cnt += 1
    if chg: jf.write_text(json.dumps(d, ensure_ascii=False, indent=2), encoding="utf-8")
print("APPLIED_FIXES:", cnt)
