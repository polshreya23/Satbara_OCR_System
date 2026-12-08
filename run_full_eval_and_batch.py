import json, subprocess, sys
from pathlib import Path
ROOT = Path(r"C:\Satbara_OCR_Project")
OUT = ROOT / "05_pipeline_v2_outputs"
OUT.mkdir(parents=True, exist_ok=True)
pdfs = sorted(ROOT.rglob("*.pdf"))
inp = ROOT / "02_crops_165pdfs_pool"
if pdfs:
    counts = {}
    for p in pdfs: counts[p.parent] = counts.get(p.parent, 0) + 1
    inp = max(counts, key=counts.get)
subprocess.run([sys.executable, str(ROOT / "satbara_pipeline_v2.py"), "--input", str(inp), "--out-dir", str(OUT), "--conf-threshold", "0.65"], check=True)
vr = json.loads((ROOT / "04_checkpoints/v7_val_error_analysis.json").read_text(encoding="utf-8"))
br = json.loads((OUT / "batch_summary.json").read_text(encoding="utf-8"))
fstats = {}
for s in br:
    dj = OUT / (Path(s["document"]).stem + ".json")
    if not dj.exists(): continue
    for pg in json.loads(dj.read_text(encoding="utf-8")).get("pages", []):
        for ln in pg.get("lines", []):
            ft = ln.get("field_type", "other"); st = fstats.setdefault(ft, {"total": 0, "verified": 0, "unverified": 0, "csum": 0.0})
            st["total"] += 1; st["verified" if ln.get("verified") else "unverified"] += 1; st["csum"] += float(ln.get("confidence", 0.0))
for ft, st in fstats.items():
    st["mean_confidence"] = round(st.pop("csum") / max(1, st["total"]), 4); st["verification_rate"] = round(st["verified"] / max(1, st["total"]), 4)
rep = {"frozen_checkpoint": "04_checkpoints/crnn_satbara_step5_v7_best.pt", "val_metrics": {"CER": vr["val_CER"], "WER": vr["val_WER"], "samples": vr["val_samples"], "buckets": vr["error_buckets"]}, "batch_metrics": {"input": str(inp), "docs": len(br), "ok": sum(1 for x in br if x["status"]=="ok"), "fail": sum(1 for x in br if x["status"]!="ok"), "lines": sum(x["total_lines"] for x in br), "verified": sum(x["verified_lines"] for x in br), "unverified": sum(x["unverified_lines"] for x in br), "mean_confidence": round(sum(x["mean_confidence"] for x in br)/max(1,len(br)), 4), "by_field_type": fstats}}
(OUT / "final_evaluation_report.json").write_text(json.dumps(rep, ensure_ascii=False, indent=2), encoding="utf-8")
print(json.dumps(rep, ensure_ascii=False, indent=2))
