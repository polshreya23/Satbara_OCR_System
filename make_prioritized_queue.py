import csv
from pathlib import Path
root=Path(r"C:\Satbara_OCR_Project")
out=root/"05_pipeline_v2_outputs"
prio={"survey_or_gat_no":0,"land_area":1,"numeric_or_area":2,"village_or_admin":3,"owner_or_general_text":4}
crops=[p for d in [root/"02_crops_165pdfs_pool",root/"02_gold_dataset/crops"] if d.exists() for p in d.glob("*.png")]
rows=list(csv.DictReader((out/"unverified_review_queue.csv").open("r",encoding="utf-8-sig")))
for r in rows:
 st=Path(r["doc"]).stem.lower()
 r["priority_rank"]=prio.get(r.get("field_type",""),9)
 r["crop_candidates"]=" ; ".join(str(p) for p in crops if st in p.stem.lower())[:400]
rows.sort(key=lambda x:(x["priority_rank"],float(x.get("conf") or 0.0),x["doc"],int(x.get("page") or 1),int(x.get("line") or 0)))
cols=["priority_rank","doc","page","line","field_type","conf","reasons","ocr_text","crop_candidates","verified_text"]
dst=out/"prioritized_review_queue.csv"
with dst.open("w",newline="",encoding="utf-8-sig") as f:
 w=csv.DictWriter(f,fieldnames=cols); w.writeheader()
 for r in rows: w.writerow({k:r.get(k,"") for k in cols})
print("PRIORITIZED_ROWS:",len(rows))
