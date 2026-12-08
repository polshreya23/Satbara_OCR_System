import json
from pathlib import Path
root=Path(r"C:\Satbara_OCR_Project")
out=root/"05_pipeline_v2_outputs"
prot=[root/n for n in ["04_checkpoints/crnn_satbara_step5_v7_best.pt","04_checkpoints/crnn_satbara_v10_syn_best.pt","04_checkpoints/crnn_satbara_v11_real_best.pt","04_checkpoints/crnn_satbara_v11_head_best.pt","04_checkpoints/vocab_v2.json","04_checkpoints/val_crops_v2.csv","04_checkpoints/train_crops_v11_real.csv","satbara_targeted_pipeline.py"]]
reqs=[root/n for n in ["satbara_pipeline_v2.py","run_full_eval_and_batch.py","apply_verified_fixes.py","make_prioritized_queue.py","04_checkpoints/v7_val_error_analysis.json"]]+[out/n for n in ["batch_summary.json","final_evaluation_report.json","unverified_review_queue.csv","prioritized_review_queue.csv"]]
print("MISSING_PROTECTED:",[str(p) for p in prot if not p.exists()])
print("MISSING_OUTPUTS:",[str(p) for p in reqs if not p.exists()])
rep=json.loads((out/"final_evaluation_report.json").read_text(encoding="utf-8"))
md="# Satbara OCR Project - Final Deliverables\n\n## 1. Pipeline\n- Script: C:\\Satbara_OCR_Project\\satbara_pipeline_v2.py\n- Checkpoint: "+str(rep["frozen_checkpoint"])+"\n\n## 2. Single-Command Extraction\n- Use satbara_pipeline_v2.py with --input, --out-dir, and --conf-threshold 0.65\n\n## 3. Metrics\n- Val CER: "+str(rep["val_metrics"]["CER"])+", Val WER: "+str(rep["val_metrics"]["WER"])+"\n- Batch Docs: "+str(rep["batch_metrics"]["ok"])+"/"+str(rep["batch_metrics"]["docs"])+"\n- Verified Lines: "+str(rep["batch_metrics"]["verified"])+"/"+str(rep["batch_metrics"]["lines"])+"\n"
(out/"FINAL_PROJECT_DELIVERABLES.md").write_text(md,encoding="utf-8")
print("AUDIT_DONE")
