# Satbara OCR System Architecture & Workflow

## Pipeline Stages
1. Input Ingestion: Accepts a single PDF/image or folder; renders PDF pages in page order via PyMuPDF (fitz).
2. Line Detection & Field Tagging: Extracts line regions and tags field types (numeric_or_area, survey_or_gat_no, owner_or_general_text, etc.).
3. CRNN Sequence Recognition: Runs frozen checkpoint 04_checkpoints/crnn_satbara_step5_v7_best.pt with vocab_v2.json (107 classes, blank_idx=0).
4. Confidence Gating & Export: Marks lines below 0.65 confidence as [UNVERIFIED] (verified=false) and writes .txt, .json, and summary reports.

## Protected Assets
- Checkpoints (crnn_satbara_step5_v7_best.pt, crnn_satbara_v10_syn_best.pt), vocab_v2.json, val_crops_v2.csv, train_crops_v11_real.csv, and baseline 05_pipeline_v2_outputs remain preserved.
