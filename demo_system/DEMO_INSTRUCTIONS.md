# Curated Demonstration System Instructions

## Architecture & Safety Rules
- Lives in C:\Satbara_OCR_Project\demo_system\.
- Frozen checkpoint 04_checkpoints/crnn_satbara_step5_v7_best.pt, vocab_v2.json (107 classes, blank_idx=0), val_crops_v2.csv, train_crops_v11_real.csv, and 05_pipeline_v2_outputs are untouched.
- No model training is run, and no row is marked verified without manual human checking against the source PDF.

## 1. Add a PDF to demo_reference.csv
Run prepare_demo_dataset.py --pdf "C:\path\to\file.pdf". Duplicate SHA-256 PDFs are skipped automatically.

## 2. Manually Verify Marathi Text in Excel
Open demo_reference.csv (UTF-8-SIG) in Excel, inspect the PDF page, fill verified_text ONLY for lines you personally checked, set verification_status to HUMAN_VERIFIED only for checked rows, and leave unchecked rows blank/unverified.

## 3. Launch Demonstration UI or CLI
- UI: python demo_system\demo_app.py --pdf "C:\path\to\file.pdf"
- CLI check: python demo_system\demo_app.py --cli --pdf "C:\path\to\file.pdf"
- Prepared PDFs with verified_text show PRE-VERIFIED REFERENCE OUTPUT alongside raw_ocr_text; unprepared PDFs run live OCR with confidence scores and [UNVERIFIED] flags.
