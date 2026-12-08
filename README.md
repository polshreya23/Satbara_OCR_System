# Marathi Satbara OCR Project

Inference pipeline for Marathi Satbara (7/12) PDFs using frozen checkpoint 04_checkpoints/crnn_satbara_step5_v7_best.pt and vocab_v2.json (107 classes, blank_idx=0). No model training is performed.

## Setup & Libraries
- Python 3.11+, PyTorch (CUDA GPU or CPU), PyMuPDF (fitz), Pillow, OpenCV, NumPy, JSON/CSV.
- Run chcp 65001 in Windows CMD before viewing UTF-8 .txt outputs.

## Single PDF Command
- Run satbara_pipeline_v2.py with --input <pdf_path> --out-dir <out_dir> --conf-threshold 0.65.

## Folder Batch Command
- Run satbara_pipeline_v2.py with --input <folder_path> --out-dir <out_dir> --conf-threshold 0.65.

## Outputs & [UNVERIFIED]
- Generates per-document .txt and .json files plus batch_summary.json and final_evaluation_report.json.
- Lines below confidence 0.65 stay marked [UNVERIFIED] (verified=false) without guessing text.
