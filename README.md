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

## Streamlit Community Cloud
- Set the app entrypoint to `web_ui/app.py`; the repository-root `requirements.txt` contains the UI dependencies.
- Run locally with `streamlit run web_ui/app.py`. Local demo credentials are `user@example.com` / `user123` and `admin@example.com` / `admin123`.
- Override credentials with `USER_LOGIN_EMAIL`, `USER_LOGIN_PASSWORD`, `ADMIN_LOGIN_EMAIL`, and `ADMIN_LOGIN_PASSWORD`, or set `[auth]` keys `user_email`, `user_password`, `admin_email`, and `admin_password` in Streamlit secrets.
- The private reference CSV is excluded from Git. For local use, keep it at `demo_system/demo_reference.csv` or set `SATBARA_REFERENCE_CSV`. On Community Cloud, provide the CSV as the `[data] reference_csv` multiline secret and set custom credentials for both roles; demo credentials are rejected when private reference data is configured.
- The Streamlit UI performs reference-CSV lookup and PDF preview; the separate OCR inference scripts are not invoked by this UI.
