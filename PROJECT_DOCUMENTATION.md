# Satbara OCR Documentation

## Problem Statement & Objectives
Extract Marathi text and numeric/area fields from Satbara (7/12) PDFs using frozen v7 CRNN baseline with explicit [UNVERIFIED] flags and zero retraining.

## Architecture & Libraries
PDF/image input -> PyMuPDF/OpenCV/PIL line crops -> CRNN v7 + vocab_v2.json (107 classes, blank_idx=0) -> confidence check (0.65) -> .txt and .json exports.

## Dataset & Model Results
- Val set val_crops_v2.csv (n=30): CER 0.3272, WER 0.7778.
- Batch 165 PDFs: 165/165 ok, 0 fail, 3,432 lines, 2,985 verified, 447 [UNVERIFIED], mean conf 0.7973.

## Sample Outputs & Limitations
- Verified: L000 c=0.81 [numeric_or_area] 45
- Unverified: L001 c=0.62 [numeric_or_area] 7555 [UNVERIFIED]
- Limitations: CER/WER on matras/digits/halants and 380/447 unverified numeric_or_area rows require manual check before official use.
