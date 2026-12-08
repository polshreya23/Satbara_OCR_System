# Final Academic Project Report - Marathi Satbara OCR

## Overview
End-to-end OCR inference and reporting workflow for Marathi Satbara (7/12) PDFs built on frozen baseline crnn_satbara_step5_v7_best.pt and vocab_v2.json (107 classes, blank_idx=0).

## Evaluation & Batch Metrics
- Validation set (val_crops_v2.csv, n=30): CER = 0.3272, WER = 0.7778.
- Error buckets (v7_val_error_analysis.json): consonant_or_other=70, digit=23, matra=21, space=13, anusvara_visarga=8, halant_virama=7, slash=0.
- Batch corpus (01_raw_pdfs/all_165_pdfs, 165 PDFs): 165/165 ok, 0 fail, 3,432 total lines, 2,985 verified, 447 [UNVERIFIED], mean confidence = 0.7973.

## Limitations & Future Work
- All 447 [UNVERIFIED] lines remain unreviewed and flagged as [UNVERIFIED]; 380/447 unverified lines are numeric_or_area.
- Future work includes expanding labeled crops, refining segmentation, and human verification before official record use.
