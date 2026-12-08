# Viva Questions & Answers - Marathi Satbara OCR

## Q1. Why use a CRNN with CTC and 107 vocabulary classes?
A. Satbara text lines vary in length and include Devanagari characters, matras, halants, anusvaras, and digits; CRNN + CTC decodes variable-width lines without per-character boxes.

## Q2. Why keep low-confidence lines marked as [UNVERIFIED]?
A. Land records require caution; marking lines below 0.65 confidence as [UNVERIFIED] prevents silent errors or invented Marathi text.

## Q3. What do the evaluation and batch results show?
A. On val_crops_v2.csv (n=30), CER is 0.3272 and WER is 0.7778; across 165 PDFs, 165/165 succeeded (3,432 lines, 2,985 verified, 447 [UNVERIFIED], mean confidence 0.7973).

## Q4. What remains incomplete?
A. Manual verification of all 447 [UNVERIFIED] lines is not completed, and OCR errors still occur on matras, digits, halants, and numeric/area fields.
