# Demonstration Guide - Marathi Satbara OCR (5 Minutes)

## Local Web Demo
1. Copy `.env.example` to `.env.local` and run `npx vercel dev`.
2. Open the local URL and sign in with the User (`user@example.com` / `user123`) or Admin (`admin@example.com` / `admin123`) demo account. Set `USER_LOGIN_*` and `ADMIN_LOGIN_*` variables to override them.
3. Run `node --test api/index.test.mjs` to verify login, sessions, routing, and the missing-data response.

The Vercel deployment serves the web UI and API but deliberately does not bundle `demo_system/demo_reference.csv`. Local lookups use that ignored file; a public deployment needs a separately provisioned, access-controlled reference-data source before lookup endpoints can be enabled. Set a random `AUTH_SECRET` of at least 32 characters for any non-demo deployment. The fallback signing key is intended for local/demo use.

## 5-Minute Sequence
1. Minute 0-1 (Project & Protected Assets): Show C:\Satbara_OCR_Project, 04_checkpoints/crnn_satbara_step5_v7_best.pt, vocab_v2.json, and documentation files.
2. Minute 1-2.5 (Single PDF Live Run): Run satbara_pipeline_v2.py on doc1.pdf after chcp 65001 into a temporary folder and inspect doc1.txt and doc1.json.
3. Minute 2.5-4 ([UNVERIFIED] & Confidence Check): Show confidence values and [UNVERIFIED] tagging on low-confidence lines without guessing text.
4. Minute 4-5 (165-PDF Batch & Evaluation): Review batch_summary.json (165/165 ok, 3,432 lines, 2,985 verified, 447 [UNVERIFIED], mean conf 0.7973) and CER 0.3272 / WER 0.7778 on val_crops_v2.csv (n=30).
