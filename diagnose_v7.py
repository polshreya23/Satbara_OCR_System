import json
from collections import Counter
from pathlib import Path
import cv2
import numpy as np
import pandas as pd
import torch
import torch.nn as nn

ROOT = Path(r"C:\Satbara_OCR_Project")
CKPT_DIR = ROOT / "04_checkpoints"
V7_CKPT = CKPT_DIR / "crnn_satbara_step5_v7_best.pt"
V5_CKPT = CKPT_DIR / "crnn_satbara_step5_best.pt"
VOCAB_PATH = CKPT_DIR / "vocab_v2.json"
TRAIN_V7 = CKPT_DIR / "train_crops_v7.csv"
VAL_CSV = CKPT_DIR / "val_crops_v2.csv"
PIPE_PY = ROOT / "satbara_ocr_pipeline.py"
EXTRACT_PY = ROOT / "satbara_extract.py"
SAMPLE_10_PDF = ROOT / "01_raw_pdfs" / "gold_15" / "10.pdf"
DIAG_SHEET = CKPT_DIR / "diag_v7_samples.png"
DIAG_JSON = CKPT_DIR / "diag_v7_report.json"


class SatbaraCRNN(nn.Module):
    def __init__(self, n_classes: int):
        super().__init__()
        self.cnn = nn.Sequential(
            nn.Conv2d(1, 64, 3, 1, 1, bias=False), nn.BatchNorm2d(64), nn.ReLU(True), nn.MaxPool2d(2, 2),
            nn.Conv2d(64, 128, 3, 1, 1, bias=False), nn.BatchNorm2d(128), nn.ReLU(True), nn.MaxPool2d(2, 2),
            nn.Conv2d(128, 256, 3, 1, 1, bias=False), nn.BatchNorm2d(256), nn.ReLU(True),
            nn.Conv2d(256, 256, 3, 1, 1, bias=False), nn.BatchNorm2d(256), nn.ReLU(True), nn.MaxPool2d((2, 1), (2, 1)),
            nn.Conv2d(256, 512, 3, 1, 1, bias=False), nn.BatchNorm2d(512), nn.ReLU(True),
            nn.Conv2d(512, 512, 3, 1, 1, bias=False), nn.BatchNorm2d(512), nn.ReLU(True), nn.MaxPool2d((2, 1), (2, 1)),
            nn.Conv2d(512, 512, (3, 1), 1, 0, bias=False), nn.BatchNorm2d(512), nn.ReLU(True),
        )
        self.rnn = nn.LSTM(512, 256, num_layers=2, bidirectional=True, batch_first=False)
        self.fc = nn.Linear(512, n_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        feat = self.cnn(x)
        if feat.shape[2] > 1:
            feat = feat.mean(dim=2)
        else:
            feat = feat.squeeze(2)
        seq = feat.permute(2, 0, 1)
        out, _ = self.rnn(seq)
        logits = self.fc(out)
        return logits.log_softmax(dim=-1)


def prep_48_exp(gray: np.ndarray, pad_x: int = 24, smart_interp: bool = True):
    if gray.ndim == 3:
        gray = cv2.cvtColor(gray, cv2.COLOR_BGR2GRAY)
    h, w = gray.shape[:2]
    if h == 0 or w == 0:
        return None
    scale = 48.0 / float(h)
    new_w = max(16, int(round(w * scale)))
    interp = (cv2.INTER_CUBIC if scale > 1.0 else cv2.INTER_AREA) if smart_interp else cv2.INTER_AREA
    resized = cv2.resize(gray, (new_w, 48), interpolation=interp)
    padded = cv2.copyMakeBorder(resized, 0, 0, pad_x, pad_x, cv2.BORDER_CONSTANT, value=255)
    tensor = torch.from_numpy(padded.astype(np.float32) / 255.0).unsqueeze(0)
    return (tensor - 0.5) / 0.5


def ctc_greedy_with_conf(log_probs: torch.Tensor, idx_to_char: dict, blank_idx: int = 0):
    # log_probs shape: [T, 1, C]
    probs = log_probs[:, 0, :].exp()
    max_probs, pred_ids = probs.max(dim=-1)
    seq = pred_ids.tolist()
    confs = max_probs.tolist()
    prev = blank_idx
    chars = []
    kept_confs = []
    for idx, pr in zip(seq, confs):
        if idx != blank_idx and idx != prev:
            ch = idx_to_char.get(int(idx), "")
            if ch:
                chars.append(ch)
                kept_confs.append(float(pr))
        prev = idx
    text = "".join(chars)
    avg_c = round(sum(kept_confs) / len(kept_confs), 4) if kept_confs else 0.0
    return text, avg_c, len(seq)


def lev_ops(a: str, b: str):
    # Returns (dist, subs, ins, dels)
    m, n = len(a), len(b)
    dp = [[(0, 0, 0, 0) for _ in range(n + 1)] for _ in range(m + 1)]
    for i in range(1, m + 1):
        dp[i][0] = (i, 0, 0, i)
    for j in range(1, n + 1):
        dp[0][j] = (j, 0, j, 0)
    for i in range(1, m + 1):
        for j in range(1, n + 1):
            cost = 0 if a[i - 1] == b[j - 1] else 1
            cand_sub = (dp[i - 1][j - 1][0] + cost, dp[i - 1][j - 1][1] + cost, dp[i - 1][j - 1][2], dp[i - 1][j - 1][3])
            cand_del = (dp[i - 1][j][0] + 1, dp[i - 1][j][1], dp[i - 1][j][2], dp[i - 1][j][3] + 1)
            cand_ins = (dp[i][j - 1][0] + 1, dp[i][j - 1][1], dp[i][j - 1][2] + 1, dp[i][j - 1][3])
            dp[i][j] = min(cand_sub, cand_del, cand_ins, key=lambda x: x[0])
    return dp[m][n]


def main():
    print("=== STEP 1: PIPELINE & VOCABULARY INSPECTION ===")
    for p in [PIPE_PY, EXTRACT_PY, V7_CKPT, VOCAB_PATH, TRAIN_V7, VAL_CSV]:
        print(f"  {p.name:30s}: exists={p.exists()} | size={p.stat().st_size if p.exists() else 0}")

    vocab_data = json.loads(VOCAB_PATH.read_text(encoding="utf-8"))
    char_to_idx = vocab_data.get("char_to_idx", {})
    idx_to_char = {int(k): v for k, v in vocab_data.get("idx_to_char", {}).items()}
    if not idx_to_char and char_to_idx:
        idx_to_char = {int(v): k for k, v in char_to_idx.items()}
    blank_idx = int(vocab_data.get("blank_idx", 0))
    num_classes = int(vocab_data.get("num_classes") or (max(idx_to_char.keys(), default=0) + 1))
    print(f"  Vocab keys: {list(vocab_data.keys())} | blank_idx={blank_idx} ({idx_to_char.get(blank_idx)!r}) | num_classes={num_classes}")

    ckpt = torch.load(str(V7_CKPT), map_location="cpu")
    ckpt_meta = {k: v for k, v in ckpt.items() if k != "model_state"}
    print(f"  v7 checkpoint meta: {ckpt_meta}")

    print("\n=== STEP 2: DATASET & VOCABULARY COVERAGE AUDIT ===")
    df_tr = pd.read_csv(TRAIN_V7, encoding="utf-8-sig").fillna("") if TRAIN_V7.exists() else pd.DataFrame()
    df_va = pd.read_csv(VAL_CSV, encoding="utf-8-sig").fillna("") if VAL_CSV.exists() else pd.DataFrame()

    tr_chars = Counter()
    tr_missing_vocab = Counter()
    tr_lengths = []
    tr_existing = 0
    for _, r in df_tr.iterrows():
        p = str(r.iloc[0]).strip()
        lbl = str(r.iloc[1]).strip()
        if Path(p).exists():
            tr_existing += 1
        tr_lengths.append(len(lbl))
        for ch in lbl:
            tr_chars[ch] += 1
            if ch not in char_to_idx:
                tr_missing_vocab[ch] += 1

    va_chars = Counter()
    va_missing_vocab = Counter()
    va_lengths = []
    va_existing = 0
    for _, r in df_va.iterrows():
        p = str(r.iloc[0]).strip()
        lbl = str(r.iloc[1]).strip()
        if Path(p).exists():
            va_existing += 1
        va_lengths.append(len(lbl))
        for ch in lbl:
            va_chars[ch] += 1
            if ch not in char_to_idx:
                va_missing_vocab[ch] += 1

    print(f"  Train v7 rows={len(df_tr)} (existing_imgs={tr_existing}), label_len min/med/max = {min(tr_lengths or [0])}/{np.median(tr_lengths or [0])}/{max(tr_lengths or [0])}")
    print(f"  Val v2 rows  ={len(df_va)} (existing_imgs={va_existing}), label_len min/med/max = {min(va_lengths or [0])}/{np.median(va_lengths or [0])}/{max(va_lengths or [0])}")
    print(f"  Train chars missing from vocab ({sum(tr_missing_vocab.values())} total): {dict(tr_missing_vocab.most_common(15))}")
    print(f"  Val chars missing from vocab   ({sum(va_missing_vocab.values())} total): {dict(va_missing_vocab.most_common(15))}")

    model = SatbaraCRNN(num_classes)
    model.load_state_dict(ckpt["model_state"], strict=True)
    model.eval()

    print("\n=== STEP 3: DIAGNOSTIC EVALUATION ON TRAIN & VAL SAMPLES ===")
    sample_rows = []
    for split_name, df_s in [("TRAIN_V7", df_tr), ("VAL_V2", df_va)]:
        for _, r in df_s.iterrows():
            p = str(r.iloc[0]).strip()
            gt = str(r.iloc[1]).strip()
            if p and gt and Path(p).exists():
                sample_rows.append((split_name, p, gt))
            if sum(1 for x in sample_rows if x[0] == split_name) >= 10:
                break

    char_err_pairs = Counter()
    total_ed = 0
    total_gt_chars = 0
    exact_matches = 0
    seq_too_short_cnt = 0
    diag_records = []

    for split_name, p, gt in sample_rows:
        gray = cv2.imread(p, cv2.IMREAD_GRAYSCALE)
        t = prep_48_exp(gray, pad_x=24, smart_interp=True)
        with torch.no_grad():
            lp = model(t.unsqueeze(0))
        pred, conf, T_len = ctc_greedy_with_conf(lp, idx_to_char, blank_idx=blank_idx)
        gt_in_vocab = "".join(ch for ch in gt if ch in char_to_idx)
        if T_len < len(gt_in_vocab):
            seq_too_short_cnt += 1
        ed, s_op, i_op, d_op = lev_ops(pred, gt)
        total_ed += ed
        total_gt_chars += max(1, len(gt))
        if pred.strip() == gt.strip():
            exact_matches += 1
        # Record character pairs where prediction differs
        for idx_c in range(max(len(pred), len(gt))):
            c_p = pred[idx_c] if idx_c < len(pred) else "<DEL>"
            c_g = gt[idx_c] if idx_c < len(gt) else "<INS>"
            if c_p != c_g:
                char_err_pairs[(c_g, c_p)] += 1

        rec = {
            "split": split_name,
            "file": Path(p).name,
            "gt": gt,
            "pred": pred,
            "conf": conf,
            "T_len": T_len,
            "gt_vocab_len": len(gt_in_vocab),
            "ed": ed,
        }
        diag_records.append(rec)
        print(f"  [{split_name:8s}] {Path(p).name:28s} | GT={gt!r} | PRED={pred!r} | conf={conf:.3f} | T={T_len} vs tgt={len(gt_in_vocab)}")

    diag_cer = total_ed / max(1, total_gt_chars)
    print(f"\n  Diagnostic subset CER={diag_cer:.4f} | Exact={exact_matches}/{len(sample_rows)} | T_len < tgt_len count={seq_too_short_cnt}")
    print(f"  Top 15 (GT_char -> PRED_char) mismatches: {char_err_pairs.most_common(15)}")

    # Check PDF rendering vs crop input on 10.pdf if present
    if SAMPLE_10_PDF.exists():
        try:
            import pymupdf as fitz_mod
        except ImportError:
            import fitz as fitz_mod
        doc = fitz_mod.open(str(SAMPLE_10_PDF))
        print(f"\n  10.pdf page count: {len(doc)}")
        for i, pg in enumerate(doc, 1):
            pix = pg.get_pixmap(dpi=220, colorspace=fitz_mod.csGRAY)
            print(f"    Page {i} at 220 DPI: shape=({pix.height}, {pix.width}), mean_gray={np.frombuffer(pix.samples, dtype=np.uint8).mean():.1f}")

    # Build visual side-by-side contact sheet of first 12 samples for visual inspection
    vis_items = diag_records[:12]
    row_h = 92
    col_w = 960
    canvas = np.full((len(vis_items) * row_h + 20, col_w, 3), 250, dtype=np.uint8)
    for r_i, rec in enumerate(vis_items):
        match = next((Path(p) for _, p, _ in sample_rows if Path(p).name == rec["file"]), None)
        y0 = 10 + r_i * row_h
        cv2.rectangle(canvas, (8, y0), (col_w - 8, y0 + row_h - 6), (210, 210, 210), 1)
        if match and match.exists():
            im = cv2.imread(str(match), cv2.IMREAD_GRAYSCALE)
            if im is not None:
                sc = min(260.0 / max(1, im.shape[1]), 62.0 / max(1, im.shape[0]))
                nw, nh = max(1, int(im.shape[1] * sc)), max(1, int(im.shape[0] * sc))
                rsz = cv2.cvtColor(cv2.resize(im, (nw, nh), interpolation=cv2.INTER_CUBIC), cv2.COLOR_GRAY2BGR)
                canvas[y0 + 14 : y0 + 14 + nh, 16 : 16 + nw] = rsz
        info = f"{rec['split']} | {rec['file']} | conf={rec['conf']:.2f} | T={rec['T_len']}/tgt={rec['gt_vocab_len']}"
        cv2.putText(canvas, info, (295, y0 + 22), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (30, 30, 30), 1)
        cv2.putText(canvas, f"PRED len={len(rec['pred'])} | GT len={len(rec['gt'])}", (295, y0 + 44), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (15, 70, 140), 1)
        cv2.putText(canvas, "Open diag_v7_report.json for full UTF-8 Marathi GT vs PRED", (295, y0 + 66), cv2.FONT_HERSHEY_SIMPLEX, 0.40, (90, 90, 90), 1)

    DIAG_SHEET.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(DIAG_SHEET), canvas)
    DIAG_JSON.write_text(json.dumps({"ckpt_meta": ckpt_meta, "diag_cer": diag_cer, "records": diag_records, "top_char_errors": [[str(k[0]), str(k[1]), v] for k, v in char_err_pairs.most_common(25)]}, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nSaved diagnostic sheet to {DIAG_SHEET} and report to {DIAG_JSON}")


if __name__ == "__main__":
    main()
