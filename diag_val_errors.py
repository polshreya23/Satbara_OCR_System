import json
from pathlib import Path
import cv2
import numpy as np
import pandas as pd
import torch
import torch.nn as nn

ROOT = Path(r"C:\Satbara_OCR_Project")
CKPT_DIR = ROOT / "04_checkpoints"
VAL_CSV = CKPT_DIR / "val_crops_v2.csv"
VOCAB_PATH = CKPT_DIR / "vocab_v2.json"
BASE_CKPT = CKPT_DIR / "crnn_satbara_step5_best.pt"
V5_CKPT = CKPT_DIR / "crnn_satbara_step5_v5_best.pt"

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

vocab_data = json.loads(VOCAB_PATH.read_text(encoding="utf-8"))
char_to_idx = vocab_data.get("char_to_idx", {})
idx_to_char = {int(k): v for k, v in vocab_data.get("idx_to_char", {}).items()}
if not idx_to_char and char_to_idx:
    idx_to_char = {int(v): k for k, v in char_to_idx.items()}
blank_idx = int(vocab_data.get("blank_idx", 0))
num_classes = int(vocab_data.get("num_classes") or max(max(idx_to_char.keys(), default=0) + 1, len(char_to_idx) + 1))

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

    def forward(self, x):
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
    scale = 48.0 / float(h)
    new_w = max(16, int(round(w * scale)))
    interp = (cv2.INTER_CUBIC if scale > 1.0 else cv2.INTER_AREA) if smart_interp else cv2.INTER_AREA
    resized = cv2.resize(gray, (new_w, 48), interpolation=interp)
    padded = cv2.copyMakeBorder(resized, 0, 0, pad_x, pad_x, cv2.BORDER_CONSTANT, value=255)
    tensor = torch.from_numpy(padded.astype(np.float32) / 255.0).unsqueeze(0).unsqueeze(0)
    return ((tensor - 0.5) / 0.5).to(device)

def ctc_decode(log_probs: torch.Tensor, blank: int = 0):
    seq = log_probs.argmax(dim=-1).permute(1, 0).cpu().tolist()[0]
    prev = blank
    chars = []
    for idx in seq:
        if idx != blank and idx != prev:
            ch = idx_to_char.get(int(idx), "")
            if ch:
                chars.append(ch)
        prev = idx
    return "".join(chars)

def lev(a: str, b: str) -> int:
    if a == b: return 0
    if not a: return len(b)
    if not b: return len(a)
    dp = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        prev_d = dp[0]
        dp[0] = i
        for j, cb in enumerate(b, 1):
            temp = dp[j]
            dp[j] = min(dp[j] + 1, dp[j - 1] + 1, prev_d + (0 if ca == cb else 1))
            prev_d = temp
    return dp[-1]

def load_mdl(ckpt_path: Path):
    m = SatbaraCRNN(num_classes).to(device)
    ck = torch.load(str(ckpt_path), map_location=device)
    m.load_state_dict(ck["model_state"], strict=True)
    m.eval()
    return m

base_mdl = load_mdl(BASE_CKPT)
v5_mdl = load_mdl(V5_CKPT) if V5_CKPT.exists() else None

df_val = pd.read_csv(VAL_CSV, encoding="utf-8-sig").fillna("")
i_col = "img_path" if "img_path" in df_val.columns else df_val.columns[0]
l_col = "label" if "label" in df_val.columns else df_val.columns[1]

rows = []
base_err, v5_err, tot_chars = 0, 0, 0
for idx, r in df_val.iterrows():
    p = str(r[i_col]).strip()
    gt = str(r[l_col]).strip()
    gray = cv2.imread(p, cv2.IMREAD_GRAYSCALE)
    x = prep_48_exp(gray, pad_x=24, smart_interp=True)
    with torch.no_grad():
        b_pred = ctc_decode(base_mdl(x), blank=blank_idx)
        v_pred = ctc_decode(v5_mdl(x), blank=blank_idx) if v5_mdl else b_pred
    b_ed = lev(b_pred, gt)
    v_ed = lev(v_pred, gt)
    base_err += b_ed
    v5_err += v_ed
    tot_chars += max(1, len(gt))
    rows.append((idx + 1, Path(p).name, len(gt), b_ed, v_ed, gt, b_pred, v_pred))

print(f"Total val samples: {len(rows)} | Total GT chars: {tot_chars}")
print(f"Base ckpt CER: {base_err/tot_chars:.4f} ({base_err} edits) | v5 ckpt CER: {v5_err/tot_chars:.4f} ({v5_err} edits)\n")
print("Sorted by baseline edit distance (highest error first):")
for i, fn, gl, be, ve, gt, bp, vp in sorted(rows, key=lambda x: x[3], reverse=True):
    delta = ve - be
    d_str = f"{delta:+d}" if delta != 0 else " 0"
    print(f"#{i:02d} {fn:24s} | ed={be} (v5:{ve}, {d_str}) | GT={gt!r} | Base={bp!r} | v5={vp!r}")
