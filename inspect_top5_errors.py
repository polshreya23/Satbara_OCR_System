import json
from pathlib import Path
import cv2
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn

ROOT = Path(r"C:\Satbara_OCR_Project")
CKPT_DIR = ROOT / "04_checkpoints"
VAL_CSV = CKPT_DIR / "val_crops_v2.csv"
VOCAB_PATH = CKPT_DIR / "vocab_v2.json"
OUT_IMG = CKPT_DIR / "top5_val_errors.png"

targets = {
    "1_p02_w0019.png",
    "p165_116_pg1_111.png",
    "2_p01_w0049.png",
    "p165_114_pg1_111.png",
    "p165_156_pg1_067.png",
}

vocab_data = json.loads(VOCAB_PATH.read_text(encoding="utf-8"))
char_to_idx = vocab_data.get("char_to_idx", {})
num_classes = int(vocab_data.get("num_classes") or (len(char_to_idx) + 1))

cnn = nn.Sequential(
    nn.Conv2d(1, 64, 3, 1, 1, bias=False), nn.BatchNorm2d(64), nn.ReLU(True), nn.MaxPool2d(2, 2),
    nn.Conv2d(64, 128, 3, 1, 1, bias=False), nn.BatchNorm2d(128), nn.ReLU(True), nn.MaxPool2d(2, 2),
    nn.Conv2d(128, 256, 3, 1, 1, bias=False), nn.BatchNorm2d(256), nn.ReLU(True),
    nn.Conv2d(256, 256, 3, 1, 1, bias=False), nn.BatchNorm2d(256), nn.ReLU(True), nn.MaxPool2d((2, 1), (2, 1)),
    nn.Conv2d(256, 512, 3, 1, 1, bias=False), nn.BatchNorm2d(512), nn.ReLU(True),
    nn.Conv2d(512, 512, 3, 1, 1, bias=False), nn.BatchNorm2d(512), nn.ReLU(True), nn.MaxPool2d((2, 1), (2, 1)),
    nn.Conv2d(512, 512, (3, 1), 1, 0, bias=False), nn.BatchNorm2d(512), nn.ReLU(True),
).eval()

df_val = pd.read_csv(VAL_CSV, encoding="utf-8-sig").fillna("")
i_col = "img_path" if "img_path" in df_val.columns else df_val.columns[0]
l_col = "label" if "label" in df_val.columns else df_val.columns[1]

found = []
for _, r in df_val.iterrows():
    p = str(r[i_col]).strip()
    fn = Path(p).name
    if fn in targets:
        gt = str(r[l_col]).strip()
        gray = cv2.imread(p, cv2.IMREAD_GRAYSCALE)
        h, w = gray.shape[:2]
        scale = 48.0 / float(h)
        new_w = max(16, int(round(w * scale)))
        resized = cv2.resize(gray, (new_w, 48), interpolation=(cv2.INTER_CUBIC if scale > 1.0 else cv2.INTER_AREA))
        padded = cv2.copyMakeBorder(resized, 0, 0, 24, 24, cv2.BORDER_CONSTANT, value=255)
        t = ((torch.from_numpy(padded.astype(np.float32) / 255.0).unsqueeze(0) - 0.5) / 0.5).unsqueeze(0)
        with torch.no_grad():
            feat_w = cnn(t).shape[-1]
        ids_len = len([ch for ch in gt if ch in char_to_idx])
        found.append((fn, h, w, w / max(1, h), feat_w, ids_len, len(gt), gt, gray))

fig, axes = plt.subplots(len(found), 1, figsize=(12, 2.6 * len(found)))
if len(found) == 1:
    axes = [axes]

for ax, (fn, h, w, asp, fw, il, gl, gt, gray) in zip(axes, found):
    ax.imshow(gray, cmap="gray")
    ax.set_title(f"{fn} | H={h}, W={w}, asp={asp:.2f} | feat_w={fw}, vocab_chars={il}/{gl} | GT='{gt}'", fontsize=9, loc="left")
    ax.axis("off")
    print(f"{fn:22s} | H={h:3d}, W={w:4d}, asp={asp:5.2f} | feat_w={fw:3d} vs vocab_chars={il:2d} (GT_len={gl:2d}) | GT='{gt}'")

plt.tight_layout()
plt.savefig(str(OUT_IMG), dpi=150)
print("Saved visual sheet to:", OUT_IMG)
