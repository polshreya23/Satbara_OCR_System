import csv, json
from pathlib import Path
from PIL import Image
import torch, torch.nn as nn
from torchvision import transforms

ROOT = Path(r"C:\Satbara_OCR_Project")
CKPT = ROOT / "04_checkpoints" / "crnn_satbara_step5_v7_best.pt"
VOCAB = ROOT / "04_checkpoints" / "vocab_v2.json"
FOLDS = ROOT / "synthetic_satbara_crops" / "real_crops_folds.csv"

class CRNN(nn.Module):
    def __init__(self, num_classes=107):
        super().__init__()
        self.cnn = nn.Sequential(
            nn.Conv2d(1, 64, 3, 1, 1, bias=False), nn.BatchNorm2d(64), nn.ReLU(True), nn.MaxPool2d(2, 2),
            nn.Conv2d(64, 128, 3, 1, 1, bias=False), nn.BatchNorm2d(128), nn.ReLU(True), nn.MaxPool2d(2, 2),
            nn.Conv2d(128, 256, 3, 1, 1, bias=False), nn.BatchNorm2d(256), nn.ReLU(True),
            nn.Conv2d(256, 256, 3, 1, 1, bias=False), nn.BatchNorm2d(256), nn.ReLU(True), nn.MaxPool2d((2, 1), (2, 1)),
            nn.Conv2d(256, 512, 3, 1, 1, bias=False), nn.BatchNorm2d(512), nn.ReLU(True),
            nn.Conv2d(512, 512, 3, 1, 1, bias=False), nn.BatchNorm2d(512), nn.ReLU(True), nn.MaxPool2d((2, 1), (2, 1)),
            nn.Conv2d(512, 512, (3, 1), (1, 1), (1, 0), bias=False), nn.BatchNorm2d(512), nn.ReLU(True),
        )
        self.rnn = nn.LSTM(512, 256, num_layers=2, bidirectional=True, batch_first=True)
        self.fc = nn.Linear(512, num_classes)

    def forward(self, x):
        f = self.cnn(x)
        if f.size(2) != 1:
            f = nn.functional.adaptive_avg_pool2d(f, (1, f.size(3)))
        s = f.squeeze(2).permute(0, 2, 1)
        r, _ = self.rnn(s)
        return self.fc(r).permute(1, 0, 2)

def res_img(s):
    p = Path(s)
    if p.exists(): return p
    for b in (ROOT, ROOT / "synthetic_satbara_crops", ROOT / "04_checkpoints"):
        if (b / p).exists(): return b / p
        if (b / p.name).exists(): return b / p.name
    return p

def prep(p):
    with Image.open(p) as im:
        im = im.convert("L")
        w, h = im.size
        nw = max(16, min(640, int(round(w * (48.0 / max(1, h))))))
        im = im.resize((nw, 48), Image.Resampling.BILINEAR)
        c = Image.new("L", (640, 48), 255)
        c.paste(im, (0, 0))
    return ((transforms.ToTensor()(c) - 0.5) / 0.5).unsqueeze(0)

def dec(logits, i2c):
    out = []
    for row in logits.argmax(dim=2).permute(1, 0).tolist():
        ch, prev = [], 0
        for idx in row:
            if idx != 0 and idx != prev: ch.append(i2c.get(idx, ""))
            prev = idx
        out.append("".join(ch))
    return out

def cer(ps, ts):
    ed, tot = 0, 0
    for p, t in zip(ps, ts):
        dp = [[0]*(len(t)+1) for _ in range(len(p)+1)]
        for i in range(len(p)+1): dp[i][0] = i
        for j in range(len(t)+1): dp[0][j] = j
        for i in range(1, len(p)+1):
            for j in range(1, len(t)+1):
                dp[i][j] = min(dp[i-1][j]+1, dp[i][j-1]+1, dp[i-1][j-1]+(0 if p[i-1]==t[j-1] else 1))
        ed += dp[len(p)][len(t)]
        tot += max(1, len(t))
    return ed / max(1, tot)

dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
vocab = json.loads(VOCAB.read_text(encoding="utf-8"))
i2c = {int(k): v for k, v in vocab["idx_to_char"].items()}
ck = torch.load(CKPT, map_location=dev)
m = CRNN(int(ck.get("num_classes", 107))).to(dev)
m.load_state_dict(ck["model_state"], strict=True)
m.eval()
print("Strict load OK on", dev)
by_f = {}
for r in csv.DictReader(FOLDS.open("r", encoding="utf-8-sig")):
    by_f.setdefault(r.get("fold", "?"), []).append(r)
with torch.no_grad():
    for f in sorted(by_f):
        ps, ts, miss = [], [], 0
        for r in by_f[f]:
            ip = res_img(r.get("img_path") or r.get("image_path") or "")
            if not ip.exists(): miss += 1; continue
            ps.append(dec(m(prep(ip).to(dev)), i2c)[0])
            ts.append((r.get("label") or "").strip())
        print(f"Fold {f}: n={len(ps)}/{len(by_f[f])} miss={miss} CER={cer(ps, ts):.4f}")
