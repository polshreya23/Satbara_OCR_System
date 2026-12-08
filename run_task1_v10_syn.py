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
import csv
from torch.utils.data import Dataset, DataLoader

TRAIN_SYN = ROOT / "synthetic_satbara_crops" / "synthetic_train.csv"
TRAIN_REAL = ROOT / "04_checkpoints" / "train_crops_v7.csv"
VAL_CSV = ROOT / "04_checkpoints" / "val_crops_v2.csv"
OUT_CKPT = ROOT / "04_checkpoints" / "crnn_satbara_v10_syn_best.pt"

def load_rows(csv_path, text_keys=("label", "text")):
    out = []
    if not csv_path.exists(): return out
    for r in csv.DictReader(csv_path.open("r", encoding="utf-8-sig")):
        p = res_img(r.get("img_path") or r.get("image_path") or "")
        lbl = next(((r.get(k) or "").strip() for k in text_keys if (r.get(k) or "").strip()), "")
        if p.exists() and lbl:
            out.append((p, lbl))
    return out

class SynRealDataset(Dataset):
    def __init__(self, samples, c2i):
        self.samples, self.c2i = samples, c2i
    def __len__(self): return len(self.samples)
    def __getitem__(self, i):
        p, txt = self.samples[i]
        x = prep(p).squeeze(0)
        ids = [self.c2i[c] for c in txt if c in self.c2i] or [1]
        w = min(640, max(16, int(round(Image.open(p).size[0] * (48.0 / max(1, Image.open(p).size[1]))))))
        return x, torch.tensor(ids, dtype=torch.long), len(ids), w

def collate_fn(batch):
    xs, ys, ls, ws = zip(*batch)
    return torch.stack(xs, 0), torch.cat(ys), torch.tensor([max(1, w // 4) for w in ws], dtype=torch.long), torch.tensor(ls, dtype=torch.long)

def main():
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    vocab = json.loads(VOCAB.read_text(encoding="utf-8"))
    c2i = {str(k): int(v) for k, v in vocab["char_to_idx"].items()}
    i2c = {int(k): str(v) for k, v in vocab["idx_to_char"].items()}
    blank = int(vocab.get("blank_idx", 0))
    ck = torch.load(CKPT, map_location=dev)
    n_cls = int(ck.get("num_classes", 107))
    base_cer = float(ck.get("val_cer", 0.308868501529052))

    model = CRNN(n_cls).to(dev)
    model.load_state_dict(ck["model_state"], strict=True)
    model.eval()

    val_rows = load_rows(VAL_CSV)
    with torch.no_grad():
        v_preds = [dec(model(prep(p).to(dev)), i2c)[0] for p, _ in val_rows]
    v_refs = [t for _, t in val_rows]
    v_cer = cer(v_preds, v_refs)
    print(f"Verified v7 on val_crops_v2.csv (n={len(val_rows)}); CER={v_cer:.4f}; baseline={base_cer:.4f}")

    fold_rows = list(csv.DictReader(FOLDS.open("r", encoding="utf-8-sig")))
    for r in fold_rows[:5]:
        ip = res_img(r.get("img_path") or "")
        pr = dec(model(prep(ip).to(dev)), i2c)[0] if ip.exists() else ""
        print(f"  Fold {r.get('fold')}; REF={(r.get('label') or '').strip()!r}; PRED={pr!r}")

    real_rows = load_rows(TRAIN_REAL)
    syn_rows = load_rows(TRAIN_SYN)
    train_rows = syn_rows + (real_rows * 3 if real_rows else [])
    loader = DataLoader(SynRealDataset(train_rows, c2i), batch_size=32, shuffle=True, collate_fn=collate_fn)
    crit = nn.CTCLoss(blank=blank, zero_infinity=True)
    opt = torch.optim.AdamW(model.parameters(), lr=2e-5, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=10)

    best_cer = base_cer
    for ep in range(1, 11):
        model.train()
        tot_loss = 0.0
        for imgs, targets, in_l, tgt_l in loader:
            imgs, targets = imgs.to(dev), targets.to(dev)
            opt.zero_grad()
            logits = model(imgs)
            max_t = logits.size(0)
            il = torch.clamp(in_l, min=1, max=max_t)
            tl = torch.clamp(tgt_l, min=1, max=max_t)
            mask = tl <= il
            if not torch.all(mask):
                keep = mask.tolist()
                if any(keep):
                    starts = [0] + tgt_l.cumsum(0).tolist()[:-1]
                    ends = tgt_l.cumsum(0).tolist()
                    targets = torch.cat([targets[a:b] for a, b, ok in zip(starts, ends, keep) if ok], 0)
                    il, tl = il[mask], tl[mask]
            if len(il) > 0:
                loss = crit(logits.log_softmax(2), targets, il, tl)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
                opt.step()
                tot_loss += loss.item()
        sched.step()
        model.eval()
        with torch.no_grad():
            ep_preds = [dec(model(prep(p).to(dev)), i2c)[0] for p, _ in val_rows]
        ep_cer = cer(ep_preds, v_refs)
        print(f"Epoch {ep:02d}/10; Loss={tot_loss / max(1, len(loader)):.4f}; Val CER={ep_cer:.4f}")
        if ep_cer < best_cer:
            best_cer = ep_cer
            torch.save({"model_state": model.state_dict(), "num_classes": n_cls, "val_cer": ep_cer, "epoch": ep}, OUT_CKPT)
            print(f"  - improved checkpoint: {OUT_CKPT.name} (CER={ep_cer:.4f})")

    print(f"Done. Best Val CER: {best_cer:.4f} (v7 baseline: {base_cer:.4f})")

if __name__ == "__main__":
    main()
