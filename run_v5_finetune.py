import json
from pathlib import Path
import cv2
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader

ROOT = Path(r"C:\Satbara_OCR_Project")
CKPT_DIR = ROOT / "04_checkpoints"
TRAIN_V4 = CKPT_DIR / "train_crops_v4.csv"
TRAIN_V5 = CKPT_DIR / "train_crops_v5.csv"
VAL_CSV = CKPT_DIR / "val_crops_v2.csv"
VOCAB_PATH = CKPT_DIR / "vocab_v2.json"
INIT_CKPT = CKPT_DIR / "crnn_satbara_step5_best.pt"
OUT_BEST_V5 = CKPT_DIR / "crnn_satbara_step5_v5_best.pt"

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Using device:", device, "| GPU:", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU")

new_labels = {
    "p165_073_pg1_118.png": "थिलोरी",
    "p165_144_pg1_080.png": "आडुळ खु.",
    "p165_016_pg1_111.png": "आंबेवाडी",
    "p165_158_pg1_098.png": "अकोलेकाटी",
    "p165_086_pg1_092.png": "तेरखेडा",
    "p165_002_pg1_097.png": "अकाईचीवाडी",
    "p165_111_pg1_098.png": "अक्कलकोट",
    "p165_034_pg1_106.png": "सौंदळी हिरापूर",
    "p165_084_pg1_104.png": "अचलपुर",
    "p165_043_pg1_105.png": "टोंगलाबाद",
    "p165_108_pg1_109.png": "बाबासाहेब अशोक शिंदे ( 37/3 ) [ 5]",
    "pdf006_pg1_114.png": "गंगाराम यशवंत शिंदे ( 146 ) [ 312]",
}

df_v4 = pd.read_csv(TRAIN_V4, encoding="utf-8-sig").fillna("")
img_col = "img_path" if "img_path" in df_v4.columns else df_v4.columns[0]
lbl_col = "label" if "label" in df_v4.columns else df_v4.columns[1]

cand_csv = CKPT_DIR / "candidate_crops_v5_clean.csv"
path_lookup = {}
if cand_csv.exists():
    cand_df = pd.read_csv(cand_csv, encoding="utf-8-sig").fillna("")
    path_lookup = dict(zip(cand_df["filename"], cand_df["img_path"]))

for p in ROOT.rglob("*.png"):
    if p.name in new_labels and p.name not in path_lookup:
        path_lookup[p.name] = str(p)

new_rows = []
for fname, label in new_labels.items():
    p_str = path_lookup.get(fname, "")
    if p_str and Path(p_str).exists():
        new_rows.append({img_col: p_str, lbl_col: label})
    else:
        print(f"[WARN] Could not find crop file for {fname}")

df_new = pd.DataFrame(new_rows)
df_v5 = pd.concat([df_v4, df_new], ignore_index=True).drop_duplicates(subset=[img_col]).reset_index(drop=True)
df_v5.to_csv(TRAIN_V5, index=False, encoding="utf-8-sig")
print(f"Merged {len(df_new)} new crops into {TRAIN_V5.name} (Total rows: {len(df_v5)})")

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

def prep_48_exp(gray: np.ndarray, pad_x: int = 24, smart_interp: bool = True, augment: bool = False):
    if gray.ndim == 3:
        gray = cv2.cvtColor(gray, cv2.COLOR_BGR2GRAY)
    h, w = gray.shape[:2]
    if h == 0 or w == 0:
        return None
    if augment and np.random.rand() < 0.4:
        alpha = np.random.uniform(0.92, 1.08)
        beta = np.random.uniform(-8, 8)
        gray = np.clip(gray.astype(np.float32) * alpha + beta, 0, 255).astype(np.uint8)
    scale = 48.0 / float(h)
    new_w = max(16, int(round(w * scale)))
    interp = (cv2.INTER_CUBIC if scale > 1.0 else cv2.INTER_AREA) if smart_interp else cv2.INTER_AREA
    resized = cv2.resize(gray, (new_w, 48), interpolation=interp)
    padded = cv2.copyMakeBorder(resized, 0, 0, pad_x, pad_x, cv2.BORDER_CONSTANT, value=255)
    tensor = torch.from_numpy(padded.astype(np.float32) / 255.0).unsqueeze(0)
    return (tensor - 0.5) / 0.5

class CropDataset(Dataset):
    def __init__(self, df: pd.DataFrame, augment: bool = False):
        self.samples = []
        self.augment = augment
        i_col = "img_path" if "img_path" in df.columns else df.columns[0]
        l_col = "label" if "label" in df.columns else df.columns[1]
        tmp_cnn = SatbaraCRNN(num_classes).cnn.eval()
        for _, r in df.iterrows():
            p = str(r[i_col]).strip()
            txt = str(r[l_col]).strip()
            if not p or not txt or not Path(p).exists():
                continue
            ids = [char_to_idx[ch] for ch in txt if ch in char_to_idx]
            if not ids:
                continue
            gray = cv2.imread(p, cv2.IMREAD_GRAYSCALE)
            if gray is None:
                continue
            t = prep_48_exp(gray, pad_x=24, smart_interp=True, augment=False)
            if t is None:
                continue
            with torch.no_grad():
                feat_w = tmp_cnn(t.unsqueeze(0)).shape[-1]
            if feat_w >= len(ids):
                self.samples.append((p, txt, ids))

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        p, txt, ids = self.samples[idx]
        gray = cv2.imread(p, cv2.IMREAD_GRAYSCALE)
        img = prep_48_exp(gray, pad_x=24, smart_interp=True, augment=self.augment)
        return img, torch.tensor(ids, dtype=torch.long), txt

def collate_ctc(batch):
    imgs, targets, texts = zip(*batch)
    max_w = max(im.shape[-1] for im in imgs)
    padded = [torch.nn.functional.pad(im, (0, max_w - im.shape[-1]), value=1.0) if im.shape[-1] < max_w else im for im in imgs]
    return torch.stack(padded, dim=0), torch.cat(targets, dim=0), torch.tensor([len(t) for t in targets], dtype=torch.long), list(texts)

def ctc_decode(log_probs: torch.Tensor, blank: int = 0):
    pred_ids = log_probs.argmax(dim=-1).permute(1, 0).cpu().tolist()
    out = []
    for seq in pred_ids:
        prev = blank
        chars = []
        for idx in seq:
            if idx != blank and idx != prev:
                ch = idx_to_char.get(int(idx), "")
                if ch:
                    chars.append(ch)
            prev = idx
        out.append("".join(chars))
    return out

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

def eval_model(mdl, loader):
    mdl.eval()
    preds, gts = [], []
    with torch.no_grad():
        for x, _, _, texts in loader:
            preds.extend(ctc_decode(mdl(x.to(device)), blank=blank_idx))
            gts.extend(texts)
    err = sum(lev(p, g) for p, g in zip(preds, gts))
    tot = sum(max(1, len(g)) for g in gts)
    acc = sum(1 for p, g in zip(preds, gts) if p.strip() == g.strip()) / max(1, len(gts))
    return err / max(1, tot), acc, preds, gts

torch.manual_seed(42)
np.random.seed(42)

train_ds = CropDataset(df_v5, augment=True)
val_ds = CropDataset(pd.read_csv(VAL_CSV, encoding="utf-8-sig").fillna(""), augment=False)
train_loader = DataLoader(train_ds, batch_size=16, shuffle=True, collate_fn=collate_ctc)
val_loader = DataLoader(val_ds, batch_size=16, shuffle=False, collate_fn=collate_ctc)

model = SatbaraCRNN(num_classes).to(device)
init_ckpt = torch.load(str(INIT_CKPT), map_location=device)
model.load_state_dict(init_ckpt["model_state"], strict=True)

base_cer, base_acc, _, _ = eval_model(model, val_loader)
print(f"Baseline with exp1 on val_crops_v2.csv -> val_CER={base_cer:.4f}, val_acc={base_acc:.4f}")

criterion = nn.CTCLoss(blank=blank_idx, zero_infinity=True)
head_params = [p for n, p in model.named_parameters() if n.startswith("fc.")]
head_ids = {id(p) for p in head_params}
base_params = [p for p in model.parameters() if id(p) not in head_ids]

optimizer = torch.optim.AdamW([
    {"params": base_params, "lr": 1e-5, "weight_decay": 1e-4},
    {"params": head_params, "lr": 2.5e-5, "weight_decay": 1e-4},
])
epochs = 15
scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-6)

best_cer = base_cer
best_acc = base_acc

for epoch in range(1, epochs + 1):
    model.train()
    tr_loss = 0.0
    for x, targets, target_lens, _ in train_loader:
        x, targets, target_lens = x.to(device), targets.to(device), target_lens.to(device)
        optimizer.zero_grad()
        log_probs = model(x)
        T_len = log_probs.shape[0]
        input_lens = torch.full((x.shape[0],), T_len, dtype=torch.long, device=device)
        if not (input_lens >= target_lens).all():
            continue
        loss = criterion(log_probs, targets, input_lens, target_lens)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        optimizer.step()
        tr_loss += float(loss.item())
    scheduler.step()

    val_cer, val_acc, _, _ = eval_model(model, val_loader)
    saved_flag = ""
    if val_cer < best_cer:
        best_cer = val_cer
        best_acc = val_acc
        torch.save({
            "model_state": model.state_dict(),
            "num_classes": num_classes,
            "vocab_path": str(VOCAB_PATH),
            "val_cer": best_cer,
            "val_acc": best_acc,
            "epoch": epoch,
        }, str(OUT_BEST_V5))
        saved_flag = " <-- saved v5 best"

    if epoch % 3 == 0 or epoch == 1 or saved_flag:
        print(f"Epoch {epoch:02d}/{epochs:02d} | loss={tr_loss/max(1, len(train_loader)):.4f} | val_CER={val_cer:.4f} | val_acc={val_acc:.4f}{saved_flag}")

print(f"\nFinished v5 fine-tune | Best val_CER: {best_cer:.4f} (baseline {base_cer:.4f}) | val_acc: {best_acc:.4f}")
