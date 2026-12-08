import csv
import math
from pathlib import Path
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from PIL import Image
from torchvision import transforms

ROOT = Path(r"C:\Satbara_OCR_Project")
SYN_CSV = ROOT / "synthetic_satbara_crops" / "synthetic_train.csv"
REAL_TRAIN_CSV = ROOT / "04_checkpoints" / "train_crops_v7.csv"
VAL_CSV = ROOT / "04_checkpoints" / "val_crops_v2.csv"
BASE_CHECKPOINT = ROOT / "04_checkpoints" / "crnn_satbara_step5_v7_best.pt"
OUT_CHECKPOINT = ROOT / "04_checkpoints" / "crnn_satbara_v10_syn_best.pt"

BATCH_SIZE = 32
EPOCHS = 20
LR = 3e-5
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
TARGET_H = 48
MAX_W = 640


def resolve_path(p_str: str) -> Path:
    p = Path(p_str)
    if p.is_absolute() and p.exists():
        return p
    for base in (ROOT, ROOT / "04_checkpoints"):
        if (base / p).exists():
            return base / p
    return p


def load_dataset_rows():
    train_rows, val_rows = [], []
    if SYN_CSV.exists():
        with SYN_CSV.open("r", encoding="utf-8") as f:
            for r in csv.DictReader(f):
                p = resolve_path(r["image_path"])
                if p.exists():
                    train_rows.append((p, r["label"]))

    if REAL_TRAIN_CSV.exists():
        with REAL_TRAIN_CSV.open("r", encoding="utf-8-sig") as f:
            for r in csv.DictReader(f):
                p = resolve_path(r.get("img_path") or r.get("image_path") or "")
                lbl = (r.get("label") or r.get("text") or "").strip()
                if p.exists() and lbl:
                    train_rows.append((p, lbl))

    if VAL_CSV.exists():
        with VAL_CSV.open("r", encoding="utf-8-sig") as f:
            for r in csv.DictReader(f):
                p = resolve_path(r.get("img_path") or r.get("image_path") or "")
                lbl = (r.get("label") or r.get("text") or "").strip()
                if p.exists() and lbl:
                    val_rows.append((p, lbl))

    return train_rows, val_rows


def build_charset(rows):
    chars = set()
    for _, lbl in rows:
        chars.update(lbl)
    chars = sorted(list(chars))
    char2idx = {c: i + 1 for i, c in enumerate(chars)}  # 0 reserved for CTC blank
    idx2char = {i + 1: c for i, c in enumerate(chars)}
    return char2idx, idx2char


class OCRDataset(Dataset):
    def __init__(self, samples, char2idx):
        self.samples = samples
        self.char2idx = char2idx

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        img_path, text = self.samples[idx]
        with Image.open(img_path) as raw_im:
            im = raw_im.convert("L")
            w, h = im.size
            scale = TARGET_H / max(1, h)
            new_w = max(16, min(MAX_W, int(round(w * scale))))
            im = im.resize((new_w, TARGET_H), Image.Resampling.BILINEAR)

            pad_im = Image.new("L", (MAX_W, TARGET_H), color=255)
            pad_im.paste(im, (0, 0))

        tensor_img = transforms.ToTensor()(pad_im)  # (1, 48, 640)
        tensor_img = (tensor_img - 0.5) / 0.5

        label_indices = [self.char2idx.get(c, 0) for c in text if c in self.char2idx]
        return tensor_img, torch.tensor(label_indices, dtype=torch.long), len(label_indices), new_w


def collate_fn(batch):
    imgs, labels, label_lengths, img_widths = zip(*batch)
    imgs = torch.stack(imgs, 0)
    flat_labels = torch.cat(labels)
    label_lengths = torch.tensor(label_lengths, dtype=torch.long)
    input_lengths = torch.tensor([max(1, w // 4) for w in img_widths], dtype=torch.long)
    return imgs, flat_labels, input_lengths, label_lengths


class BiLSTMBlock(nn.Module):
    def __init__(self, inp, hidden):
        super().__init__()
        self.lstm = nn.LSTM(inp, hidden, bidirectional=True, batch_first=True)
    def forward(self, x):
        out, _ = self.lstm(x)
        return out


class CRNN(nn.Module):
    def __init__(self, num_classes):
        super().__init__()
        self.cnn = nn.Sequential(
            nn.Conv2d(1, 64, 3, 1, 1), nn.ReLU(True), nn.MaxPool2d(2, 2),
            nn.Conv2d(64, 128, 3, 1, 1), nn.ReLU(True), nn.MaxPool2d(2, 2),
            nn.Conv2d(128, 256, 3, 1, 1), nn.BatchNorm2d(256), nn.ReLU(True),
            nn.Conv2d(256, 256, 3, 1, 1), nn.ReLU(True), nn.MaxPool2d((2, 1), (2, 1)),
            nn.Conv2d(256, 512, 3, 1, 1), nn.BatchNorm2d(512), nn.ReLU(True),
            nn.Conv2d(512, 512, 3, 1, 1), nn.ReLU(True), nn.MaxPool2d((2, 1), (2, 1)),
            nn.Conv2d(512, 512, 2, 1, 0), nn.BatchNorm2d(512), nn.ReLU(True)
        )
        self.rnn = nn.Sequential(BiLSTMBlock(512, 256), BiLSTMBlock(512, 256))
        self.fc = nn.Linear(512, num_classes)

    def forward(self, x):
        features = self.cnn(x)  # (B, 512, H', W')
        features = torch.nn.functional.adaptive_avg_pool2d(features, (1, features.size(3))).squeeze(2).permute(0, 2, 1)  # (B, W', 512)
        out = self.rnn(features)
        logits = self.fc(out)  # (B, W', num_classes)
        return logits.permute(1, 0, 2)  # (T, B, C) for CTC


def decode_ctc(logits, idx2char):
    preds = logits.argmax(dim=2).permute(1, 0).tolist()
    decoded = []
    for line in preds:
        res = []
        prev = 0
        for idx in line:
            if idx != 0 and idx != prev:
                res.append(idx2char.get(idx, ""))
            prev = idx
        decoded.append("".join(res))
    return decoded


def compute_cer(preds, targets):
    total_edits, total_chars = 0, 0
    for p, t in zip(preds, targets):
        dp = [[0] * (len(t) + 1) for _ in range(len(p) + 1)]
        for i in range(len(p) + 1):
            dp[i][0] = i
        for j in range(len(t) + 1):
            dp[0][j] = j
        for i in range(1, len(p) + 1):
            for j in range(1, len(t) + 1):
                cost = 0 if p[i - 1] == t[j - 1] else 1
                dp[i][j] = min(dp[i - 1][j] + 1, dp[i][j - 1] + 1, dp[i - 1][j - 1] + cost)
        total_edits += dp[len(p)][len(t)]
        total_chars += max(1, len(t))
    return total_edits / max(1, total_chars)


def main():
    train_rows, val_rows = load_dataset_rows()
    char2idx, idx2char = build_charset(train_rows + val_rows)

    train_ds = OCRDataset(train_rows, char2idx)
    val_ds = OCRDataset(val_rows, char2idx)

    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True, collate_fn=collate_fn)
    val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False, collate_fn=collate_fn)

    num_classes = len(char2idx) + 1
    model = CRNN(num_classes=num_classes).to(DEVICE)

    if BASE_CHECKPOINT.exists():
        try:
            state = torch.load(BASE_CHECKPOINT, map_location=DEVICE)
            if isinstance(state, dict) and 'model_state' in state:
                state = state['model_state']
            model.load_state_dict(state, strict=False)
            print(f'Loaded baseline checkpoint: {BASE_CHECKPOINT.name}')
        except Exception as e:
            print(f'Starting fresh training (checkpoint load note: {e})')

    criterion = nn.CTCLoss(blank=0, zero_infinity=True)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=1e-4)

    best_cer = 0.3089
    print(f'Training started on {DEVICE} for {EPOCHS} epochs...')

    for epoch in range(1, EPOCHS + 1):
        model.train()
        train_loss = 0.0
        for imgs, labels, input_lengths, label_lengths in train_loader:
            imgs = imgs.to(DEVICE)
            labels = labels.to(DEVICE)
            optimizer.zero_grad()
            logits = model(imgs)
            max_t = logits.size(0)
            in_lens = torch.clamp(input_lengths, min=1, max=max_t).to(torch.long)
            tgt_lens = torch.clamp(label_lengths, min=1, max=max_t).to(torch.long)
            valid = tgt_lens <= in_lens
            if not torch.all(valid):
                keep = valid.tolist()
                if any(keep):
                    starts = [0] + label_lengths.cumsum(0).tolist()[:-1]
                    ends = label_lengths.cumsum(0).tolist()
                    kept_chunks = [labels[a:b] for a, b, ok in zip(starts, ends, keep) if ok]
                    labels = torch.cat(kept_chunks, 0) if kept_chunks else labels[:0]
                    in_lens = in_lens[valid]
                    tgt_lens = tgt_lens[valid]
            log_probs = logits.log_softmax(2)
            loss = criterion(log_probs, labels, in_lens, tgt_lens) if len(in_lens) > 0 else torch.tensor(0.0, device=DEVICE, requires_grad=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()
            train_loss += loss.item()

        model.eval()
        val_preds = []
        with torch.no_grad():
            for imgs, labels, input_lengths, label_lengths in val_loader:
                imgs = imgs.to(DEVICE)
                logits = model(imgs)
                val_preds.extend(decode_ctc(logits, idx2char))

        val_targets = [lbl for _, lbl in val_rows]
        val_cer = compute_cer(val_preds, val_targets)
        avg_loss = train_loss / max(1, len(train_loader))
        print(f'Epoch {epoch:02d}/{EPOCHS:02d} | Train Loss: {avg_loss:.4f} | Val CER: {val_cer:.4f}')

        if val_cer < best_cer:
            best_cer = val_cer
            torch.save({
                'model_state': model.state_dict(),
                'char2idx': char2idx,
                'idx2char': idx2char,
                'val_cer': val_cer,
            }, OUT_CHECKPOINT)
            print(f'  -> Saved new best checkpoint: {OUT_CHECKPOINT.name} (Val CER: {val_cer:.4f})')

    print('\n--- Training Task Complete ---')
    print(f'Best Validation CER achieved: {best_cer:.4f} (Target baseline was 0.3089)')
    if OUT_CHECKPOINT.exists():
        print(f'Checkpoint saved cleanly at: {OUT_CHECKPOINT}')
    else:
        print('No checkpoint saved because baseline CER of 0.3089 was not beaten. Baseline v7 remains active.')


if __name__ == '__main__':
    main()
