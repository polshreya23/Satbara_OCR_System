import json
import math
from pathlib import Path
import cv2
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader

ROOT = Path(r"C:\Satbara_OCR_Project")
CKPT_DIR = ROOT / "04_checkpoints"
TRAIN_V6 = CKPT_DIR / "train_crops_v6.csv"
TRAIN_V7 = CKPT_DIR / "train_crops_v7.csv"
VAL_CSV = CKPT_DIR / "val_crops_v2.csv"
CAND_CSV = CKPT_DIR / "v7_candidates_to_label.csv"
VOCAB_PATH = CKPT_DIR / "vocab_v2.json"
INIT_CKPT = CKPT_DIR / "crnn_satbara_step5_best.pt"
OUT_BEST_V7 = CKPT_DIR / "crnn_satbara_step5_v7_best.pt"

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Using device:", device, "| GPU:", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU")

# Verified unique Marathi single-line labels read directly from v7_candidates.png
# (Duplicates #02, #05, #07, #09-#13, #16-#17, #20 are excluded so we do not add duplicate crops.)
VERIFIED_V7_LABELS = {
    "v7_cand_01_doc100_pg2.png": "arashtra.gov.in (",
    "v7_cand_03_doc1_pg2.png": "नलाईन अर्जासोबत",
    "v7_cand_04_doc18_pg2.png": "महत्वाची सूचना -:",
    "v7_cand_06_doc18_pg2.png": "या मध्ये चूक अथवा",
    "v7_cand_08_doc1_pg1.png": "७/१२ माहिती (7/12 Details)",
    "v7_cand_14_doc100_pg1.png": "नगर विभाग",
    "v7_cand_15_doc106_pg1.png": "नाही(No)",
    "v7_cand_18_doc10_pg2.png": ".india.gov.in/)",
    "v7_cand_19_doc1_pg1.png": "गाव :- सौंदळी हिरापूर ( 532892 )",
}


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


def prep_48_exp(gray: np.ndarray, pad_x: int = 24, smart_interp: bool = True, augment: bool = False):
    if gray.ndim == 3:
        gray = cv2.cvtColor(gray, cv2.COLOR_BGR2GRAY)
    h, w = gray.shape[:2]
    if h == 0 or w == 0:
        return None
    if augment and np.random.rand() < 0.4:
        alpha = float(np.random.uniform(0.92, 1.08))
        beta = float(np.random.uniform(-8, 8))
        gray = np.clip(gray.astype(np.float32) * alpha + beta, 0, 255).astype(np.uint8)
    scale = 48.0 / float(h)
    new_w = max(16, int(round(w * scale)))
    interp = (cv2.INTER_CUBIC if scale > 1.0 else cv2.INTER_AREA) if smart_interp else cv2.INTER_AREA
    resized = cv2.resize(gray, (new_w, 48), interpolation=interp)
    padded = cv2.copyMakeBorder(resized, 0, 0, pad_x, pad_x, cv2.BORDER_CONSTANT, value=255)
    tensor = torch.from_numpy(padded.astype(np.float32) / 255.0).unsqueeze(0)
    return (tensor - 0.5) / 0.5


def build_train_v7(char_to_idx: dict) -> pd.DataFrame:
    df_base = pd.read_csv(TRAIN_V6 if TRAIN_V6.exists() else CKPT_DIR / "train_crops_v5.csv", encoding="utf-8-sig").fillna("")
    img_col = "img_path" if "img_path" in df_base.columns else df_base.columns[0]
    lbl_col = "label" if "label" in df_base.columns else df_base.columns[1]

    # Also pick up any extra labels the user manually entered into v7_candidates_to_label.csv
    merged_labels = dict(VERIFIED_V7_LABELS)
    if CAND_CSV.exists():
        cdf = pd.read_csv(CAND_CSV, encoding="utf-8-sig").fillna("")
        for _, r in cdf.iterrows():
            cname = str(r.get("crop_name", "")).strip()
            user_lbl = str(r.get("verified_marathi_label", "")).strip()
            if cname and user_lbl:
                merged_labels[cname] = user_lbl

    # Only include Marathi/Devanagari-primary crops that have characters in vocab_v2.json
    added_rows = []
    skipped_non_marathi = []
    for cname, lbl in merged_labels.items():
        has_dev = any("ऀ" <= ch <= "ॿ" for ch in lbl)
        if not has_dev:
            skipped_non_marathi.append((cname, lbl))
            continue
        in_vocab = [ch for ch in lbl if ch in char_to_idx]
        if not in_vocab:
            continue
        matches = list(ROOT.rglob(cname))
        if matches:
            added_rows.append({img_col: str(matches[0]), lbl_col: lbl})

    if skipped_non_marathi:
        print("Skipped non-Devanagari URL/English candidates from Marathi v7 set:", [x[0] for x in skipped_non_marathi])

    df_add = pd.DataFrame(added_rows) if added_rows else pd.DataFrame(columns=[img_col, lbl_col])
    df_v7 = pd.concat([df_base, df_add], ignore_index=True).drop_duplicates(subset=[img_col]).reset_index(drop=True)
    df_v7.to_csv(TRAIN_V7, index=False, encoding="utf-8-sig")
    print(f"Saved {TRAIN_V7.name}: {len(df_v7)} total rows (added {len(added_rows)} unique Marathi crops over {len(df_base)} base rows)")
    return df_v7


class CropDataset(Dataset):
    def __init__(self, df: pd.DataFrame, char_to_idx: dict, num_classes: int, augment: bool = False):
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
                feat_w = int(tmp_cnn(t.unsqueeze(0)).shape[-1])
            if feat_w >= len(ids):
                self.samples.append((p, txt, ids, feat_w))

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        p, txt, ids, feat_w = self.samples[idx]
        gray = cv2.imread(p, cv2.IMREAD_GRAYSCALE)
        img = prep_48_exp(gray, pad_x=24, smart_interp=True, augment=self.augment)
        return img, torch.tensor(ids, dtype=torch.long), txt, Path(p).name, feat_w


def collate_ctc(batch):
    imgs, targets, texts, names, feat_ws = zip(*batch)
    max_w = max(im.shape[-1] for im in imgs)
    padded = [
        torch.nn.functional.pad(im, (0, max_w - im.shape[-1]), value=1.0) if im.shape[-1] < max_w else im
        for im in imgs
    ]
    return (
        torch.stack(padded, dim=0),
        torch.cat(targets, dim=0),
        torch.tensor([len(t) for t in targets], dtype=torch.long),
        list(texts),
        list(names),
        torch.tensor(feat_ws, dtype=torch.long),
    )


def ctc_decode(log_probs: torch.Tensor, idx_to_char: dict, blank: int = 0):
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
    if a == b:
        return 0
    if not a:
        return len(b)
    if not b:
        return len(a)
    dp = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        prev_d = dp[0]
        dp[0] = i
        for j, cb in enumerate(b, 1):
            temp = dp[j]
            dp[j] = min(dp[j] + 1, dp[j - 1] + 1, prev_d + (0 if ca == cb else 1))
            prev_d = temp
    return dp[-1]


def word_error_rate(preds: list, gts: list) -> float:
    err, tot = 0, 0
    for p, g in zip(preds, gts):
        pw = p.strip().split()
        gw = g.strip().split()
        tot += max(1, len(gw))
        # Word-level Levenshtein
        if pw == gw:
            continue
        dp = list(range(len(gw) + 1))
        for i, wa in enumerate(pw, 1):
            prev_d = dp[0]
            dp[0] = i
            for j, wb in enumerate(gw, 1):
                temp = dp[j]
                dp[j] = min(dp[j] + 1, dp[j - 1] + 1, prev_d + (0 if wa == wb else 1))
                prev_d = temp
        err += dp[-1]
    return err / max(1, tot)


def has_nonfinite_params(mdl: nn.Module) -> bool:
    return any(not torch.isfinite(p).all() for p in mdl.parameters())


def eval_model(mdl, loader, idx_to_char: dict, blank_idx: int):
    mdl.eval()
    preds, gts = [], []
    with torch.no_grad():
        for x, _, _, texts, _, _ in loader:
            x = x.to(device)
            if not torch.isfinite(x).all():
                return float("nan"), float("nan"), float("nan"), preds, gts
            log_probs = mdl(x)
            if not torch.isfinite(log_probs).all():
                return float("nan"), float("nan"), float("nan"), preds, gts
            preds.extend(ctc_decode(log_probs, idx_to_char, blank=blank_idx))
            gts.extend(texts)
    cer = sum(lev(p, g) for p, g in zip(preds, gts)) / max(1, sum(max(1, len(g)) for g in gts))
    wer = word_error_rate(preds, gts)
    acc = sum(1 for p, g in zip(preds, gts) if p.strip() == g.strip()) / max(1, len(gts))
    return cer, wer, acc, preds, gts


def main(epochs: int = 18):
    torch.manual_seed(42)
    np.random.seed(42)

    vocab_data = json.loads(VOCAB_PATH.read_text(encoding="utf-8"))
    char_to_idx = vocab_data.get("char_to_idx", {})
    idx_to_char = {int(k): v for k, v in vocab_data.get("idx_to_char", {}).items()}
    if not idx_to_char and char_to_idx:
        idx_to_char = {int(v): k for k, v in char_to_idx.items()}
    blank_idx = int(vocab_data.get("blank_idx", 0))
    num_classes = int(
        vocab_data.get("num_classes")
        or max(max(idx_to_char.keys(), default=0) + 1, len(char_to_idx) + 1)
    )

    df_v7 = build_train_v7(char_to_idx)
    train_ds = CropDataset(df_v7, char_to_idx, num_classes, augment=True)
    val_ds = CropDataset(pd.read_csv(VAL_CSV, encoding="utf-8-sig").fillna(""), char_to_idx, num_classes, augment=False)

    train_loader = DataLoader(train_ds, batch_size=16, shuffle=True, collate_fn=collate_ctc)
    val_loader = DataLoader(val_ds, batch_size=16, shuffle=False, collate_fn=collate_ctc)

    model = SatbaraCRNN(num_classes).to(device)
    init_ckpt = torch.load(str(INIT_CKPT), map_location=device)
    model.load_state_dict(init_ckpt["model_state"], strict=True)

    base_cer, base_wer, base_acc, _, _ = eval_model(model, val_loader, idx_to_char, blank_idx)
    print(f"Baseline (crnn_satbara_step5_best.pt) -> val_CER={base_cer:.4f}, val_WER={base_wer:.4f}, val_acc={base_acc:.4f}")

    criterion = nn.CTCLoss(blank=blank_idx, zero_infinity=True)
    head_params = [p for n, p in model.named_parameters() if n.startswith("fc.")]
    head_ids = {id(p) for p in head_params}
    base_params = [p for p in model.parameters() if id(p) not in head_ids]

    optimizer = torch.optim.AdamW([
        {"params": base_params, "lr": 1e-5, "weight_decay": 1e-4},
        {"params": head_params, "lr": 2e-5, "weight_decay": 1e-4},
    ])
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-6)

    best_cer = base_cer
    best_wer = base_wer
    best_acc = base_acc

    for epoch in range(1, epochs + 1):
        model.train()
        tr_loss_sum = 0.0
        valid_batches = 0
        skipped_batches = 0

        for batch_idx, (x, targets, target_lens, texts, names, feat_ws) in enumerate(train_loader, 1):
            x, targets, target_lens = x.to(device), targets.to(device), target_lens.to(device)
            if not torch.isfinite(x).all():
                skipped_batches += 1
                continue

            log_probs = model(x)
            if not torch.isfinite(log_probs).all():
                skipped_batches += 1
                continue

            T_len = int(log_probs.shape[0])
            input_lens = torch.full((x.shape[0],), T_len, dtype=torch.long, device=device)

            bad = [
                i for i in range(x.shape[0])
                if int(input_lens[i].item()) < int(target_lens[i].item())
            ]
            if bad:
                skipped_batches += 1
                details = [
                    f"{names[i]}(in={int(input_lens[i].item())},feat_w={int(feat_ws[i].item())},tgt={int(target_lens[i].item())},gt={texts[i]!r})"
                    for i in bad
                ]
                print(f"[WARN][Epoch {epoch:02d} Batch {batch_idx:02d}] CTC length mismatch; skipping batch: {details}")
                continue

            optimizer.zero_grad(set_to_none=True)
            loss = criterion(log_probs, targets, input_lens, target_lens)
            if not torch.isfinite(loss):
                skipped_batches += 1
                print(f"[WARN][Epoch {epoch:02d} Batch {batch_idx:02d}] Non-finite loss; skipping batch.")
                continue

            loss.backward()
            grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            if not torch.isfinite(grad_norm):
                skipped_batches += 1
                optimizer.zero_grad(set_to_none=True)
                print(f"[WARN][Epoch {epoch:02d} Batch {batch_idx:02d}] Non-finite grad norm; skipping step.")
                continue

            optimizer.step()
            if has_nonfinite_params(model):
                raise RuntimeError(f"[ERROR][Epoch {epoch:02d} Batch {batch_idx:02d}] Non-finite parameter after step.")

            tr_loss_sum += float(loss.item())
            valid_batches += 1

        scheduler.step()
        avg_loss = (tr_loss_sum / valid_batches) if valid_batches > 0 else float("nan")

        val_cer, val_wer, val_acc, _, _ = eval_model(model, val_loader, idx_to_char, blank_idx)
        saved_flag = ""
        if math.isfinite(val_cer) and val_cer < best_cer:
            best_cer = val_cer
            best_wer = val_wer
            best_acc = val_acc
            torch.save({
                "model_state": model.state_dict(),
                "num_classes": num_classes,
                "vocab_path": str(VOCAB_PATH),
                "val_cer": best_cer,
                "val_wer": best_wer,
                "val_acc": best_acc,
                "epoch": epoch,
            }, str(OUT_BEST_V7))
            saved_flag = " <-- saved v7 best"

        if epoch % 3 == 0 or epoch == 1 or saved_flag or skipped_batches > 0:
            loss_str = f"{avg_loss:.4f}" if math.isfinite(avg_loss) else "nan"
            cer_str = f"{val_cer:.4f}" if math.isfinite(val_cer) else "nan"
            wer_str = f"{val_wer:.4f}" if math.isfinite(val_wer) else "nan"
            acc_str = f"{val_acc:.4f}" if math.isfinite(val_acc) else "nan"
            print(
                f"Epoch {epoch:02d}/{epochs:02d} | loss={loss_str} | val_CER={cer_str} | "
                f"val_WER={wer_str} | val_acc={acc_str} | valid={valid_batches} | skipped={skipped_batches}{saved_flag}"
            )

    print(
        f"\nFinished v7 fine-tune | Best val_CER: {best_cer:.4f} (baseline {base_cer:.4f}) | "
        f"val_WER: {best_wer:.4f} | val_acc: {best_acc:.4f}"
    )


if __name__ == "__main__":
    main(epochs=18)
