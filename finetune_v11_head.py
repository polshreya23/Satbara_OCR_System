import csv, json, sys, cv2, torch
import torch.nn as nn
from pathlib import Path
sys.path.insert(0, r"C:\Satbara_OCR_Project")
from run_v7_finetune import SatbaraCRNN, prep_48_exp, ctc_decode
ROOT = Path(r"C:\Satbara_OCR_Project")
V7_CKPT = ROOT / "04_checkpoints/crnn_satbara_step5_v7_best.pt"
OUT_CKPT = ROOT / "04_checkpoints/crnn_satbara_v11_head_best.pt"
VOCAB = ROOT / "04_checkpoints/vocab_v2.json"
TR_CSV = ROOT / "04_checkpoints/train_crops_v11_real.csv"
VAL_CSV = ROOT / "04_checkpoints/val_crops_v2.csv"
def cer(preds, gts):
    tot_ed = tot_c = 0
    for a, b in zip(preds, gts):
        dp = list(range(len(b)+1))
        for i, ca in enumerate(a, 1):
            ndp = [i]
            for j, cb in enumerate(b, 1):
                ndp.append(min(ndp[-1]+1, dp[j]+1, dp[j-1]+(0 if ca==cb else 1)))
            dp = ndp
        tot_ed += dp[-1]; tot_c += max(1, len(b))
    return tot_ed / max(1, tot_c)
def res_p(s):
    p0 = Path(s)
    for c in [p0, ROOT / p0, ROOT / "02_gold_dataset/crops" / p0.name, ROOT / "02_crops_165pdfs_pool" / p0.name, ROOT / "04_checkpoints" / p0.name, ROOT / "synthetic_satbara_crops" / p0.name]:
        if c.exists(): return c
    return p0
def load_rows(p, c2i):
    out = []
    for r in csv.DictReader(p.open("r", encoding="utf-8-sig")):
        raw = (r.get("img_path") or r.get("crop_path") or r.get("image_path") or "").strip()
        lbl = (r.get("label") or r.get("text") or "").strip()
        if not raw or not lbl: continue
        ip = res_p(raw)
        if ip.exists() and all(c in c2i for c in lbl):
            out.append((ip, lbl, [c2i[c] for c in lbl]))
    return out
def freeze_cnn(model):
    for name, param in model.named_parameters():
        is_seq = any(k in name.lower() for k in ["rnn", "lstm", "gru", "fc", "linear", "proj", "head", "classifier"])
        param.requires_grad = is_seq
    trainable = [n for n, p in model.named_parameters() if p.requires_grad]
    print("Trainable params:", sum(p.numel() for p in model.parameters() if p.requires_grad), "layers:", trainable)
def eval_m(m, rows, i2c, blank, dev):
    m.eval(); preds, gts = [], []
    with torch.no_grad():
        for ip, lbl, _ in rows:
            g = cv2.imread(str(ip), cv2.IMREAD_GRAYSCALE)
            t = prep_48_exp(g, pad_x=24, smart_interp=True, augment=False).unsqueeze(0).to(dev)
            preds.append(ctc_decode(m(t), i2c, blank=blank)[0]); gts.append(lbl)
    return cer(preds, gts)
def main():
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    v = json.loads(VOCAB.read_text(encoding="utf-8"))
    c2i = {str(k): int(val) for k, val in v["char_to_idx"].items()}
    i2c = {int(k): str(val) for k, val in v["idx_to_char"].items()}
    blank = int(v.get("blank_idx", 0)); n_cls = int(v.get("num_classes") or max(i2c.keys()) + 1)
    ck = torch.load(V7_CKPT, map_location=dev)
    m = SatbaraCRNN(n_cls).to(dev)
    m.load_state_dict(ck["model_state"] if isinstance(ck, dict) and "model_state" in ck else ck, strict=True)
    freeze_cnn(m)
    tr_rows = load_rows(TR_CSV, c2i); val_rows = load_rows(VAL_CSV, c2i)
    base_cer = eval_m(m, val_rows, i2c, blank, dev)
    print(f"Baseline V7 val_CER: {base_cer:.4f} (tr_n={len(tr_rows)}, val_n={len(val_rows)})")
    best_cer = base_cer; saved = False; bs = 8
    opt = torch.optim.AdamW([p for p in m.parameters() if p.requires_grad], lr=3e-5, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=12)
    crit = nn.CTCLoss(blank=blank, zero_infinity=True)
    for ep in range(1, 13):
        m.train(); perm = torch.randperm(len(tr_rows)).tolist(); run_l = 0.0; steps = 0
        for start in range(0, len(perm), bs):
            batch_ids = perm[start:start+bs]
            opt.zero_grad(); b_loss = 0.0; b_cnt = 0
            for idx in batch_ids:
                ip, _, tgt = tr_rows[idx]
                g = cv2.imread(str(ip), cv2.IMREAD_GRAYSCALE)
                t = prep_48_exp(g, pad_x=24, smart_interp=True, augment=True).unsqueeze(0).to(dev)
                logits = m(t); T_len = logits.shape[0]
                if T_len < len(tgt): continue
                loss_i = crit(logits.log_softmax(dim=-1), torch.tensor(tgt, dtype=torch.long, device=dev), torch.tensor([T_len], dtype=torch.long, device=dev), torch.tensor([len(tgt)], dtype=torch.long, device=dev))
                b_loss = b_loss + loss_i; b_cnt += 1
            if b_cnt > 0:
                (b_loss / b_cnt).backward(); nn.utils.clip_grad_norm_(m.parameters(), 5.0); opt.step()
                run_l += float((b_loss / b_cnt).item()); steps += 1
        sched.step()
        v_cer = eval_m(m, val_rows, i2c, blank, dev)
        mark = " *SAVED*" if v_cer < best_cer else ""
        if v_cer < best_cer:
            best_cer = v_cer; saved = True
            torch.save({"model_state": m.state_dict(), "num_classes": n_cls, "val_CER": best_cer, "epoch": ep}, OUT_CKPT)
        print(f"ep={ep:02d} loss={run_l/max(1,steps):.4f} val_CER={v_cer:.4f}{mark}")
    print(f"Done V7_CER={base_cer:.4f} Best_CER={best_cer:.4f} Saved_v11_head={saved}")
if __name__ == "__main__": main()
