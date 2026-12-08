import csv, json, sys, cv2, torch, torch.nn as nn, torch.nn.functional as F
from pathlib import Path
from torch.utils.data import Dataset, DataLoader
sys.path.insert(0, r"C:\Satbara_OCR_Project")
from run_v7_finetune import SatbaraCRNN, prep_48_exp, ctc_decode

ROOT = Path(r"C:\Satbara_OCR_Project")
CKPT = ROOT / "04_checkpoints" / "crnn_satbara_step5_v7_best.pt"
VOCAB = ROOT / "04_checkpoints" / "vocab_v2.json"
FOLDS = ROOT / "synthetic_satbara_crops" / "real_crops_folds.csv"
TRAIN_SYN = ROOT / "synthetic_satbara_crops" / "synthetic_train.csv"
TRAIN_REAL = ROOT / "04_checkpoints" / "train_crops_v7.csv"
VAL_CSV = ROOT / "04_checkpoints" / "val_crops_v2.csv"
OUT_CKPT = ROOT / "04_checkpoints" / "crnn_satbara_v10_syn_best.pt"

def res_img(p_str):
    p = Path(p_str)
    if p.exists(): return p
    for b in (ROOT, ROOT / "synthetic_satbara_crops", ROOT / "04_checkpoints"):
        if (b / p).exists(): return b / p
        if (b / p.name).exists(): return b / p.name
    return p

def load_rows(csv_path, keys=("label", "text")):
    if not csv_path.exists(): return []
    out = []
    for r in csv.DictReader(csv_path.open("r", encoding="utf-8-sig")):
        p = res_img(r.get("img_path") or r.get("image_path") or "")
        lbl = next(((r.get(k) or "").strip() for k in keys if (r.get(k) or "").strip()), "")
        if p.exists() and lbl: out.append((p, lbl))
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
        ed += dp[len(p)][len(t)]; tot += max(1, len(t))
    return ed / max(1, tot)

class CropSet(Dataset):
    def __init__(self, rows, c2i, n_cls):
        self.items = []
        cnn = SatbaraCRNN(n_cls).cnn.eval()
        for p, txt in rows:
            ids = [c2i[c] for c in txt if c in c2i]
            g = cv2.imread(str(p), cv2.IMREAD_GRAYSCALE)
            if not ids or g is None: continue
            t = prep_48_exp(g, pad_x=24, smart_interp=True, augment=False)
            if t is None: continue
            with torch.no_grad(): fw = int(cnn(t.unsqueeze(0)).shape[-1])
            if fw >= len(ids): self.items.append((t, torch.tensor(ids, dtype=torch.long), txt, fw))
    def __len__(self): return len(self.items)
    def __getitem__(self, i): return self.items[i]

def collate_fn(b):
    xs, ys, ts, fws = zip(*b)
    mw = max(x.shape[-1] for x in xs)
    pad = [F.pad(x, (0, mw - x.shape[-1]), value=1.0) if x.shape[-1] < mw else x for x in xs]
    return torch.stack(pad, 0), torch.cat(ys, 0), torch.tensor([len(t) for t in ys], dtype=torch.long), list(ts), torch.tensor(fws, dtype=torch.long)

def eval_rows(m, rows, c2i, i2c, blank, n_cls, dev):
    ds = CropSet(rows, c2i, n_cls)
    if not ds: return 1.0, 0
    ps, ts = [], []
    m.eval()
    with torch.no_grad():
        for xs, _, _, txts, _ in DataLoader(ds, batch_size=32, shuffle=False, collate_fn=collate_fn):
            ps.extend(ctc_decode(m(xs.to(dev)), i2c, blank=blank)); ts.extend(txts)
    return cer(ps, ts), len(ts)

def main():
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    v = json.loads(VOCAB.read_text(encoding="utf-8"))
    c2i = {str(k): int(val) for k, val in v["char_to_idx"].items()}
    i2c = {int(k): str(val) for k, val in v["idx_to_char"].items()}
    blank = int(v.get("blank_idx", 0))
    ck = torch.load(CKPT, map_location=dev)
    n_cls = int(ck.get("num_classes", 107))
    base_cer = float(ck.get("val_cer", 0.308868501529052))
    m = SatbaraCRNN(n_cls).to(dev); m.load_state_dict(ck["model_state"], strict=True)
    val_rows = load_rows(VAL_CSV)
    v_cer, n_val = eval_rows(m, val_rows, c2i, i2c, blank, n_cls, dev)
    print(f"Verified v7 on val_crops_v2.csv (n={n_val}); CER={v_cer:.4f}; baseline={base_cer:.4f}")
    by_f = {}
    for r in csv.DictReader(FOLDS.open("r", encoding="utf-8-sig")) if FOLDS.exists() else []:
        by_f.setdefault(r.get("fold", "?"), []).append((res_img(r.get("img_path") or ""), (r.get("label") or "").strip()))
    for f in sorted(by_f):
        fc, fn = eval_rows(m, by_f[f], c2i, i2c, blank, n_cls, dev)
        print(f"Fold {f} (n={fn}); CER={fc:.4f}")
    tr_rows = load_rows(TRAIN_SYN) + (load_rows(TRAIN_REAL) * 3)
    loader = DataLoader(CropSet(tr_rows, c2i, n_cls), batch_size=32, shuffle=True, collate_fn=collate_fn)
    crit = nn.CTCLoss(blank=blank, zero_infinity=True)
    opt = torch.optim.AdamW(m.parameters(), lr=2e-5, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=10)
    best_cer = v_cer
    for ep in range(1, 11):
        m.train(); tot = 0.0
        for xs, tgts, tl, _, il in loader:
            xs, tgts = xs.to(dev), tgts.to(dev); opt.zero_grad(); lp = m(xs)
            il_c = torch.clamp(il, min=1, max=lp.size(0)); tl_c = torch.clamp(tl, min=1, max=lp.size(0))
            ok = tl_c <= il_c
            if not torch.all(ok) and any(ok.tolist()):
                st = [0] + tl.cumsum(0).tolist()[:-1]; en = tl.cumsum(0).tolist()
                tgts = torch.cat([tgts[a:b] for a, b, k in zip(st, en, ok.tolist()) if k], 0)
                il_c, tl_c = il_c[ok], tl_c[ok]
            if len(il_c) > 0:
                loss = crit(lp, tgts, il_c, tl_c); loss.backward()
                torch.nn.utils.clip_grad_norm_(m.parameters(), 5.0); opt.step(); tot += loss.item()
        sched.step()
        ec, _ = eval_rows(m, val_rows, c2i, i2c, blank, n_cls, dev)
        print(f"Epoch {ep:02d}/10; Loss={tot/max(1, len(loader)):.4f}; Val CER={ec:.4f}")
        if ec < best_cer:
            best_cer = ec
            torch.save({"model_state": m.state_dict(), "num_classes": n_cls, "val_cer": ec, "epoch": ep}, OUT_CKPT)
            print(f"  - improved checkpoint: {OUT_CKPT.name} (CER={ec:.4f})")
    print(f"Done. Best Val CER: {best_cer:.4f} (v7 baseline: {base_cer:.4f})")

if __name__ == "__main__":
    main()
