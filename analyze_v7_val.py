import csv, json, sys, unicodedata, cv2, torch
from pathlib import Path
sys.path.insert(0, r"C:\Satbara_OCR_Project")
from run_v7_finetune import SatbaraCRNN, prep_48_exp, ctc_decode

ROOT = Path(r"C:\Satbara_OCR_Project")
CKPT = ROOT / "04_checkpoints/crnn_satbara_step5_v7_best.pt"
VOCAB = ROOT / "04_checkpoints/vocab_v2.json"
VAL_CSV = ROOT / "04_checkpoints/val_crops_v2.csv"
OUT_JSON = ROOT / "04_checkpoints/v7_val_error_analysis.json"

MATRAS = set("ािीुूेैोौृॅॉॆॊ")
ANUSVARA = set("ंँः")
HALANT = "्"
DIGITS = set("०१२३४५६७८९0123456789")

def edit_ops(a, b):
    n, m = len(a), len(b)
    dp = [[0]*(m+1) for _ in range(n+1)]
    for i in range(n+1): dp[i][0] = i
    for j in range(m+1): dp[0][j] = j
    for i in range(1, n+1):
        for j in range(1, m+1):
            cost = 0 if a[i-1] == b[j-1] else 1
            dp[i][j] = min(dp[i-1][j]+1, dp[i][j-1]+1, dp[i-1][j-1]+cost)
    ops = []
    i, j = n, m
    while i > 0 or j > 0:
        if i > 0 and j > 0 and dp[i][j] == dp[i-1][j-1] + (0 if a[i-1]==b[j-1] else 1):
            if a[i-1] != b[j-1]: ops.append(("sub", a[i-1], b[j-1]))
            i -= 1; j -= 1
        elif i > 0 and dp[i][j] == dp[i-1][j] + 1:
            ops.append(("del_pred", a[i-1], "")); i -= 1
        else:
            ops.append(("ins_pred", "", b[j-1])); j -= 1
    ops.reverse(); return dp[n][m], ops

def wer_score(preds, gts):
    tot_err = tot_w = 0
    for p, g in zip(preds, gts):
        pw, gw = p.split(), g.split()
        if not gw: continue
        _, wops = edit_ops(pw, gw)
        tot_err += len(wops); tot_w += len(gw)
    return tot_err / max(1, tot_w)

def res_img(s):
    p0 = Path(s)
    for c in [p0, ROOT/p0, ROOT/"02_gold_dataset/crops"/p0.name, ROOT/"02_crops_165pdfs_pool"/p0.name, ROOT/"04_checkpoints"/p0.name]:
        if c.exists(): return c
    return p0

def bucket(ch):
    if ch in MATRAS: return "matra"
    if ch in ANUSVARA: return "anusvara_visarga"
    if ch == HALANT: return "halant_virama"
    if ch in DIGITS: return "digit"
    if ch == "/": return "slash"
    if ch.isspace(): return "space"
    return "consonant_or_other"

def main():
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    v = json.loads(VOCAB.read_text(encoding="utf-8"))
    i2c = {int(k): str(val) for k, val in v["idx_to_char"].items()}
    blank = int(v.get("blank_idx", 0))
    n_cls = int(v.get("num_classes") or max(i2c.keys()) + 1)
    ck = torch.load(CKPT, map_location=dev)
    m = SatbaraCRNN(n_cls).to(dev)
    m.load_state_dict(ck["model_state"] if isinstance(ck, dict) and "model_state" in ck else ck, strict=True)
    m.eval()

    rows = list(csv.DictReader(VAL_CSV.open("r", encoding="utf-8-sig")))
    cats = {k: 0 for k in ["matra","anusvara_visarga","halant_virama","digit","slash","space","consonant_or_other"]}
    tot_ed = tot_chars = 0
    preds, gts, details = [], [], []
    for idx, r in enumerate(rows):
        raw = (r.get("img_path") or r.get("crop_path") or r.get("image_path") or "").strip()
        gt = (r.get("label") or r.get("text") or "").strip()
        ip = res_img(raw)
        gray = cv2.imread(str(ip), cv2.IMREAD_GRAYSCALE)
        h, w = gray.shape[:2]
        t = prep_48_exp(gray, pad_x=24, smart_interp=True, augment=False).unsqueeze(0).to(dev)
        with torch.no_grad():
            logits = m(t)
            probs = logits.softmax(dim=-1).max(dim=-1).values
            pred = ctc_decode(logits, i2c, blank=blank)[0]
            mean_p = float(probs.mean().item())
        ed, ops = edit_ops(pred, gt)
        tot_ed += ed; tot_chars += max(1, len(gt))
        for kind, a, b in ops:
            for ch in (a + b):
                if ch: cats[bucket(ch)] += 1
        preds.append(pred); gts.append(gt)
        details.append({"idx": idx, "file": ip.name, "shape": [h, w], "gt": gt, "pred": pred, "ed": ed, "cer": round(ed/max(1,len(gt)), 4), "mean_token_prob": round(mean_p, 4)})

    rep = {"checkpoint": CKPT.name, "val_samples": len(rows), "val_CER": round(tot_ed/max(1,tot_chars), 4), "val_WER": round(wer_score(preds, gts), 4), "error_buckets": cats, "samples": details}
    OUT_JSON.write_text(json.dumps(rep, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"VAL_CER={rep['val_CER']:.4f} VAL_WER={rep['val_WER']:.4f} SAMPLES={len(rows)}")
    print("BUCKETS:", cats)
    for d in sorted(details, key=lambda x: -x["cer"])[:8]:
        print(f"  [{d['idx']:02d}] {d['file']} ({d['shape'][0]}x{d['shape'][1]}) cer={d['cer']:.2f} p={d['mean_token_prob']:.2f} GT={d['gt']!r} PRED={d['pred']!r}")

if __name__ == "__main__": main()
