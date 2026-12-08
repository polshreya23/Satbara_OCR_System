import csv, json, sys, cv2, numpy as np, torch
from pathlib import Path
from collections import Counter
sys.path.insert(0, r"C:\Satbara_OCR_Project")
from run_v7_finetune import SatbaraCRNN, prep_48_exp, ctc_decode
ROOT = Path(r"C:\Satbara_OCR_Project")
V7_CKPT = ROOT / "04_checkpoints" / "crnn_satbara_step5_v7_best.pt"
V10_CKPT = ROOT / "04_checkpoints" / "crnn_satbara_v10_syn_best.pt"
VOCAB = ROOT / "04_checkpoints" / "vocab_v2.json"
VAL_CSV = ROOT / "04_checkpoints" / "val_crops_v2.csv"
FOLDS_CSV = ROOT / "synthetic_satbara_crops" / "real_crops_folds.csv"
OUT_IMG = ROOT / "04_checkpoints" / "error_report_v7_v10.png"
def res_img(s):
    p = Path(s)
    if p.exists(): return p
    for b in (ROOT, ROOT / "synthetic_satbara_crops", ROOT / "04_checkpoints"):
        if (b / p).exists(): return b / p
        if (b / p.name).exists(): return b / p.name
    return p
def lev_ops(a, b):
    dp = [[0]*(len(b)+1) for _ in range(len(a)+1)]
    for i in range(len(a)+1): dp[i][0] = i
    for j in range(len(b)+1): dp[0][j] = j
    for i in range(1, len(a)+1):
        for j in range(1, len(b)+1):
            dp[i][j] = min(dp[i-1][j]+1, dp[i][j-1]+1, dp[i-1][j-1]+(0 if a[i-1]==b[j-1] else 1))
    subs, ins, dels = Counter(), Counter(), Counter()
    i, j = len(a), len(b)
    while i > 0 or j > 0:
        if i > 0 and j > 0 and a[i-1] == b[j-1]: i -= 1; j -= 1
        elif i > 0 and j > 0 and dp[i][j] == dp[i-1][j-1] + 1: subs[(b[j-1], a[i-1])] += 1; i -= 1; j -= 1
        elif j > 0 and dp[i][j] == dp[i][j-1] + 1: dels[b[j-1]] += 1; j -= 1
        else: ins[a[i-1]] += 1; i -= 1
    return dp[len(a)][len(b)], subs, ins, dels
def load_m(p, n_cls, dev):
    if not p.exists(): return None
    ck = torch.load(p, map_location=dev)
    m = SatbaraCRNN(int(ck.get("num_classes", n_cls))).to(dev)
    m.load_state_dict(ck["model_state"] if isinstance(ck, dict) and "model_state" in ck else ck, strict=True)
    return m.eval()
def p_one(m, ip, i2c, blank, dev):
    if m is None or not ip.exists(): return "", (0, 0)
    g = cv2.imread(str(ip), cv2.IMREAD_GRAYSCALE)
    t = prep_48_exp(g, pad_x=24, smart_interp=True, augment=False) if g is not None else None
    if t is None: return "", (0, 0) if g is None else g.shape[:2]
    with torch.no_grad(): return ctc_decode(m(t.unsqueeze(0).to(dev)), i2c, blank=blank)[0], g.shape[:2]
def dump_rows(tag, rows, m7, m10, c2i, i2c, blank, dev, stats, panels):
    sub_c, del_c, ins_c, mat_e, dig_e, oov_c = stats
    mats = set("ािीुूृेैोौॉॅंःँ्")
    print(f"=== {tag} (n={len(rows)}) ===")
    for i, (p, gt) in enumerate(rows):
        p7, hw = p_one(m7, p, i2c, blank, dev); p10, _ = p_one(m10, p, i2c, blank, dev)
        ed7, s7, i7, d7 = lev_ops(p7, gt); ed10 = lev_ops(p10, gt)[0] if m10 else 0
        oov = [c for c in gt if c not in c2i]
        for c in oov: oov_c[c] += 1
        for (gc, pc), n in s7.items():
            sub_c[(gc, pc)] += n
            if gc in mats or pc in mats: mat_e[(gc, pc)] += n
            if gc.isdigit() or "०"<=gc<="९" or pc.isdigit() or "०"<=pc<="९": dig_e[(gc, pc)] += n
        for gc, n in d7.items(): del_c[gc] += n
        for pc, n in i7.items(): ins_c[pc] += n
        print(f"[{tag} #{i}] hw={hw} ed7={ed7}/{max(1,len(gt))} ed10={ed10}/{max(1,len(gt))} oov={oov} file={p.name}")
        print(f"  GT={gt} ; V7={p7} ; V10={p10}")
        if p.exists():
            g = cv2.imread(str(p), cv2.IMREAD_GRAYSCALE)
            if g is not None:
                vis = cv2.resize(g, (min(420, max(120, g.shape[1]*48//max(1,g.shape[0]))), 48))
                panels.append(cv2.copyMakeBorder(vis, 14, 4, 4, 4, cv2.BORDER_CONSTANT, value=230))
def main():
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    v = json.loads(VOCAB.read_text(encoding="utf-8"))
    c2i = {str(k): int(val) for k, val in v["char_to_idx"].items()}
    i2c = {int(k): str(val) for k, val in v["idx_to_char"].items()}
    blank = int(v.get("blank_idx", 0)); n_cls = int(v.get("num_classes") or max(i2c.keys()) + 1)
    m7 = load_m(V7_CKPT, n_cls, dev); m10 = load_m(V10_CKPT, n_cls, dev)
    stats = (Counter(), Counter(), Counter(), Counter(), Counter(), Counter()); panels = []
    val_r = [(res_img(r.get("img_path") or r.get("image_path") or ""), (r.get("label") or r.get("text") or "").strip()) for r in csv.DictReader(VAL_CSV.open("r", encoding="utf-8-sig"))]
    f1_r = [(res_img(r.get("img_path") or r.get("image_path") or ""), (r.get("label") or r.get("text") or "").strip()) for r in csv.DictReader(FOLDS_CSV.open("r", encoding="utf-8-sig")) if str(r.get("fold","")).strip()=="1"]
    dump_rows("VAL", val_r, m7, m10, c2i, i2c, blank, dev, stats, panels)
    dump_rows("FOLD1", f1_r, m7, m10, c2i, i2c, blank, dev, stats, panels)
    sub_c, del_c, ins_c, mat_e, dig_e, oov_c = stats
    print("SUB:", sub_c.most_common(12), "DEL:", del_c.most_common(12), "INS:", ins_c.most_common(10))
    print("MATRA:", mat_e.most_common(10), "DIGIT:", dig_e.most_common(10), "OOV:", oov_c.most_common(15))
    if panels:
        mw = max(x.shape[1] for x in panels)
        cv2.imwrite(str(OUT_IMG), np.vstack([cv2.copyMakeBorder(x,0,0,0,mw-x.shape[1],cv2.BORDER_CONSTANT,value=255) for x in panels]))
        print("Saved:", OUT_IMG)
if __name__ == "__main__": main()