from pathlib import Path
import cv2
import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(r"C:\Satbara_OCR_Project")
CKPT_DIR = ROOT / "04_checkpoints"
TRAIN_V5 = CKPT_DIR / "train_crops_v5.csv"
VAL_CSV = CKPT_DIR / "val_crops_v2.csv"
CAND_CSV = CKPT_DIR / "candidate_crops_v5_clean.csv"
OUT_CSV = CKPT_DIR / "v6_candidates_to_label.csv"
OUT_SHEET = CKPT_DIR / "v6_candidates.png"

target_chars = set("ऊउएैढषौ")

used_names = set()
for csv_p in [TRAIN_V5, VAL_CSV]:
    if csv_p.exists():
        df_u = pd.read_csv(csv_p, encoding="utf-8-sig").fillna("")
        col0 = "img_path" if "img_path" in df_u.columns else df_u.columns[0]
        for p in df_u[col0]:
            if str(p).strip():
                used_names.add(Path(str(p).strip()).name)

candidates = []
seen_fn = set()

if CAND_CSV.exists():
    df_c = pd.read_csv(CAND_CSV, encoding="utf-8-sig").fillna("")
    p_col = "img_path" if "img_path" in df_c.columns else df_c.columns[0]
    hint_cols = [c for c in df_c.columns if c not in {p_col, "filename"}]
    for _, r in df_c.iterrows():
        p_str = str(r[p_col]).strip()
        if not p_str or not Path(p_str).exists():
            continue
        fn = Path(p_str).name
        if fn in used_names or fn in seen_fn:
            continue
        seen_fn.add(fn)
        hint_txt = " ".join(str(r[c]).strip() for c in hint_cols if str(r[c]).strip())
        hit_chars = sorted(set(hint_txt) & target_chars)
        candidates.append((p_str, fn, len(hit_chars), "".join(hit_chars), hint_txt))

if len(candidates) < 35:
    for p in ROOT.rglob("*.png"):
        if "checkpoints" in str(p).lower():
            continue
        fn = p.name
        if fn in used_names or fn in seen_fn:
            continue
        seen_fn.add(fn)
        candidates.append((str(p), fn, 0, "", ""))

scored = []
for p_str, fn, hits, hit_str, hint_txt in candidates:
    gray = cv2.imread(p_str, cv2.IMREAD_GRAYSCALE)
    if gray is None:
        continue
    h, w = gray.shape[:2]
    if h < 18 or w < 30:
        continue
    asp = w / float(h)
    if asp > 14.0:
        continue
    mean_val = float(gray.mean())
    if mean_val < 90 or mean_val > 252:
        continue
    h_bonus = 2.0 if h >= 32 else (1.0 if h >= 24 else 0.0)
    asp_penalty = abs(asp - 5.5) * 0.15
    score = hits * 10.0 + h_bonus - asp_penalty
    scored.append((score, p_str, fn, h, w, asp, hit_str, hint_txt))

scored.sort(key=lambda x: x[0], reverse=True)
top_k = scored[:24]

out_rows = []
for rank, (_, p_str, fn, h, w, asp, hit_str, hint_txt) in enumerate(top_k, 1):
    out_rows.append({
        "rank": rank,
        "filename": fn,
        "img_path": p_str,
        "H": h,
        "W": w,
        "aspect": round(asp, 2),
        "target_char_hits": hit_str,
        "hint": hint_txt,
        "label": "",
    })

pd.DataFrame(out_rows).to_csv(OUT_CSV, index=False, encoding="utf-8-sig")
print(f"Found {len(scored)} clean unused crops; saved top {len(top_k)} to {OUT_CSV.name}")
for row in out_rows[:12]:
    print(f"  #{row['rank']:02d} {row['filename']:24s} | H={row['H']:2d}, W={row['W']:3d}, asp={row['aspect']:5.2f} | hits={row['target_char_hits']!r}")

show_rows = out_rows[:12]
if show_rows:
    fig, axes = plt.subplots(len(show_rows), 1, figsize=(11, 1.8 * len(show_rows)))
    if len(show_rows) == 1:
        axes = [axes]
    for ax, r in zip(axes, show_rows):
        g = cv2.imread(r["img_path"], cv2.IMREAD_GRAYSCALE)
        ax.imshow(g, cmap="gray")
        ax.set_title(f"#{r['rank']:02d} {r['filename']} (H={r['H']}, W={r['W']}, asp={r['aspect']}) hits={r['target_char_hits']}", fontsize=8, loc="left")
        ax.axis("off")
    plt.tight_layout()
    plt.savefig(str(OUT_SHEET), dpi=140)
    print("Saved contact sheet to:", OUT_SHEET)
