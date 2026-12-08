import csv
from collections import Counter
from pathlib import Path

ROOT = Path(r"C:\Satbara_OCR_Project")
INPUT_CSV = ROOT / "04_checkpoints" / "val_crops_v2.csv"
OUT_CSV = ROOT / "synthetic_satbara_crops" / "real_crops_folds.csv"
N_SPLITS = 2


def main():
    OUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    with INPUT_CSV.open("r", encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))

    if not rows:
        print("No rows found in:", INPUT_CSV)
        return

    groups = [str(r.get("source") or "unknown").strip() for r in rows]
    unique_groups = sorted(set(groups))
    splits = min(N_SPLITS, len(unique_groups))
    if splits < 2:
        print("Need at least 2 distinct source groups; found:", unique_groups)
        return

    group_to_fold = {g: str(i % splits) for i, g in enumerate(unique_groups)}
    for r, g in zip(rows, groups):
        r["fold"] = group_to_fold[g]

    fieldnames = list(rows[0].keys())
    if "fold" not in fieldnames:
        fieldnames.append("fold")

    with OUT_CSV.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    fold_dist = Counter((r["fold"], r["source"]) for r in rows)
    print(f"Saved {len(rows)} rows with {splits} source-grouped folds -> {OUT_CSV}")
    print("Fold & source counts:", dict(fold_dist))


if __name__ == "__main__":
    main()