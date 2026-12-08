import argparse
import csv
import random
from pathlib import Path
from PIL import Image, ImageDraw, ImageFilter, ImageFont

ROOT = Path(r"C:\Satbara_OCR_Project")
OUT_DIR = ROOT / "synthetic_satbara_crops"
IMAGES_DIR = OUT_DIR / "images"
CSV_PATH = OUT_DIR / "synthetic_train.csv"
SHEET_PATH = OUT_DIR / "spotcheck_contact_sheet.png"

FONT_CANDIDATES = [
    Path(r"C:\Windows\Fonts\Nirmala.ttc"),
    Path(r"C:\Windows\Fonts\NirmalaB.ttf"),
    Path(r"C:\Windows\Fonts\mangal.ttf"),
    Path(r"C:\Windows\Fonts\mangalb.ttf"),
    Path(r"C:\Windows\Fonts\Kokila.ttf"),
    Path(r"C:\Windows\Fonts\Aparajita.ttf"),
    Path(r"C:\Windows\Fonts\Lohit-Devanagari.ttf"),
]

PLACES = [
    "इजोरा", "वाशी", "धाराशिव", "उस्मानाबाद", "लातूर", "सोलापूर",
    "पुणे", "कोल्हापूर", "सातारा", "सांगली", "नांदेड", "बीड", "ऊरूळी",
]
TALUKAS = ["वाशी", "तुळजापूर", "उमरगा", "लोहारा", "कळंब", "करवीर", "हवेली"]
DISTRICTS = ["धाराशिव", "लातूर", "सोलापूर", "पुणे", "कोल्हापूर", "बीड"]
PINCODES = ["413503", "413507", "413601", "416001", "561244", "411001", "410000"]

GAT_PATTERNS = [
    "गट नं. 229", "सर्वे नं. 126/1/क", "गट नं. 41/ब", "सर्वे नं. 88/2",
    "गट नं. 312/अ", "126/1/क", "41/ब", "229/1", "551/13", "गट नं. 0/10",
]
NAMES = [
    "अंजली पी अन्शीराम पाटील", "रमेश सदाशिव जाधव", "सुनीता विठ्ठल शिंदे",
    "प्रकाश बाबुराव देशमुख", "मंगल मारुती कुलकर्णी", "विजय शंकरराव मोरे",
    "संगीता शिवाजी पवार", "दीपक महादेव गायकवाड", "ढोले बाळू ऊर्फ बंडू",
]
TENURES = [
    "भोगवटादार वर्ग -1", "भोगवटादार वर्ग -2", "मालमत्ता पत्रक",
    "कुळ कायदा कलम 32ग", "खाते क्रमांक 104", "एकूण क्षेत्र 1.45 हे.आर.",
    "एकूण क्षेत्र 0.80 हे.आर.", "वर्ग -1 (नवीन व अविभाज्य शर्त)",
]
WATERMARKS = ["महाभूलेख", "नमुना 7/12", "प्रत", "डिजिटल स्वाक्षरी"]


def find_fonts():
    fonts = [p for p in FONT_CANDIDATES if p.exists()]
    if not fonts:
        win_fonts = Path(r"C:\Windows\Fonts")
        if win_fonts.exists():
            fonts = [
                p for p in win_fonts.iterdir()
                if p.suffix.lower() in {".ttf", ".ttc", ".otf"}
                and any(k in p.name.lower() for k in ["nirmala", "mangal", "kokila", "aparaj", "lohit", "dev"])
            ]
    return fonts


def load_font(font_path: Path, size: int):
    try:
        return ImageFont.truetype(str(font_path), size=size)
    except Exception:
        return ImageFont.load_default()


def build_sample_text(rng: random.Random) -> str:
    # Weight gat_or_survey and tenure_or_area higher to balance sparse real classes
    kind = rng.choices(
        ["gat", "tenure", "header", "name"],
        weights=[0.30, 0.30, 0.20, 0.20],
        k=1,
    )[0]
    if kind == "header":
        place = rng.choice(PLACES)
        taluka = rng.choice(TALUKAS)
        dist = rng.choice(DISTRICTS)
        pin = rng.choice(PINCODES)
        return rng.choice([
            f"{place} ({pin})",
            f"गाव: {place}  ता. {taluka}  जि. {dist}",
            f"{place}  ता.{taluka}  जि.{dist} ({pin})",
        ])
    if kind == "gat":
        return rng.choice(GAT_PATTERNS)
    if kind == "name":
        return rng.choice(NAMES)
    return rng.choice(TENURES)


def render_line_crop(text: str, fonts, rng: random.Random, target_h: int = 48) -> Image.Image:
    font_path = rng.choice(fonts)
    font_size = rng.randint(24, 30)
    font = load_font(font_path, font_size)

    canvas_w = max(420, len(text) * 26 + 120)
    canvas_h = target_h * 3
    # Match real grayscale mean (~174-219, avg ~211)
    bg_val = rng.randint(182, 224)
    canvas = Image.new("L", (canvas_w, canvas_h), color=bg_val)
    draw = ImageDraw.Draw(canvas)

    ink_val = rng.randint(15, 55)
    start_x = 36
    start_y = target_h
    draw.text((start_x, start_y), text, fill=ink_val, font=font)

    bbox = draw.textbbox((start_x, start_y), text, font=font)
    if bbox and bbox[2] > bbox[0] and bbox[3] > bbox[1]:
        pad_x = rng.randint(14, 24)
        pad_y = rng.randint(10, 16)
        left = max(0, bbox[0] - pad_x)
        top = max(0, bbox[1] - pad_y)
        right = min(canvas_w, bbox[2] + pad_x)
        bottom = min(canvas_h, bbox[3] + pad_y)
        crop = canvas.crop((left, top, right, bottom))
    else:
        crop = canvas.crop((0, target_h - 10, min(canvas_w, 480), target_h * 2 + 10))

    w, h = crop.size
    scale = target_h / max(1, h)
    # Keep width within real crop width range (max ~647)
    new_w = max(90, min(640, int(round(w * scale))))
    crop = crop.resize((new_w, target_h), Image.Resampling.BILINEAR)

    angle = rng.uniform(-2.0, 2.0)
    if abs(angle) > 0.15:
        crop = crop.rotate(angle, resample=Image.Resampling.BILINEAR, expand=False, fillcolor=bg_val)

    if rng.random() < 0.45:
        wm_layer = Image.new("L", (new_w + 160, target_h + 120), color=0)
        wm_draw = ImageDraw.Draw(wm_layer)
        wm_font = load_font(font_path, rng.randint(14, 18))
        wm_txt = rng.choice(WATERMARKS)
        wm_draw.text((20, 45), wm_txt, fill=rng.randint(35, 70), font=wm_font)
        wm_layer = wm_layer.rotate(rng.uniform(-22, -12), resample=Image.Resampling.BILINEAR, expand=True)
        wm_sub = wm_layer.crop((0, 0, new_w, target_h))
        crop_arr = list(crop.get_flattened_data())
        wm_arr = list(wm_sub.get_flattened_data())
        merged = [max(0, min(255, c - int(wm * 0.45))) for c, wm in zip(crop_arr, wm_arr)]
        crop.putdata(merged)

    if rng.random() < 0.35:
        bdraw = ImageDraw.Draw(crop)
        b_gray = rng.randint(90, 165)
        if rng.random() < 0.5:
            bdraw.line([(0, 1), (new_w, 1)], fill=b_gray, width=1)
        else:
            bdraw.line([(0, target_h - 2), (new_w, target_h - 2)], fill=b_gray, width=1)

    if rng.random() < 0.7:
        crop = crop.filter(ImageFilter.GaussianBlur(radius=rng.uniform(0.3, 0.9)))

    pixels = list(crop.get_flattened_data())
    noisy = [max(0, min(255, p + rng.randint(-10, 10))) for p in pixels]
    crop.putdata(noisy)
    return crop


def build_contact_sheet(samples, out_path: Path, cols: int = 2, cell_w: int = 760, cell_h: int = 64):
    rows = (len(samples) + cols - 1) // cols
    sheet = Image.new("L", (cols * cell_w, rows * cell_h), color=245)
    draw = ImageDraw.Draw(sheet)
    for idx, (img, label) in enumerate(samples):
        r = idx // cols
        c = idx % cols
        x0 = c * cell_w
        y0 = r * cell_h
        draw.rectangle([x0, y0, x0 + cell_w - 1, y0 + cell_h - 1], outline=190, width=1)
        fit_w = min(cell_w - 220, img.width)
        resized = img.resize((fit_w, min(cell_h - 12, img.height)), Image.Resampling.BILINEAR)
        sheet.paste(resized, (x0 + 8, y0 + 8))
        draw.text((x0 + cell_w - 205, y0 + 20), label[:26], fill=30)
    sheet.save(out_path)


def main():
    parser = argparse.ArgumentParser(description="Generate synthetic Satbara crops safely")
    parser.add_argument("--count", type=int, default=2500)
    parser.add_argument("--spotcheck", type=int, default=36)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    fonts = find_fonts()
    if not fonts:
        raise RuntimeError("No Devanagari TTF/TTC/OTF font found on system.")

    IMAGES_DIR.mkdir(parents=True, exist_ok=True)
    rng = random.Random(args.seed)

    spotcheck_items = []
    rows = []
    for i in range(1, args.count + 1):
        label = build_sample_text(rng)
        img = render_line_crop(label, fonts, rng, target_h=48)
        fname = f"syn_{i:05d}.png"
        fpath = IMAGES_DIR / fname
        img.save(fpath)
        rows.append((str(fpath.relative_to(ROOT)), label))
        if len(spotcheck_items) < args.spotcheck:
            spotcheck_items.append((img, label))

    with CSV_PATH.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["image_path", "label"])
        writer.writerows(rows)

    build_contact_sheet(spotcheck_items, SHEET_PATH)
    print(f"Fonts used: {[p.name for p in fonts]}")
    print(f"Generated {len(rows)} crops -> {IMAGES_DIR}")
    print(f"Saved labels CSV -> {CSV_PATH}")
    print(f"Saved spot-check sheet -> {SHEET_PATH}")


if __name__ == "__main__":
    main()