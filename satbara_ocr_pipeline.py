import json
from pathlib import Path
import cv2
import numpy as np
import torch
import torch.nn as nn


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


def prep_48_exp(gray: np.ndarray, pad_x: int = 24):
    if gray.ndim == 3:
        gray = cv2.cvtColor(gray, cv2.COLOR_BGR2GRAY)
    h, w = gray.shape[:2]
    if h == 0 or w == 0:
        return None
    scale = 48.0 / float(h)
    new_w = max(16, int(round(w * scale)))
    interp = cv2.INTER_CUBIC if scale > 1.0 else cv2.INTER_AREA
    resized = cv2.resize(gray, (new_w, 48), interpolation=interp)
    padded = cv2.copyMakeBorder(resized, 0, 0, pad_x, pad_x, cv2.BORDER_CONSTANT, value=255)
    tensor = torch.from_numpy(padded.astype(np.float32) / 255.0).unsqueeze(0)
    return (tensor - 0.5) / 0.5


class SatbaraOCRInferencePipeline:
    def __init__(self, checkpoint_path: Path, vocab_path: Path):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        vocab_data = json.loads(vocab_path.read_text(encoding="utf-8"))
        self.char_to_idx = vocab_data.get("char_to_idx", {})
        self.idx_to_char = {int(k): v for k, v in vocab_data.get("idx_to_char", {}).items()}
        if not self.idx_to_char and self.char_to_idx:
            self.idx_to_char = {int(v): k for k, v in self.char_to_idx.items()}
        self.blank_idx = int(vocab_data.get("blank_idx", 0))
        self.num_classes = int(vocab_data.get("num_classes") or max(self.idx_to_char.keys()) + 1)

        self.model = SatbaraCRNN(self.num_classes).to(self.device)
        ckpt = torch.load(str(checkpoint_path), map_location=self.device)
        self.model.load_state_dict(ckpt["model_state"], strict=True)
        self.model.eval()

    def segment_lines(self, gray: np.ndarray):
        h, w = gray.shape[:2]
        blur = cv2.GaussianBlur(gray, (3, 3), 0)
        thresh = cv2.adaptiveThreshold(blur, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, 31, 15)

        # 1. Remove table lines aggressively
        vert_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (1, max(12, int(h * 0.03))))
        horiz_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (max(12, int(w * 0.03)), 1))
        vert_lines = cv2.morphologyEx(thresh, cv2.MORPH_OPEN, vert_kernel)
        horiz_lines = cv2.morphologyEx(thresh, cv2.MORPH_OPEN, horiz_kernel)
        table_grid = cv2.add(vert_lines, horiz_lines)
        text_only = cv2.subtract(thresh, table_grid)

        # 2. Tight horizontal dilation to prevent fusing across table columns
        line_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (max(8, w // 100), 2))
        dilated = cv2.dilate(text_only, line_kernel, iterations=1)
        contours, _ = cv2.findContours(dilated, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        lines = []
        for cnt in contours:
            x, y, bw, bh = cv2.boundingRect(cnt)
            aspect = bw / float(bh)
            
            # Strict aspect ratio & width filtering to eliminate vertical line slivers, artifacts, and noise
            if bh < 16 or bh > 65 or bw < 55 or aspect < 1.5 or bw > int(w * 0.65):
                continue

            crop = gray[y : y + bh, x : x + bw]
            if float(crop.std()) < 15.0 or float(crop.mean()) > 250.0:
                continue

            lines.append((y, x, bw, bh, crop))

        # Sort top-to-bottom, left-to-right
        lines.sort(key=lambda item: (item[0] // 25, item[1]))
        return [item[4] for item in lines]

    def decode(self, log_probs: torch.Tensor):
        probs = log_probs[:, 0, :].exp()
        max_probs, pred_ids = probs.max(dim=-1)
        seq = pred_ids.tolist()
        confs = max_probs.tolist()
        prev = self.blank_idx
        chars = []
        kept_confs = []
        for idx, pr in zip(seq, confs):
            if idx != self.blank_idx and idx != prev:
                ch = self.idx_to_char.get(int(idx), "")
                if ch:
                    chars.append(ch)
                    kept_confs.append(float(pr))
            prev = idx
        text = "".join(chars)
        avg_c = round(sum(kept_confs) / len(kept_confs), 4) if kept_confs else 0.0
        return text, avg_c

    def run_on_image(self, gray: np.ndarray):
        crops = self.segment_lines(gray)
        line_results = []
        for idx, crop in enumerate(crops, 1):
            t = prep_48_exp(crop)
            if t is None:
                continue
            with torch.no_grad():
                lp = self.model(t.unsqueeze(0).to(self.device))
            txt, conf = self.decode(lp)
            
            # Filter out single-character garbage artifacts or repetitive junk
            txt_clean = txt.strip()
            if len(txt_clean) >= 2 and not (len(set(txt_clean)) == 1 and txt_clean[0] in "ीडब74"):
                valid = conf >= 0.45
                line_results.append({
                    "line_id": idx,
                    "text": txt_clean,
                    "confidence": conf,
                    "quality_valid": valid,
                    "needs_verification": not valid,
                })
        extracted = "\n".join(res["text"] for res in line_results)
        return {"num_segmented_lines": len(crops), "lines": line_results, "extracted_text": extracted}

    def run_on_file(self, file_path: Path, dpi: int = 220):
        if file_path.suffix.lower() == ".pdf":
            try:
                import pymupdf as fitz_mod
            except ImportError:
                import fitz as fitz_mod
            doc = fitz_mod.open(str(file_path))
            pages = []
            mat = fitz_mod.Matrix(dpi / 72.0, dpi / 72.0)
            for i, page in enumerate(doc, 1):
                pix = page.get_pixmap(matrix=mat, colorspace=fitz_mod.csGRAY)
                arr = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width)
                p_res = self.run_on_image(arr)
                p_res["page"] = f"page_{i}"
                pages.append(p_res)
            extracted = "\n\n".join(p["extracted_text"] for p in pages)
            return {"file": str(file_path), "pages": pages, "extracted_text": extracted}
        else:
            gray = cv2.imread(str(file_path), cv2.IMREAD_GRAYSCALE)
            res = self.run_on_image(gray)
            res["page"] = "page_1"
            return {"file": str(file_path), "pages": [res], "extracted_text": res["extracted_text"]}