import json
from pathlib import Path

p = Path(r"C:\Satbara_OCR_Project\run_v10_syn_finetune.py")
s = p.read_text(encoding="utf-8")

s = s.replace("EPOCHS = 12", "EPOCHS = 20", 1).replace("LR = 5e-5", "LR = 3e-5", 1)

vocab_fn = '''def load_vocab():
    d = json.loads(Path(r"C:\\Satbara_OCR_Project\\04_checkpoints\\vocab_v2.json").read_text(encoding="utf-8"))
    c2i = {str(k): int(v) for k, v in d["char_to_idx"].items()}
    i2c = {int(k): str(v) for k, v in d["idx_to_char"].items()}
    b = int(d.get("blank_idx", 0))
    n_cls = max([b] + list(c2i.values()) + list(i2c.keys())) + 1
    return c2i, i2c, b, n_cls


class OCRDataset'''

s = s.replace("class OCRDataset", vocab_fn, 1)
s = s.replace("'model_state_dict'", "'model_state'")

old_main = """    train_rows, val_rows = load_dataset_rows()
    char2idx, idx2char = build_charset(train_rows + val_rows)"""

new_main = """    train_rows, val_rows = load_dataset_rows()
    char2idx, idx2char, blank_idx, vocab_classes = load_vocab()"""

s = s.replace(old_main, new_main, 1)
s = s.replace("num_classes = len(char2idx) + 1", "num_classes = vocab_classes", 1)
s = s.replace("criterion = nn.CTCLoss(blank=0, zero_infinity=True)", "criterion = nn.CTCLoss(blank=blank_idx, zero_infinity=True)", 1)
s = s.replace("decode_ctc(logits, idx2char)", "decode_ctc(logits, idx2char)", 1)

p.write_text(s, encoding="utf-8")
print("Patched run_v10_syn_finetune.py cleanly")
^Z
