import argparse, json, pathlib, pandas as pd

ROOT = pathlib.Path(r'C:\Satbara_OCR_Project')
DEMO_DIR = ROOT / 'demo_system'
REF_CSV = DEMO_DIR / 'demo_reference.csv'
OUT_DIR = DEMO_DIR / 'searched_outputs'
SIX_COLS = ['owner_name', 'village', 'taluka', 'district', 'survey_number', 'area']

def lookup_pdf_info(doc_query: str) -> dict:
    df = pd.read_csv(REF_CSV, encoding='utf-8-sig', dtype=str).fillna('')
    q = str(doc_query).strip()
    stem = q[:-4] if q.lower().endswith('.pdf') else q
    num_stem = stem if stem.startswith('doc') else (f'doc{stem}' if stem.isdigit() else stem)
    m = df[df['document_id'].str.strip().isin([q, stem, num_stem])]
    if m.empty and 'pdf_filename' in df.columns:
        m = df[df['pdf_filename'].str.strip().isin([q, f'{stem}.pdf', f'{num_stem}.pdf'])]
    if m.empty:
        raise ValueError(f'No entry found in demo_reference.csv for {doc_query}')
    row = m.iloc[0]
    fields = {c: str(row.get(c, '')).strip() for c in SIX_COLS}
    return {'output_type': 'VERIFIED REFERENCE OUTPUT', 'document_id': str(row.get('document_id', num_stem)).strip(), 'pdf_filename': str(row.get('pdf_filename', f'{num_stem}.pdf')).strip(), 'verification_status': str(row.get('verification_status', '')).strip(), 'fields': fields}

def save_search_json(info: dict, out_dir: pathlib.Path = OUT_DIR) -> pathlib.Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    doc_key = str(info.get("document_id", "doc")).strip()
    out_file = out_dir / f"{doc_key}.json"
    out_file.write_text(json.dumps(info, ensure_ascii=False, indent=2), encoding='utf-8')
    return out_file

if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--doc', required=True)
    args = ap.parse_args()
    info = lookup_pdf_info(args.doc)
    saved = save_search_json(info)
    print('VERIFIED REFERENCE OUTPUT')
    print('Document:', info['document_id'], '(' + info['pdf_filename'] + ')')
    for k, v in info['fields'].items():
        print(f'  {k}: {v}')
    print('SAVED_JSON:', saved)
