"""Export the text that the ingestion pipeline extracted (PyMuPDF text layer or Tesseract OCR)
for every policy PDF into data/extracted_text/<name>.txt with page markers.

These files are used to verify the reference answers of the evaluation set against the
exact text the system indexes. Usage (stack running):

    docker cp insurance-ragops-ingestion-1:/cache <tmpdir>
    .venv\\Scripts\\python data/export_extracted_text.py <tmpdir>
"""
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).parent
cache = Path(sys.argv[1])
out = ROOT / "extracted_text"
out.mkdir(exist_ok=True)
for pdf in sorted((ROOT / "policies").glob("*.pdf")):
    sha = hashlib.sha256(pdf.read_bytes()).hexdigest()
    pages = json.loads((cache / f"{sha}.json").read_text(encoding="utf-8"))
    parts = [f"===== PAGE {p['number']} ({p['method']}) =====\n{p['text'].strip()}" for p in pages]
    (out / f"{pdf.stem}.txt").write_text("\n\n".join(parts) + "\n", encoding="utf-8")
    print(pdf.name, sum(len(p["text"]) for p in pages), "chars")
