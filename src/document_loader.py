"""Extract text and page/row metadata from supported uploads."""
from __future__ import annotations
import csv
import io
from pathlib import Path
from typing import Any
from docx import Document
from pypdf import PdfReader

def load_document(filename: str, file_bytes: bytes) -> list[dict[str, Any]]:
    suffix = Path(filename).suffix.lower()
    records: list[dict[str, Any]] = []
    if suffix == ".pdf":
        reader = PdfReader(io.BytesIO(file_bytes))
        for page_number, page in enumerate(reader.pages, start=1):
            text = (page.extract_text() or "").strip()
            if text:
                records.append({"text": text, "source": filename, "location": f"Page {page_number}"})
    elif suffix == ".docx":
        document = Document(io.BytesIO(file_bytes))
        parts = [p.text.strip() for p in document.paragraphs if p.text.strip()]
        for table in document.tables:
            for row in table.rows:
                values = [cell.text.strip().replace("\n", " ") for cell in row.cells]
                if any(values):
                    parts.append(" | ".join(values))
        text = "\n".join(parts)
        if text:
            records.append({"text": text, "source": filename, "location": "Document"})
    elif suffix in {".txt", ".md", ".markdown"}:
        text = file_bytes.decode("utf-8-sig", errors="replace").strip()
        if text:
            records.append({"text": text, "source": filename, "location": "Text"})
    elif suffix == ".csv":
        decoded = file_bytes.decode("utf-8-sig", errors="replace")
        for row_number, row in enumerate(csv.reader(io.StringIO(decoded)), start=1):
            line = " | ".join(cell.strip() for cell in row)
            if line.strip(" |"):
                records.append({"text": line, "source": filename, "location": f"Row {row_number}"})
    else:
        raise ValueError(f"Unsupported file type: {suffix or 'unknown'}")
    if not records:
        raise ValueError(f"No readable text found in {filename}. Scanned PDFs need OCR first.")
    return records
