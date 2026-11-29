from __future__ import annotations

from pathlib import Path

import fitz  # PyMuPDF


def extract_pdf_pages(path: str | Path) -> list[dict]:
    pdf_path = Path(path)
    if not pdf_path.exists():
        raise FileNotFoundError(pdf_path)

    pages: list[dict] = []
    with fitz.open(pdf_path) as document:
        for page_number, page in enumerate(document, start=1):
            text = page.get_text("text").strip()
            if text:
                pages.append({"page": page_number, "text": text})
    return pages
