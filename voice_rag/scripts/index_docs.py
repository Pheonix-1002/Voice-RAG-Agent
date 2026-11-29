"""Index PDFs from a directory into Qdrant."""
import sys
from pathlib import Path

from ingestion.docling_parser import parse_pdf
from ingestion.indexer import index_chunks, ensure_collection


def main(pdf_dir):
    d = Path(pdf_dir)
    pdfs = sorted(d.glob("**/*.pdf"))
    if not pdfs:
        print(f"No PDFs found under {d}")
        return
    ensure_collection()
    total = 0
    for pdf in pdfs:
        try:
            chunks = parse_pdf(pdf)
            n = index_chunks(chunks)
            total += n
            print(f"  {pdf.name}: {n} chunks")
        except Exception as e:
            print(f"  {pdf.name}: FAILED ({e})")
    print(f"\nIndexed {total} chunks across {len(pdfs)} PDFs.")


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python -m scripts.index_docs <pdf_dir>")
        sys.exit(1)
    main(sys.argv[1])
