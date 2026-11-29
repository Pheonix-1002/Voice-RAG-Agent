"""Layout-aware PDF ingestion using Docling.

Tables are serialized to Markdown so a text cross-encoder can rerank them
alongside prose. Figures retain their caption text. Every chunk carries page
number and heading breadcrumbs for citation.
"""
from pathlib import Path

from docling.document_converter import DocumentConverter
from docling.chunking import HybridChunker
from docling_core.types.doc import TableItem, PictureItem

_converter = DocumentConverter()


def parse_pdf(path, max_tokens: int = 512):
    """Return a list of structured chunks for a single PDF."""
    path = Path(path)
    doc = _converter.convert(str(path)).document
    chunker = HybridChunker(max_tokens=max_tokens, merge_peers=False)

    chunks = []
    for i, chunk in enumerate(chunker.chunk(doc)):
        item = chunk.meta.doc_items[0] if chunk.meta.doc_items else None

        if isinstance(item, TableItem):
            ctype = "table"
            content = item.export_to_markdown()
        elif isinstance(item, PictureItem):
            ctype = "figure"
            content = item.caption_text(doc) or "[figure]"
        else:
            ctype = "text"
            content = chunk.text

        page = getattr(chunk.meta, "page_no", None) or 0
        chunks.append({
            "id": f"{path.stem}_p{page}_{i}",
            "type": ctype,
            "page": page,
            "headings": list(chunk.meta.headings or []),
            "content": content,
        })

    return chunks
