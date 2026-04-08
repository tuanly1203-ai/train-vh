"""Stage 1 - Step 1: Convert raw files to plain text."""

import os
import re
from pathlib import Path
from typing import List, Tuple

from bs4 import BeautifulSoup


def convert_txt(filepath: str) -> str:
    with open(filepath, "r", encoding="utf-8", errors="replace") as f:
        return f.read()


def convert_pdf(filepath: str) -> str:
    from PyPDF2 import PdfReader

    reader = PdfReader(filepath)
    pages = []
    for page in reader.pages:
        text = page.extract_text()
        if text:
            pages.append(text)
    return "\n\n".join(pages)


def convert_docx(filepath: str) -> str:
    from docx import Document

    doc = Document(filepath)
    paragraphs = [p.text for p in doc.paragraphs if p.text.strip()]
    return "\n\n".join(paragraphs)


def convert_epub(filepath: str) -> str:
    import ebooklib
    from ebooklib import epub

    book = epub.read_epub(filepath, options={"ignore_ncx": True})
    texts = []
    for item in book.get_items_of_type(ebooklib.ITEM_DOCUMENT):
        soup = BeautifulSoup(item.get_body_content(), "html.parser")
        text = soup.get_text(separator="\n")
        if text.strip():
            texts.append(text.strip())
    return "\n\n".join(texts)


CONVERTERS = {
    ".txt": convert_txt,
    ".pdf": convert_pdf,
    ".docx": convert_docx,
    ".epub": convert_epub,
}


def clean_text(text: str) -> str:
    """Remove metadata, TOC, footnotes, page numbers, ISBN/copyright blocks."""
    # Remove ISBN lines
    text = re.sub(r"ISBN[\s:\-]*[\d\-Xx]+", "", text)
    # Remove copyright blocks
    text = re.sub(
        r"(?i)(copyright|©|all rights reserved|bản quyền).*?\n", "", text
    )
    # Remove page numbers (standalone lines with just numbers)
    text = re.sub(r"^\s*\d{1,4}\s*$", "", text, flags=re.MULTILINE)
    # Remove lines that look like TOC entries (number + dots + number)
    text = re.sub(r"^.*\.{3,}\s*\d+\s*$", "", text, flags=re.MULTILINE)
    # Collapse excessive blank lines
    text = re.sub(r"\n{4,}", "\n\n\n", text)
    return text.strip()


def ingest_raw_corpus(raw_dir: str) -> List[Tuple[str, str]]:
    """
    Convert all files in raw_dir to clean plain text.

    Returns:
        List of (book_id, cleaned_text) tuples.
    """
    raw_path = Path(raw_dir)
    if not raw_path.exists():
        raise FileNotFoundError(f"Raw directory not found: {raw_dir}")

    results = []
    supported_files = sorted(
        f
        for f in raw_path.iterdir()
        if f.is_file() and f.suffix.lower() in CONVERTERS
    )

    if not supported_files:
        raise ValueError(
            f"No supported files found in {raw_dir}. "
            f"Supported formats: {list(CONVERTERS.keys())}"
        )

    for filepath in supported_files:
        book_id = filepath.stem
        converter = CONVERTERS[filepath.suffix.lower()]
        print(f"  Converting: {filepath.name} -> {book_id}")
        try:
            raw_text = converter(str(filepath))
            cleaned = clean_text(raw_text)
            if len(cleaned) > 100:
                results.append((book_id, cleaned))
            else:
                print(f"    WARNING: {filepath.name} too short after cleaning, skipped.")
        except Exception as e:
            print(f"    ERROR converting {filepath.name}: {e}")

    print(f"  Successfully ingested {len(results)} / {len(supported_files)} files.")
    return results
