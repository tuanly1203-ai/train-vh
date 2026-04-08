"""Stage 1 - Step 2: Quality filtering for text chunks."""

import re
from typing import List, Dict, Any


def count_tokens_approx(text: str) -> int:
    """Approximate token count (Vietnamese: ~1.5 tokens per word)."""
    words = text.split()
    return int(len(words) * 1.5)


def has_low_punctuation(text: str) -> bool:
    """Check if text has very low punctuation density (likely OCR error)."""
    punct_chars = set(".,;:!?…\"'()[]{}–—-")
    punct_count = sum(1 for c in text if c in punct_chars)
    return punct_count < 3


def special_char_density(text: str) -> float:
    """Calculate density of digits and special characters."""
    if not text:
        return 1.0
    special = sum(1 for c in text if c.isdigit() or c in "#$%&*@^~|<>=+/\\{}[]")
    return special / len(text)


def filter_chunk(
    text: str,
    min_tokens: int = 50,
    max_tokens_no_punct: int = 1200,
    special_char_threshold: float = 0.20,
) -> bool:
    """
    Return True if chunk passes quality filter, False if it should be removed.
    """
    token_count = count_tokens_approx(text)

    # Too short (headings, captions)
    if token_count < min_tokens:
        return False

    # Too long without punctuation (likely OCR error)
    if token_count > max_tokens_no_punct and has_low_punctuation(text):
        return False

    # High density of digits / special characters (tables, index)
    if special_char_density(text) > special_char_threshold:
        return False

    return True


def filter_chunks(
    chunks: List[Dict[str, Any]],
    min_tokens: int = 50,
    max_tokens_no_punct: int = 1200,
    special_char_threshold: float = 0.20,
) -> List[Dict[str, Any]]:
    """Filter a list of chunk dicts, keeping only those that pass quality checks."""
    filtered = []
    removed = 0
    for chunk in chunks:
        if filter_chunk(
            chunk["text"],
            min_tokens=min_tokens,
            max_tokens_no_punct=max_tokens_no_punct,
            special_char_threshold=special_char_threshold,
        ):
            filtered.append(chunk)
        else:
            removed += 1

    print(f"  Quality filter: kept {len(filtered)}, removed {removed}")
    return filtered
