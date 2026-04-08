"""Stage 1 - Step 3 & 4: Sliding window chunker with style tagging."""

import json
import re
from pathlib import Path
from typing import List, Dict, Any, Tuple

from .filter import count_tokens_approx, filter_chunks


def find_sentence_boundary(text: str, target_pos: int) -> int:
    """Find the nearest sentence boundary to target_pos."""
    # Look backwards from target_pos for sentence-ending punctuation
    search_window = text[max(0, target_pos - 200) : target_pos]
    # Find last sentence ender
    for pattern in [r"[.!?…]\s", r"\n\n", r"\n"]:
        matches = list(re.finditer(pattern, search_window))
        if matches:
            last_match = matches[-1]
            return max(0, target_pos - 200) + last_match.end()
    return target_pos


def find_paragraph_boundary(text: str, target_pos: int) -> int:
    """Find the nearest paragraph boundary to target_pos."""
    search_window = text[max(0, target_pos - 300) : target_pos]
    # Look for double newline (paragraph break)
    matches = list(re.finditer(r"\n\s*\n", search_window))
    if matches:
        last_match = matches[-1]
        return max(0, target_pos - 300) + last_match.end()
    return -1


def is_inside_dialogue(text: str) -> bool:
    """Check if text ends inside an unclosed dialogue (quote)."""
    open_quotes = text.count("\u201c") + text.count('"')  # " and "
    close_quotes = text.count("\u201d") + text.count('"')
    # Simple heuristic: if open > close, we're inside dialogue
    # For straight quotes, check if count is odd
    straight = text.count('"')
    if straight % 2 == 1:
        return True
    curly_open = text.count("\u201c")
    curly_close = text.count("\u201d")
    return curly_open > curly_close


def estimate_char_position(text: str, target_tokens: int) -> int:
    """Estimate character position for a given token count."""
    words = text.split()
    # ~1.5 tokens per word, so target_tokens / 1.5 words
    target_words = int(target_tokens / 1.5)
    target_words = min(target_words, len(words))
    if target_words == 0:
        return 0
    # Find the position after target_words words
    pos = 0
    for i, word in enumerate(words):
        pos = text.find(word, pos) + len(word)
        if i + 1 >= target_words:
            break
    return pos


def chunk_text(
    text: str,
    chunk_size_tokens: int = 512,
    chunk_max_tokens: int = 768,
    overlap_tokens: int = 128,
) -> List[str]:
    """
    Split text into chunks with sliding window.

    - Prefers cutting at paragraph breaks, then sentence breaks.
    - Avoids cutting inside dialogue.
    - Uses overlap for context continuity.
    """
    chunks = []
    text_len = len(text)
    pos = 0

    while pos < text_len:
        # Estimate end position for target chunk size
        target_end = estimate_char_position(text[pos:], chunk_size_tokens) + pos
        max_end = estimate_char_position(text[pos:], chunk_max_tokens) + pos

        if target_end >= text_len:
            # Last chunk: take everything remaining
            chunk = text[pos:].strip()
            if chunk:
                chunks.append(chunk)
            break

        # Try paragraph boundary first
        cut_pos = find_paragraph_boundary(text, target_end)
        if cut_pos > 0 and cut_pos > pos and cut_pos <= max_end:
            pass  # Use paragraph boundary
        else:
            # Fall back to sentence boundary
            cut_pos = find_sentence_boundary(text, target_end)
            if cut_pos <= pos:
                cut_pos = target_end

        # Check if we're inside dialogue — extend to close it
        candidate = text[pos:cut_pos]
        if is_inside_dialogue(candidate) and cut_pos < text_len:
            # Try to extend to next quote close
            extended_search = text[cut_pos : cut_pos + 500]
            for q in ["\u201d", '"']:
                q_pos = extended_search.find(q)
                if q_pos != -1:
                    new_cut = cut_pos + q_pos + 1
                    if new_cut <= max_end + 200:
                        cut_pos = new_cut
                    break

        chunk = text[pos:cut_pos].strip()
        if chunk:
            chunks.append(chunk)

        # Advance with overlap
        overlap_chars = estimate_char_position(text[pos:], overlap_tokens)
        next_pos = cut_pos - overlap_chars
        if next_pos <= pos:
            next_pos = cut_pos  # Avoid infinite loop
        pos = next_pos

    return chunks


def create_styled_chunks(
    corpus: List[Tuple[str, str]],
    author_id: str,
    chunk_size_tokens: int = 512,
    chunk_max_tokens: int = 768,
    chunk_overlap: int = 128,
    min_tokens: int = 50,
    max_tokens_no_punct: int = 1200,
    special_char_threshold: float = 0.20,
) -> List[Dict[str, Any]]:
    """
    Process full corpus into styled, filtered chunks.

    Args:
        corpus: List of (book_id, text) tuples.
        author_id: Author slug for style token.

    Returns:
        List of chunk dicts ready for JSONL.
    """
    all_chunks = []
    chunk_id = 0

    for book_id, text in corpus:
        raw_chunks = chunk_text(
            text,
            chunk_size_tokens=chunk_size_tokens,
            chunk_max_tokens=chunk_max_tokens,
            overlap_tokens=chunk_overlap,
        )
        print(f"  {book_id}: {len(raw_chunks)} raw chunks")

        for raw_chunk in raw_chunks:
            token_count = count_tokens_approx(raw_chunk)
            styled_text = f"<style={author_id}>\n{raw_chunk}"
            all_chunks.append(
                {
                    "text": styled_text,
                    "raw_text": raw_chunk,
                    "book_id": book_id,
                    "chunk_id": chunk_id,
                    "token_count": token_count,
                }
            )
            chunk_id += 1

    print(f"  Total raw chunks: {len(all_chunks)}")

    # Apply quality filter
    filtered = filter_chunks(
        all_chunks,
        min_tokens=min_tokens,
        max_tokens_no_punct=max_tokens_no_punct,
        special_char_threshold=special_char_threshold,
    )

    # Re-index chunk_ids
    for i, chunk in enumerate(filtered):
        chunk["chunk_id"] = i

    return filtered


def save_chunks(chunks: List[Dict[str, Any]], output_dir: str) -> Dict[str, Any]:
    """Save chunks to JSONL and generate stats."""
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    # Save chunks.jsonl (without raw_text to save space)
    chunks_file = output_path / "chunks.jsonl"
    with open(chunks_file, "w", encoding="utf-8") as f:
        for chunk in chunks:
            record = {
                "text": chunk["text"],
                "book_id": chunk["book_id"],
                "chunk_id": chunk["chunk_id"],
                "token_count": chunk["token_count"],
            }
            f.write(json.dumps(record, ensure_ascii=False) + "\n")

    # Save raw texts separately (needed for embedding, evaluation)
    raw_file = output_path / "chunks_raw.jsonl"
    with open(raw_file, "w", encoding="utf-8") as f:
        for chunk in chunks:
            record = {
                "raw_text": chunk["raw_text"],
                "book_id": chunk["book_id"],
                "chunk_id": chunk["chunk_id"],
            }
            f.write(json.dumps(record, ensure_ascii=False) + "\n")

    # Compute stats
    book_stats = {}
    total_tokens = 0
    for chunk in chunks:
        bid = chunk["book_id"]
        if bid not in book_stats:
            book_stats[bid] = {"chunk_count": 0, "token_count": 0}
        book_stats[bid]["chunk_count"] += 1
        book_stats[bid]["token_count"] += chunk["token_count"]
        total_tokens += chunk["token_count"]

    stats = {
        "total_chunks": len(chunks),
        "total_tokens": total_tokens,
        "books": book_stats,
    }

    stats_file = output_path / "stats.json"
    with open(stats_file, "w", encoding="utf-8") as f:
        json.dump(stats, f, ensure_ascii=False, indent=2)

    print(f"  Saved {len(chunks)} chunks to {chunks_file}")
    print(f"  Stats: {stats['total_chunks']} chunks, {stats['total_tokens']} tokens")
    return stats
