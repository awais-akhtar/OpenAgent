"""Text processing and row conversion for local knowledge storage."""

from __future__ import annotations

from collections import Counter
import json
import re
from typing import Any

from openagent.domain.assistant.context import STOPWORDS, TOKEN_RE


def semantic_chunks(content: str, *, max_chars: int = 900) -> list[str]:
    if type(max_chars) is not int or max_chars <= 0:
        raise ValueError("max_chars must be a positive integer")
    paragraphs = [
        part.strip() for part in re.split(r"\n\s*\n", content) if part.strip()
    ]
    chunks: list[str] = []
    current = ""
    for paragraph in paragraphs or [content]:
        if len(current) + len(paragraph) + 2 <= max_chars:
            current = f"{current}\n\n{paragraph}".strip()
            continue
        if current:
            chunks.append(current)
        if len(paragraph) <= max_chars:
            current = paragraph
        else:
            sentences = re.split(r"(?<=[.!?])\s+", paragraph)
            current = ""
            for sentence in sentences:
                while len(sentence) > max_chars:
                    if current:
                        chunks.append(current)
                        current = ""
                    chunks.append(sentence[:max_chars])
                    sentence = sentence[max_chars:]
                if len(current) + len(sentence) + 1 > max_chars and current:
                    chunks.append(current)
                    current = sentence
                else:
                    current = f"{current} {sentence}".strip()
    if current:
        chunks.append(current)
    return chunks


def _entity_windows(content: str, size: int = 2000) -> list[str]:
    """Split text into windows of at most `size` characters, preferring whitespace breaks."""
    if type(size) is not int or size <= 0:
        raise ValueError("size must be a positive integer")
    windows: list[str] = []
    start = 0
    while start < len(content):
        end = min(len(content), start + size)
        if end < len(content):
            cut = max(content.rfind(" ", start, end), content.rfind("\n", start, end))
            if cut > start:
                end = cut
        windows.append(content[start:end])
        start = end
    return windows


def fts_query(query: str) -> str:
    terms = [term for term in re.findall(r"[A-Za-z0-9_]+", query) if len(term) > 1]
    # Quoted so that "?" or a word such as NOT is text, never FTS5 syntax.
    return " OR ".join(f'"{term}"' for term in terms) or '""'


def classify_entity(name: str) -> str:
    if "@" in name:
        return "email"
    if name.startswith("http"):
        return "url"
    if re.fullmatch(r"\d{4}-\d{2}-\d{2}", name):
        return "date"
    return "proper_noun"


def chunk_row(row: Any, *, score: float | None = None) -> dict[str, Any]:
    result = {
        "id": row["id"],
        "document_id": row["document_id"],
        "project": row["project"],
        "chunk_index": row["chunk_index"],
        "title": row["title"],
        "content": row["content"],
        "metadata": json.loads(row["metadata_json"]),
        "created_at": row["created_at"],
    }
    if score is not None:
        result["score"] = score
    return result


def entity_row(row: Any) -> dict[str, Any]:
    return {
        "id": row["id"],
        "project": row["project"],
        "name": row["name"],
        "entity_type": row["entity_type"],
        "source_id": row["source_id"],
        "metadata": json.loads(row["metadata_json"]),
        "created_at": row["created_at"],
    }


def relationship_row(row: Any) -> dict[str, Any]:
    return {
        "id": row["id"],
        "project": row["project"],
        "subject": row["subject"],
        "predicate": row["predicate"],
        "object": row["object"],
        "source_id": row["source_id"],
        "weight": row["weight"],
        "metadata": json.loads(row["metadata_json"]),
        "created_at": row["created_at"],
    }


def tag_row(row: Any) -> dict[str, Any]:
    return {
        "id": row["id"],
        "project": row["project"],
        "target_type": row["target_type"],
        "target_id": row["target_id"],
        "tag": row["tag"],
        "source": row["source"],
        "confidence": row["confidence"],
        "created_at": row["created_at"],
    }


def extract_tags(text: str, *, limit: int = 12) -> list[tuple[str, float]]:
    counts = Counter(
        token.lower()
        for token in TOKEN_RE.findall(text)
        if token.lower() not in STOPWORDS and len(token) > 3
    )
    total = sum(counts.values()) or 1
    tags = []
    for token, count in counts.most_common(limit):
        tags.append((token, round(min(1.0, 0.4 + count / total), 4)))
    return tags
