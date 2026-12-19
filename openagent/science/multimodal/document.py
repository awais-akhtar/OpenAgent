"""Local extraction for scientific text and PDF evidence."""

from __future__ import annotations

from io import BytesIO
from typing import Any


MAX_TEXT_CHARACTERS = 50_000


def summarise_document(
    data: bytes, *, name: str, media_type: str = ""
) -> dict[str, Any]:
    lower_name = name.lower()
    if lower_name.endswith(".pdf") or media_type == "application/pdf":
        try:
            from pypdf import PdfReader

            reader = PdfReader(BytesIO(data))
            parts: list[str] = []
            collected = 0
            for page in reader.pages:
                # Stop once the kept excerpt is full: a PDF of thousands of pages is not read to the end.
                if collected >= MAX_TEXT_CHARACTERS:
                    break
                extracted = page.extract_text() or ""
                parts.append(extracted)
                collected += len(extracted) + 1
            text = "\n".join(parts)
            return {
                "pages": len(reader.pages),
                "characters": len(text),
                "text": text[:MAX_TEXT_CHARACTERS],
                "extractor": "pypdf",
                "truncated": collected >= MAX_TEXT_CHARACTERS,
            }
        except Exception:
            # A damaged PDF raises pypdf's own error types, which are not OSError or ValueError.
            return {
                "pages": 0,
                "characters": 0,
                "text": "",
                "extractor": "metadata-only",
                "bytes": len(data),
            }
    text = data.decode("utf-8", errors="replace")
    return {
        "pages": 1,
        "characters": len(text),
        "text": text[:MAX_TEXT_CHARACTERS],
        "extractor": "utf-8",
    }
