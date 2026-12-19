"""G25: Deep document processing - extraction, analysis, summarization."""

from __future__ import annotations

import logging
import json
import re
from collections import Counter
from pathlib import Path
from typing import Any
from uuid import uuid4

from openagent.infrastructure.persistence.storage import OpenAgentStore
from openagent.domain.documents.text_extraction import (
    decode_text,
    extract_office_text,
    extract_pdf_text,
)
from openagent.infrastructure.util.limits import MIB

logger = logging.getLogger(__name__)


class DocumentProcessorService:
    """Process documents: extract info, analyze, summarize."""

    def __init__(self, store: OpenAgentStore | None = None):
        self.store = store
        self.supported_formats = [".txt", ".pdf", ".docx", ".md"]
        self.max_file_size = 100 * MIB  # 100MB
        self.documents: dict[tuple[str, str, str], dict[str, Any]] = {}

    def process_document(
        self,
        file_path: str,
        file_content: bytes,
        project: str = "default",
        owner: str = "default",
    ) -> dict[str, Any]:
        """Process uploaded document."""
        try:
            path = Path(file_path)

            if not isinstance(file_content, bytes):
                return {"error": "Document content must be bytes."}

            # Uploads arrive as a filename plus bytes, so the content length is
            # authoritative; the name may not exist on disk.
            if len(file_content) > self.max_file_size:
                return {
                    "error": f"File too large (max {self.max_file_size / 1024 / 1024:.0f}MB)"
                }

            if path.suffix.lower() not in self.supported_formats:
                return {"error": f"Unsupported format: {path.suffix}"}

            # Extract text based on format
            text = self._extract_text(path, file_content)

            if not text.strip():
                return {"error": "Could not extract text from document"}

            # Analyze document
            doc_id = str(uuid4())
            analysis = self._analyze_document(text)

            storage_key = (project, owner, doc_id)
            document = {
                "id": doc_id,
                "filename": path.name,
                "format": path.suffix,
                "text": text,
                "analysis": analysis,
                "project": project,
                "owner": owner,
            }
            if self.store is not None:
                with self.store.session() as connection:
                    connection.execute(
                        """INSERT INTO g25_documents
                           (id, project, owner, filename, format, text, analysis_json)
                           VALUES (?, ?, ?, ?, ?, ?, ?)""",
                        (
                            doc_id,
                            project,
                            owner,
                            path.name,
                            path.suffix,
                            text,
                            json.dumps(analysis),
                        ),
                    )
            else:
                # With a store every read goes to SQLite, so a second in-memory
                # copy of each document's full text would only grow without bound.
                self.documents[storage_key] = document

            logger.info(
                f"Processed document: {path.name} (project={project}, owner={owner})"
            )
            return {
                "document_id": doc_id,
                "filename": path.name,
                "analysis": analysis,
            }

        except Exception as e:
            logger.exception("Document processing failed")
            return {"error": str(e)}

    def _extract_text(self, path: Path, file_content: bytes) -> str:
        """Extract text from various formats."""
        suffix = path.suffix.lower()
        if suffix in {".txt", ".md"}:
            return decode_text(file_content)
        if suffix == ".pdf":
            return extract_pdf_text(file_content)
        if suffix == ".docx":
            return extract_office_text(path.name, file_content)
        return ""

    def _analyze_document(self, text: str) -> dict[str, Any]:
        """Analyze document content."""
        lines = text.split("\n")
        words = text.split()

        return {
            "line_count": len([line for line in lines if line.strip()]),
            "word_count": len(words),
            "char_count": len(text),
            "avg_line_length": len(text) / max(len(lines), 1),
            "sentences": len(
                [part for part in re.split(r"(?<=[.!?])\s+", text.strip()) if part]
            ),
            "paragraphs": len(
                [part for part in re.split(r"\n\s*\n", text.strip()) if part.strip()]
            ),
            "key_terms": self._extract_key_terms(words),
        }

    def _extract_key_terms(self, words: list[str]) -> list[str]:
        """Extract key terms from text."""
        # Simple: return most common words (excluding common words)
        common = {"the", "a", "an", "and", "or", "in", "is", "to", "of", "for"}
        filtered = [w.lower() for w in words if w.lower() not in common and len(w) > 3]

        # Return top 10 most common
        counts = Counter(filtered)
        return [word for word, _ in counts.most_common(10)]

    def get_document(
        self, doc_id: str, project: str = "default", owner: str = "default"
    ) -> dict[str, Any] | None:
        """Get document details."""
        storage_key = (project, owner, doc_id)
        if self.store is not None:
            with self.store.session() as connection:
                row = connection.execute(
                    "SELECT * FROM g25_documents WHERE id = ? AND project = ? AND owner = ?",
                    (doc_id, project, owner),
                ).fetchone()
            if row is None:
                return None
            return {
                "id": row["id"],
                "filename": row["filename"],
                "format": row["format"],
                "text": row["text"],
                "analysis": json.loads(row["analysis_json"]),
                "project": row["project"],
                "owner": row["owner"],
            }
        return self.documents.get(storage_key)

    def analyze_document(
        self, doc_id: str, project: str = "default", owner: str = "default"
    ) -> dict[str, Any] | None:
        """Analyze document (public method for routes)."""
        doc = self.get_document(doc_id, project, owner)
        if not doc:
            return None
        return doc.get("analysis", {})

    def list_documents(
        self, project: str = "default", owner: str = "default"
    ) -> list[dict[str, Any]]:
        """List all processed documents."""
        if self.store is not None:
            with self.store.session() as connection:
                records = connection.execute(
                    "SELECT id, filename, analysis_json FROM g25_documents WHERE project = ? AND owner = ? ORDER BY rowid DESC",
                    (project, owner),
                ).fetchall()
            return [
                {
                    "id": row["id"],
                    "filename": row["filename"],
                    "analysis": json.loads(row["analysis_json"]),
                }
                for row in records
            ]
        return [
            {"id": d["id"], "filename": d["filename"], "analysis": d["analysis"]}
            for d in self.documents.values()
            if d.get("project") == project and d.get("owner") == owner
        ]
