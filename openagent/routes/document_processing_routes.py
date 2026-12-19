"""Deep document processing route contracts."""

from __future__ import annotations

from dataclasses import dataclass
from http import HTTPStatus
from urllib.parse import parse_qs
from typing import Any
from ..domain.documents.document_processing import DocumentProcessing
from ..model_gateway import ProviderUnavailableError
from . import (
    BinaryRouteResult,
    JsonRouteResult,
    decoded_path_identifier,
    finite_float,
    strict_int,
)
from .request_parsing import bad_request, conflict, error_result, not_found
from ._contracts import route_contract


ROUTE_GROUP = "document_processing"
ROUTES = (
    ("GET", "/api/document/{id}/annotations"),
    ("GET", "/api/document/{id}/source"),
    ("GET", "/api/document/{id}/artifacts/{artifact_id}/content"),
    ("POST", "/api/documents/import-pdf"),
    ("POST", "/api/documents/import"),
    ("POST", "/api/document/{id}/extract-pdf-text"),
    ("POST", "/api/document/{id}/render-preview"),
    ("POST", "/api/document/{id}/render-page"),
    ("POST", "/api/document/{id}/ocr-page"),
    ("POST", "/api/document/{id}/annotations"),
    ("POST", "/api/document/{id}/ocr-overlay"),
    ("POST", "/api/document/{id}/redact"),
    ("POST", "/api/document/{id}/export-pdf"),
    ("POST", "/api/document/{id}/export-docx"),
    ("POST", "/api/document/{id}/export-pptx"),
    ("POST", "/api/document/{id}/export-xlsx"),
    ("POST", "/api/documents/compare"),
    ("POST", "/api/documents/export-zip"),
)
_DOCUMENT_ACTION_SUFFIXES = tuple(
    path.removeprefix("/api/document/{id}")
    for method, path in ROUTES
    if method == "POST" and path.startswith("/api/document/{id}/")
)


def contract() -> dict[str, Any]:
    return route_contract(ROUTE_GROUP, ROUTES)


@dataclass(frozen=True)
class DocumentProcessingGetDependencies:
    processing: DocumentProcessing
    auth_scope_owner: Any


def handle_get(
    path: str, deps: DocumentProcessingGetDependencies, query: str = ""
) -> JsonRouteResult | BinaryRouteResult | None:
    # This adapter is offered every GET by the runtime. Do not validate an
    # unrelated route's query or consume its response.
    if not path.startswith("/api/document/"):
        return None
    query_values = parse_qs(query, keep_blank_values=True)
    if "project" in query_values and not query_values["project"][0].strip():
        return JsonRouteResult(
            {"error": "project must not be empty."}, HTTPStatus.BAD_REQUEST
        )
    project = (query_values.get("project") or ["default"])[0].strip() or "default"
    if path.startswith("/api/document/") and path.endswith("/source"):
        doc_id = (
            decoded_path_identifier(path, "/api/document/", "/source") or ""
        ).strip("/")
        if not doc_id:
            return JsonRouteResult(
                {"error": "Invalid document identifier."}, HTTPStatus.BAD_REQUEST
            )
        try:
            artifact = deps.processing.read_imported_source_pdf(
                doc_id, owner=deps.auth_scope_owner(), project=project
            )
            return BinaryRouteResult(
                body=artifact["content"],
                content_type=artifact["content_type"],
                filename=artifact["filename"],
            )
        except KeyError as exc:
            return not_found(exc)
        except ValueError as exc:
            return conflict(exc)
    if (
        path.startswith("/api/document/")
        and "/artifacts/" in path
        and path.endswith("/content")
    ):
        remainder = decoded_path_identifier(path, "/api/document/", "/content") or ""
        doc_id, separator, artifact_id = remainder.partition("/artifacts/")
        if not separator or not doc_id or not artifact_id or "/" in artifact_id:
            return JsonRouteResult(
                {"error": "Invalid document artifact identifier."},
                HTTPStatus.BAD_REQUEST,
            )
        try:
            artifact = deps.processing.read_artifact(
                doc_id, artifact_id, owner=deps.auth_scope_owner(), project=project
            )
            return BinaryRouteResult(
                body=artifact["content"],
                content_type=artifact["content_type"],
                filename=artifact["filename"],
            )
        except KeyError as exc:
            return not_found(exc)
        except ValueError as exc:
            return conflict(exc)
    if path.startswith("/api/document/") and path.endswith("/annotations"):
        doc_id = (
            decoded_path_identifier(path, "/api/document/", "/annotations") or ""
        ).strip("/")
        try:
            return JsonRouteResult(
                {
                    "annotations": deps.processing.annotations(
                        doc_id, owner=deps.auth_scope_owner(), project=project
                    )
                }
            )
        except KeyError as exc:
            return not_found(exc)
        except ValueError as exc:
            return bad_request(exc)
    return None


@dataclass(frozen=True)
class DocumentProcessingRouteDependencies:
    processing: DocumentProcessing
    payload_owner: Any
    read_json: Any
    gateway: Any = None


def handle_post(
    path: str, deps: DocumentProcessingRouteDependencies
) -> JsonRouteResult | None:
    is_known_path = (
        path
        in {
            "/api/documents/import-pdf",
            "/api/documents/import",
            "/api/documents/export-zip",
        }
        or (
            path.startswith("/api/document/")
            and any(path.endswith(suffix) for suffix in _DOCUMENT_ACTION_SUFFIXES)
        )
        or path == "/api/documents/compare"
    )
    if not is_known_path:
        return None
    payload = deps.read_json()
    owner = deps.payload_owner(payload, "local")
    raw_project = payload.get("project", "default")
    if not str(raw_project).strip():
        return JsonRouteResult(
            {"error": "project must not be empty."}, HTTPStatus.BAD_REQUEST
        )
    project = str(raw_project).strip()
    try:
        if path == "/api/documents/import-pdf":
            result = deps.processing.import_pdf(
                filename=str(payload.get("filename", "document.pdf")),
                content=deps.processing.decode_base64(
                    str(payload.get("content_base64", ""))
                ),
                project=project,
                owner=owner,
                title=str(payload.get("title", "")),
            )
            return JsonRouteResult(result, HTTPStatus.CREATED)
        if path == "/api/documents/import":
            result = deps.processing.import_office_or_text(
                filename=str(payload.get("filename", "document.txt")),
                content=deps.processing.decode_base64(
                    str(payload.get("content_base64", ""))
                ),
                project=project,
                owner=owner,
                title=str(payload.get("title", "")),
            )
            return JsonRouteResult(result, HTTPStatus.CREATED)
        if path.startswith("/api/document/") and path.endswith("/extract-pdf-text"):
            doc_id = (
                decoded_path_identifier(path, "/api/document/", "/extract-pdf-text")
                or ""
            ).strip("/")
            return JsonRouteResult(
                deps.processing.extract_document_text(
                    doc_id, owner=owner or "local", project=project
                )
            )
        if path.startswith("/api/document/") and path.endswith("/render-preview"):
            doc_id = (
                decoded_path_identifier(path, "/api/document/", "/render-preview") or ""
            ).strip("/")
            return JsonRouteResult(
                deps.processing.render_preview(
                    doc_id, owner=owner or "local", project=project
                )
            )
        if path.startswith("/api/document/") and path.endswith("/render-page"):
            doc_id = (
                decoded_path_identifier(path, "/api/document/", "/render-page") or ""
            ).strip("/")
            return JsonRouteResult(
                deps.processing.render_pdf_page(
                    doc_id,
                    page=strict_int(payload.get("page", 0), "page"),
                    scale=finite_float(payload.get("scale", 1.5), "scale"),
                    owner=owner or "local",
                    project=project,
                )
            )
        if path.startswith("/api/document/") and path.endswith("/ocr-page"):
            doc_id = (
                decoded_path_identifier(path, "/api/document/", "/ocr-page") or ""
            ).strip("/")
            if deps.gateway is None:
                return JsonRouteResult(
                    {
                        "error": "Local vision transcription is unavailable on this server."
                    },
                    HTTPStatus.SERVICE_UNAVAILABLE,
                )
            try:
                result = deps.processing.recognize_pdf_page_text(
                    doc_id,
                    page=strict_int(payload.get("page", 0), "page"),
                    owner=owner or "local",
                    project=project,
                    gateway=deps.gateway,
                )
            except KeyError as exc:
                return not_found(exc)
            except ValueError as exc:
                return bad_request(exc)
            except ProviderUnavailableError as exc:
                return error_result(HTTPStatus.SERVICE_UNAVAILABLE, exc)
            return JsonRouteResult(result)
        if path.startswith("/api/document/") and path.endswith("/annotations"):
            doc_id = (
                decoded_path_identifier(path, "/api/document/", "/annotations") or ""
            ).strip("/")
            return JsonRouteResult(
                {
                    "annotation": deps.processing.add_annotation(
                        doc_id,
                        page=strict_int(payload.get("page", 0), "page"),
                        kind=str(payload.get("kind", "note")),
                        geometry=payload.get("geometry")
                        if isinstance(payload.get("geometry"), dict)
                        else {},
                        text=str(payload.get("text", "")),
                        metadata=payload.get("metadata")
                        if isinstance(payload.get("metadata"), dict)
                        else {},
                        owner=owner or "local",
                        project=project,
                    )
                },
                HTTPStatus.CREATED,
            )
        if path.startswith("/api/document/") and path.endswith("/ocr-overlay"):
            doc_id = (
                decoded_path_identifier(path, "/api/document/", "/ocr-overlay") or ""
            ).strip("/")
            blocks = payload.get("blocks")
            return JsonRouteResult(
                {
                    "overlay": deps.processing.add_ocr_overlay(
                        doc_id,
                        page=strict_int(payload.get("page", 0), "page"),
                        text=str(payload.get("text", "")),
                        blocks=[item for item in blocks if isinstance(item, dict)]
                        if isinstance(blocks, list)
                        else [],
                        owner=owner or "local",
                        project=project,
                    )
                },
                HTTPStatus.CREATED,
            )
        if path.startswith("/api/document/") and path.endswith("/redact"):
            doc_id = (
                decoded_path_identifier(path, "/api/document/", "/redact") or ""
            ).strip("/")
            patterns = payload.get("patterns")
            return JsonRouteResult(
                deps.processing.redact_text(
                    doc_id,
                    [str(item) for item in patterns]
                    if isinstance(patterns, list)
                    else [],
                    replacement=str(payload.get("replacement", "[REDACTED]")),
                    owner=owner or "local",
                    project=project,
                )
            )
        if path.startswith("/api/document/") and path.endswith("/export-pdf"):
            doc_id = (
                decoded_path_identifier(path, "/api/document/", "/export-pdf") or ""
            ).strip("/")
            return JsonRouteResult(
                deps.processing.export_pdf(
                    doc_id,
                    owner=owner or "local",
                    project=project,
                    signing_key=str(payload.get("signing_key", "")),
                )
            )
        if path.startswith("/api/document/") and path.endswith("/export-docx"):
            doc_id = (
                decoded_path_identifier(path, "/api/document/", "/export-docx") or ""
            ).strip("/")
            return JsonRouteResult(
                deps.processing.export_docx(
                    doc_id, owner=owner or "local", project=project
                )
            )
        if path.startswith("/api/document/") and path.endswith("/export-pptx"):
            doc_id = (
                decoded_path_identifier(path, "/api/document/", "/export-pptx") or ""
            ).strip("/")
            return JsonRouteResult(
                deps.processing.export_pptx(
                    doc_id, owner=owner or "local", project=project
                )
            )
        if path.startswith("/api/document/") and path.endswith("/export-xlsx"):
            doc_id = (
                decoded_path_identifier(path, "/api/document/", "/export-xlsx") or ""
            ).strip("/")
            return JsonRouteResult(
                deps.processing.export_xlsx(
                    doc_id, owner=owner or "local", project=project
                )
            )
        if path == "/api/documents/compare":
            return JsonRouteResult(
                deps.processing.compare(
                    str(payload.get("left_doc_id", "")),
                    str(payload.get("right_doc_id", "")),
                    owner=owner or "local",
                    project=project,
                )
            )
        if path == "/api/documents/export-zip":
            doc_ids = (
                [str(item) for item in payload.get("doc_ids", [])]
                if isinstance(payload.get("doc_ids"), list)
                else []
            )
            return JsonRouteResult(
                deps.processing.export_zip(
                    doc_ids=doc_ids, project=project, owner=owner or "local"
                )
            )
    except KeyError as exc:
        return not_found(exc)
    except ValueError as exc:
        return bad_request(exc)
    return None
