"""Shared stdlib multipart parsing for HTTP route handlers."""

from __future__ import annotations

from itertools import pairwise
import re


def parse_multipart_boundary(content_type: str) -> bytes:
    """Extract a multipart boundary using the route handlers' legacy rules."""
    if type(content_type) is not str:
        return b""
    for parameter in content_type.split(";"):
        parameter = parameter.strip()
        if parameter.lower().startswith("boundary="):
            value = parameter[9:]
            if value.startswith('"') and value.endswith('"'):
                value = value[1:-1]
            try:
                encoded = value.encode("ascii")
            except UnicodeEncodeError:
                return b""
            if 1 <= len(encoded) <= 70 and all(33 <= byte <= 126 for byte in encoded):
                return encoded
            return b""
    return b""


def parse_multipart_parts(body: bytes, boundary: bytes) -> list[dict[str, object]]:
    """Return each part's headers, disposition fields, type, and raw bytes."""
    if type(body) is not bytes or type(boundary) is not bytes or not boundary:
        return []
    parts: list[dict[str, object]] = []
    # A delimiter starts a line. Splitting on its bytes anywhere can truncate
    # an uploaded file containing the same byte sequence inside its payload.
    markers = re.finditer(
        rb"(?m)^--" + re.escape(boundary) + rb"(?=--(?:\r?$)|\r?$)", body
    )
    for index, (current, following) in enumerate(pairwise(markers)):
        if index >= 1024:
            raise ValueError("Multipart request has too many parts.")
        if body[current.end() : current.end() + 2] == b"--":
            break
        raw_part = body[current.end() : following.start()]
        # Remove only the line breaks that belong to the delimiters: file bytes
        # may themselves end in newlines or "--".
        raw_part = raw_part.removeprefix(
            b"\r\n" if raw_part.startswith(b"\r\n") else b"\n"
        )
        raw_part = raw_part.removesuffix(
            b"\r\n" if raw_part.endswith(b"\r\n") else b"\n"
        )
        header_end = raw_part.find(b"\r\n\r\n")
        offset = 4
        if header_end == -1:
            header_end = raw_part.find(b"\n\n")
            offset = 2
        if header_end == -1:
            continue

        headers_raw = raw_part[:header_end].decode("utf-8", errors="replace")
        content = raw_part[header_end + offset :]
        headers: dict[str, str] = {}
        for line in headers_raw.splitlines():
            if ":" not in line:
                continue
            key, value = line.split(":", 1)
            headers[key.strip().lower()] = value.strip()

        disposition = headers.get("content-disposition", "")
        name_match = re.search(r'(?:^|;\s*)name="([^"]*)"', disposition, re.IGNORECASE)
        filename_match = re.search(
            r'(?:^|;\s*)filename="([^"]*)"', disposition, re.IGNORECASE
        )
        parts.append(
            {
                "headers": headers,
                "name": name_match.group(1) if name_match else "",
                "filename": filename_match.group(1) if filename_match else "",
                "content_type": headers.get("content-type", ""),
                "content": content,
            }
        )
    return parts
