"""Text extraction from local PDF and Office files."""

from __future__ import annotations

import re
import zipfile
from io import BytesIO
from typing import Any
from xml.etree import ElementTree

from openagent.infrastructure.util.limits import MIB


def extract_pdf_text(content: bytes) -> str:
    try:
        import pypdfium2 as pdfium

        doc = pdfium.PdfDocument(content)
        pages = []
        try:
            for i in range(len(doc)):
                page = doc[i]
                textpage = None
                try:
                    textpage = page.get_textpage()
                    pages.append(textpage.get_text_range().strip())
                finally:
                    try:
                        if textpage is not None:
                            textpage.close()
                    finally:
                        page.close()
        finally:
            doc.close()
        return "\n".join(p for p in pages if p).strip()
    except Exception:
        pass
    try:
        from pypdf import PdfReader

        reader = PdfReader(BytesIO(content))
        return "\n".join(
            (page.extract_text() or "").strip() for page in reader.pages
        ).strip()
    except Exception:
        pass
    pieces = []
    for block in re.findall(rb"\bBT\b(.*?)\bET\b", content, re.DOTALL):
        for value in re.findall(rb"\((.*?)\)\s*Tj\b", block, re.DOTALL):
            text = value.decode("latin-1").strip()
            if text:
                pieces.append(text)
    return " ".join(pieces)


def decode_text(data: bytes) -> str:
    # UTF-16 only with a BOM: without one, almost any even-length byte string
    # "decodes" as UTF-16, turning Latin-1 text into garbage.
    encodings = ["utf-8-sig"]
    if data[:2] in (b"\xff\xfe", b"\xfe\xff"):
        encodings.append("utf-16")
    encodings.append("cp1252")
    for encoding in encodings:
        try:
            return data.decode(encoding).strip()
        except UnicodeDecodeError:
            continue
    return data.decode("latin-1").strip()


def _require_readable_pdf(content: bytes) -> None:
    try:
        import pypdfium2 as pdfium
    except ImportError:
        return
    try:
        pdfium.PdfDocument(content).close()
    except pdfium.PdfiumError as exc:
        raise ValueError(
            "This file is not a readable PDF (damaged or password-protected)."
        ) from exc


def _docx_blocks(container: Any) -> list[str]:
    """Paragraph and table-cell text of a Word body or cell, in document order."""
    blocks: list[str] = []
    for item in container.iter_inner_content():
        if hasattr(item, "rows"):
            for row in item.rows:
                # A merged cell is reported once per grid column it spans.
                cells = {cell._tc: cell for cell in row.cells}
                line = "\t".join(
                    " ".join(_docx_blocks(cell)) for cell in cells.values()
                )
                if line.strip():
                    blocks.append(line)
        elif item.text.strip():
            blocks.append(item.text.strip())
    return blocks


def _xlsx_text(content: bytes) -> str:
    from openpyxl import load_workbook

    workbook = load_workbook(BytesIO(content), read_only=True, data_only=True)
    try:
        lines = []
        for sheet in workbook.worksheets:
            for row in sheet.iter_rows(values_only=True):
                line = "\t".join(
                    "" if value is None else str(value) for value in row
                ).rstrip("\t")
                if line:
                    lines.append(line)
        return "\n".join(lines)
    finally:
        workbook.close()


def _pptx_text(content: bytes) -> str:
    from pptx import Presentation

    lines: list[str] = []

    def walk(shapes: Any) -> None:
        for shape in shapes:
            if hasattr(shape, "shapes"):
                walk(shape.shapes)
            elif shape.has_text_frame:
                lines.append(shape.text_frame.text.strip())
            elif getattr(shape, "has_table", False):
                lines.extend(
                    "\t".join(cell.text for cell in row.cells).strip()
                    for row in shape.table.rows
                )

    for slide in Presentation(BytesIO(content)).slides:
        walk(slide.shapes)
        if slide.has_notes_slide and slide.notes_slide.notes_text_frame is not None:
            lines.append(slide.notes_slide.notes_text_frame.text.strip())
    return "\n".join(line for line in lines if line)


def extract_office_text(filename: str, content: bytes) -> str:
    lowered = filename.lower()
    if lowered.endswith(".odt"):
        try:
            with zipfile.ZipFile(BytesIO(content)) as archive:
                _validate_office_archive(archive)
                root = ElementTree.fromstring(archive.read("content.xml"))
            paragraphs = []
            for element in root.iter():
                if element.tag.rsplit("}", 1)[-1] in {"p", "h"}:
                    text = "".join(element.itertext()).strip()
                    if text:
                        paragraphs.append(text)
            return "\n\n".join(paragraphs)
        except (KeyError, ElementTree.ParseError, zipfile.BadZipFile):
            return ""
    if lowered.endswith(".rtf"):
        return _extract_rtf_text(content)
    if lowered.endswith((".docx", ".pptx", ".xlsx")):
        try:
            with zipfile.ZipFile(BytesIO(content)) as archive:
                _validate_office_archive(archive)
        except zipfile.BadZipFile:
            return ""
    parsers = {
        ".docx": lambda data: "\n\n".join(_docx_blocks(_word_document(data))),
        ".xlsx": _xlsx_text,
        ".pptx": _pptx_text,
    }
    parser = parsers.get(lowered[-5:])
    if parser is not None:
        try:
            # What the parser reads is the answer, even when empty: the raw XML
            # below also holds layout boilerplate the author never wrote.
            return parser(content)
        except Exception:
            pass
    if lowered.endswith((".docx", ".pptx", ".xlsx")):
        try:
            with zipfile.ZipFile(BytesIO(content)) as archive:
                xml_text = []
                for name in archive.namelist():
                    if name.endswith(".xml") and any(
                        part in name for part in ("word/", "ppt/", "xl/")
                    ):
                        raw = archive.read(name).decode("utf-8", errors="replace")
                        cleaned = re.sub(r"<[^>]+>", " ", raw)
                        xml_text.append(re.sub(r"\s+", " ", cleaned).strip())
                return "\n".join(part for part in xml_text if part)
        except zipfile.BadZipFile:
            return ""
    return decode_text(content)


def _word_document(content: bytes) -> Any:
    from docx import Document as WordDocument

    return WordDocument(BytesIO(content))


def _validate_office_archive(archive: zipfile.ZipFile) -> None:
    """Bound archive expansion before Office parsers materialize XML members."""
    members = archive.infolist()
    if len(members) > 10_000:
        raise ValueError("Office archive contains too many members.")
    expanded_total = 0
    names: set[str] = set()
    for member in members:
        if member.filename in names:
            raise ValueError("Office archive contains duplicate member names.")
        names.add(member.filename)
        if member.is_dir():
            continue
        if member.file_size < 0 or member.file_size > 32 * MIB:
            raise ValueError(
                "Office archive member exceeds the 32 MiB extraction limit."
            )
        expanded_total += member.file_size
        if expanded_total > 128 * MIB:
            raise ValueError("Office archive exceeds the 128 MiB extraction limit.")
        if member.file_size > 1024 * 1024 and member.compress_size == 0:
            raise ValueError("Office archive contains an invalid compressed member.")
        if member.compress_size and member.file_size > max(
            1024 * 1024, member.compress_size * 200
        ):
            raise ValueError(
                "Office archive member exceeds the compression-ratio limit."
            )
        expanded = 0
        with archive.open(member, "r") as source:
            while True:
                block = source.read(min(1024 * 1024, member.file_size - expanded + 1))
                if not block:
                    break
                expanded += len(block)
                if expanded > member.file_size:
                    raise ValueError(
                        "Office archive member expanded beyond its declared size."
                    )


_RTF_CONTROL = re.compile(r"\\([A-Za-z]+)(-?\d+)? ?")
_RTF_DESTINATION = re.compile(r"\\([A-Za-z]+)")


def _skip_rtf_fallback(raw: str, index: int, count: int) -> int:
    """Skip RTF ANSI fallback characters without crossing a group boundary."""
    for _ in range(count):
        if index >= len(raw) or raw[index] in "{}":
            break
        if raw[index] == "\\" and index + 1 < len(raw):
            if raw[index + 1] == "'" and index + 3 < len(raw):
                index += 4
            else:
                control = _RTF_CONTROL.match(raw, index)
                index = control.end() if control else index + 2
        else:
            index += 1
    return index


def _extract_rtf_text(content: bytes) -> str:
    raw = content.decode("cp1252", errors="replace")
    if not re.match(r"^\s*\{\\rtf", raw):
        return ""
    ignored_groups = {
        "colortbl",
        "datastore",
        "filetbl",
        "fonttbl",
        "generator",
        "info",
        "listoverridetable",
        "listtable",
        "object",
        "pict",
        "stylesheet",
        "xmlopen",
        "xmlattrname",
        "xmlattrvalue",
        "fldinst",
    }
    ignored = [False]
    fallback_lengths = [1]
    output: list[str] = []
    index = 0
    while index < len(raw):
        char = raw[index]
        if char == "{":
            probe = index + 1
            while probe < len(raw) and raw[probe].isspace():
                probe += 1
            optional_destination = raw.startswith(r"\*", probe)
            if optional_destination:
                probe += 2
                while probe < len(raw) and raw[probe].isspace():
                    probe += 1
            destination = _RTF_DESTINATION.match(raw, probe)
            ignored.append(
                ignored[-1]
                or optional_destination
                or bool(destination and destination.group(1).lower() in ignored_groups)
            )
            fallback_lengths.append(fallback_lengths[-1])
            index += 1
            continue
        if char == "}":
            if len(ignored) > 1:
                ignored.pop()
                fallback_lengths.pop()
            index += 1
            continue
        if char != "\\":
            if not ignored[-1] and char not in "\r\n":
                output.append(char)
            index += 1
            continue
        if index + 1 >= len(raw):
            break
        symbol = raw[index + 1]
        if symbol in "\\{}":
            if not ignored[-1]:
                output.append(symbol)
            index += 2
            continue
        if symbol == "'" and index + 3 < len(raw):
            try:
                decoded = bytes([int(raw[index + 2 : index + 4], 16)]).decode("cp1252")
            except (ValueError, UnicodeDecodeError):
                decoded = ""
            if not ignored[-1]:
                output.append(decoded)
            index += 4
            continue
        control = _RTF_CONTROL.match(raw, index)
        if control:
            word = control.group(1).lower()
            end = control.end()
            if word == "uc" and control.group(2):
                fallback_lengths[-1] = max(0, min(32767, int(control.group(2))))
            if not ignored[-1]:
                if word in {"par", "line"}:
                    output.append("\n")
                elif word == "tab":
                    output.append("\t")
                elif word == "u" and control.group(2):
                    codepoint = int(control.group(2))
                    codepoint = codepoint if codepoint >= 0 else codepoint + 65536
                    # Out-of-range values would make chr() raise and abort the import.
                    output.append(chr(codepoint) if 0 <= codepoint <= 0xFFFF else "�")
                    end = _skip_rtf_fallback(raw, end, fallback_lengths[-1])
            if word == "bin" and control.group(2):
                end += max(0, int(control.group(2)))
            index = min(end, len(raw))
            continue
        if not ignored[-1] and symbol == "~":
            output.append(" ")
        elif not ignored[-1] and symbol == "_":
            output.append("-")
        index += 2
    text = "".join(output)
    # RTF writes astral characters as two UTF-16 \u escapes; join the pair and
    # replace any lone surrogate, which SQLite cannot encode.
    text = text.encode("utf-16-le", "surrogatepass").decode("utf-16-le", "replace")
    text = re.sub(r"[ \t]{2,}", " ", text)
    text = re.sub(r"[ \t]+\n", "\n", text)
    return re.sub(r"\n{3,}", "\n\n", text).strip()
