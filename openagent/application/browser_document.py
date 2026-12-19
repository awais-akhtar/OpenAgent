"""HTML inspection and form filling for browser automation."""

from __future__ import annotations

from html import escape
from html.parser import HTMLParser
import json
import re
from typing import Any


class BrowserDocument(HTMLParser):
    def __init__(self) -> None:
        super().__init__()
        self.title = ""
        self._in_title = False
        self.forms: list[dict[str, Any]] = []
        self.fields: dict[str, str] = {}
        self.links: list[str] = []
        self._text: list[str] = []
        self._current_form: dict[str, Any] | None = None

    @classmethod
    def parse(cls, html: str) -> "BrowserDocument":
        parser = cls()
        parser.feed(html or "")
        return parser

    @property
    def text(self) -> str:
        return " ".join(part for part in self._text if part).strip()

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        values = {key.lower(): value or "" for key, value in attrs}
        if tag == "title":
            self._in_title = True
        elif tag == "form":
            self._current_form = {
                "id": values.get("id", ""),
                "action": values.get("action", ""),
                "method": values.get("method", "get"),
                "fields": [],
            }
            self.forms.append(self._current_form)
        elif tag in {"input", "textarea", "select"}:
            key = (
                values.get("name")
                or values.get("id")
                or values.get("placeholder")
                or f"{tag}:{len(self.fields) + 1}"
            )
            self.fields[key] = values.get("value", "")
            if self._current_form is not None:
                self._current_form["fields"].append(key)
        elif tag == "a" and values.get("href"):
            self.links.append(values["href"])

    def handle_endtag(self, tag: str) -> None:
        if tag == "title":
            self._in_title = False
        elif tag == "form":
            self._current_form = None

    def handle_data(self, data: str) -> None:
        text = data.strip()
        if not text:
            return
        if self._in_title:
            self.title += text
        else:
            self._text.append(text)


def resolve_field_selector(selector: str, fields: dict[str, str]) -> str:
    selector = selector.strip()
    if selector.startswith("#"):
        selector = selector[1:]
    if selector.startswith("[name=") and selector.endswith("]"):
        selector = selector[6:-1].strip("'\"")
    if selector in fields:
        return selector
    return selector or f"field:{len(fields) + 1}"


def render_filled_html(html: str, fields: dict[str, str]) -> str:
    if not html:
        return json.dumps({"fields": fields}, sort_keys=True)
    rendered = html
    for key, value in fields.items():
        escaped = escape(value, quote=True)
        rendered = replace_input_value(rendered, key, escaped)
    return rendered


# Tokenize complete attributes so data-name and text inside quoted attributes
# cannot be mistaken for a field's name or value.
_ATTRIBUTE = re.compile(r"""\s+([^\s=/>]+)(?:\s*=\s*("[^"]*"|'[^']*'|[^\s>]+))?""")


class _FieldTagFinder(HTMLParser):
    def __init__(self, html: str, key: str) -> None:
        super().__init__()
        self.key = key
        self.match: tuple[int, str] | None = None
        self.line_offsets = [0, *(match.end() for match in re.finditer("\n", html))]

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if self.match is not None or tag not in {"input", "textarea", "select"}:
            return
        values = dict(attrs)
        if self.key not in (values.get("name"), values.get("id")):
            return
        line, column = self.getpos()
        self.match = (self.line_offsets[line - 1] + column, self.get_starttag_text())


def replace_input_value(html: str, key: str, value: str) -> str:
    """Replace one field's value attribute. The supplied value is HTML-escaped."""
    finder = _FieldTagFinder(html, key)
    finder.feed(html)
    finder.close()
    if finder.match is not None:
        index, tag = finder.match
        replacement = replace_attr_value(tag, "value", value)
        return html[:index] + replacement + html[index + len(tag) :]
    # Unknown selectors must not create markup or terminate an HTML comment.
    label = escape(key, quote=True).replace("--", "&#45;&#45;")
    value = value.replace("--", "&#45;&#45;")
    return html + f"\n<!-- OpenAgent filled {label}={value} -->"


def replace_attr_value(tag: str, attr: str, value: str) -> str:
    """Replace the exact attribute, retaining other attributes and tag syntax."""
    name = re.match(r"<[^\s/>]+", tag)
    if name is None:
        return tag
    for match in _ATTRIBUTE.finditer(tag, name.end()):
        if match.group(1).lower() != attr.lower():
            continue
        if match.group(2) is None:
            return tag[: match.end()] + f'="{value}"' + tag[match.end() :]
        raw_value = match.group(2)
        quote = raw_value[0] if raw_value[0] in ("'", '"') else '"'
        start, end = match.span(2)
        return tag[:start] + quote + value + quote + tag[end:]
    end = tag.rfind("/>")
    if end < 0:
        end = tag.rfind(">")
    if end < 0:
        return tag
    return tag[:end] + f' {attr}="{value}"' + tag[end:]
