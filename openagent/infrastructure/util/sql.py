"""Shared SQL text helpers."""

from __future__ import annotations


def like_escape(value: object, *, escape: str = "!", lowercase: bool = False) -> str:
    """Make ``%`` and ``_`` in user text match literally inside a LIKE pattern.

    Pair the result with ``LIKE ? ESCAPE '<escape>'``. *lowercase* folds the
    text for use against ``lower(column)``.
    """
    text = str(value)
    if lowercase:
        text = text.lower()
    return (
        text.replace(escape, escape * 2)
        .replace("%", escape + "%")
        .replace("_", escape + "_")
    )
