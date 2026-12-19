"""Normalize CodeQ goal criteria and milestone titles."""

from collections.abc import Sequence


def normalize_goal_criteria(values: Sequence[str] | None, fallback: str) -> list[str]:
    if values is not None and (
        isinstance(values, (str, bytes)) or not isinstance(values, Sequence)
    ):
        raise ValueError("acceptance_criteria must be a list of strings")
    output: list[str] = []
    seen: set[str] = set()
    for value in values or ():
        if not isinstance(value, str):
            raise ValueError("each acceptance criterion must be text")
        item = value.strip()
        if not item:
            continue
        if len(item) > 5_000:
            raise ValueError(
                "each acceptance criterion must be 5,000 characters or fewer"
            )
        key = item.casefold()
        if key not in seen:
            seen.add(key)
            output.append(item)
            if len(output) > 100:
                raise ValueError("a goal may contain at most 100 acceptance criteria")
    if not output:
        item = str(fallback).strip()
        if not item:
            raise ValueError("a goal must include at least one acceptance criterion")
        output.append(item[:5_000])
    return output


def normalize_goal_milestones(values: Sequence[str] | None) -> list[str]:
    if values is not None and (
        isinstance(values, (str, bytes)) or not isinstance(values, Sequence)
    ):
        raise ValueError("milestones must be a list of titles")
    output: list[str] = []
    seen: set[str] = set()
    for value in values or ():
        if not isinstance(value, str):
            raise ValueError("each milestone title must be text")
        title = value.strip()
        if not title:
            continue
        if len(title) > 500:
            raise ValueError("milestone titles must be 500 characters or fewer")
        key = title.casefold()
        if key not in seen:
            seen.add(key)
            output.append(title)
            if len(output) > 50:
                raise ValueError("a goal may contain at most 50 milestones")
    return output or ["Complete goal"]
