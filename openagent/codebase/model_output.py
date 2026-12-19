"""Parsing and recovery of structured CodeQ model responses."""

from __future__ import annotations

import json
import re
from typing import Any


class ModelOutputParser:
    @staticmethod
    def _salvage_first_edit(text: str, start: int) -> dict[str, Any] | None:
        """Recover the first edit from a reply whose first action never closes.

        Run current75 (granite4:7b-a1b-h) answered with `"arguments": {"path":
        ..., "search": ..., "replace": ..., "actions": [ ... ` -- the model
        restarted the action list inside its own arguments and looped until
        the output cap. The leading key/value pairs are still complete JSON
        strings, so they are read one by one until the shape breaks. The edit
        is then validated like any other: a wrong search or broken syntax is
        still refused.
        """
        head = re.compile(r'\s*\{\s*"tool"\s*:\s*"(\w+)"\s*,\s*"arguments"\s*:\s*\{')
        match = head.match(text, start)
        if not match:
            return None
        tool = match.group(1)
        decoder = json.JSONDecoder()
        position = match.end()
        arguments: dict[str, Any] = {}
        pair = re.compile(r'\s*,?\s*"(\w+)"\s*:\s*')
        while True:
            key_match = pair.match(text, position)
            if not key_match or text[key_match.end() : key_match.end() + 1] != '"':
                break
            try:
                value, end = decoder.raw_decode(text, key_match.end())
            except json.JSONDecodeError:
                break
            if not isinstance(value, str):
                break
            arguments[key_match.group(1)] = value
            position = end
        required = {
            "patch_file": {"path", "search", "replace"},
            "write_file": {"path", "content"},
        }.get(tool)
        if required is None or not required <= set(arguments):
            return None
        return {
            "tool": tool,
            "arguments": {key: arguments[key] for key in sorted(arguments)},
        }

    @staticmethod
    def _compact_rejected_response(parsed: dict[str, Any]) -> dict[str, Any]:
        """Describe a rejected action batch without replaying its file contents.

        Run current72 (granite4:7b-a1b-h) answered a rewrite retry by repeating
        the ten full-file writes it had just been refused for: the retry prompt
        had quoted that whole response back, several thousand tokens of the
        very text to avoid. The model needs to know which tools and paths were
        refused and why, which the rejection reasons carry; the contents only
        anchor it to the mistake.
        """
        actions = parsed.get("actions", []) if isinstance(parsed, dict) else []
        described: list[dict[str, Any]] = []
        for action in actions if isinstance(actions, list) else []:
            if not isinstance(action, dict):
                continue
            arguments = (
                action.get("arguments")
                if isinstance(action.get("arguments"), dict)
                else {}
            )
            described.append(
                {
                    "tool": str(action.get("tool", "")),
                    "path": str(arguments.get("path", "") or ""),
                    "content_chars": len(str(arguments.get("content", "") or "")),
                }
            )
        return {
            "summary": str(
                parsed.get("summary", "") if isinstance(parsed, dict) else ""
            )[:300],
            "actions": described[:24],
        }

    @staticmethod
    def _extract_json(value: str) -> dict[str, Any]:
        text = value.strip()
        fenced = re.search(r"```(?:json)?\s*(\{[\s\S]*?\})\s*```", text, re.I)
        candidates = [fenced.group(1)] if fenced else []
        first, last = text.find("{"), text.rfind("}")
        if first >= 0 and last > first:
            candidates.append(text[first : last + 1])
        candidates.append(text)
        for candidate in candidates:
            try:
                parsed = json.loads(candidate)
                if isinstance(parsed, dict):
                    return parsed
            except json.JSONDecodeError:
                continue
        return ModelOutputParser._salvage_truncated_actions(text)

    @staticmethod
    def _decode_salvaged_summary(raw: str) -> str:
        """Decode a JSON string body cut from a reply; keep the raw text when an escape is invalid."""
        try:
            return json.loads('"' + raw + '"')
        except ValueError:
            return raw

    @staticmethod
    def _salvage_truncated_actions(text: str) -> dict[str, Any]:
        """Recover the complete actions from a reply cut off by the output limit.

        A small local model that lists several edits in one reply can run past
        the response cap mid-string, and the whole batch was then lost as
        unparsable. Every action object closed before the cut is intact JSON
        the model meant to send, so those are kept and the batch is marked
        truncated; the caller still validates each action as usual.
        """
        marker = re.search(r'"actions"\s*:\s*\[', text)
        if not marker:
            return {}
        decoder = json.JSONDecoder()
        position = marker.end()
        actions: list[dict[str, Any]] = []
        while True:
            while position < len(text) and text[position] in " \n\t\r,":
                position += 1
            if position >= len(text) or text[position] != "{":
                break
            try:
                action, end = decoder.raw_decode(text, position)
            except json.JSONDecodeError:
                break
            if isinstance(action, dict):
                actions.append(action)
            position = end
        if not actions:
            first = ModelOutputParser._salvage_first_edit(text, marker.end())
            if first is None:
                return {}
            actions = [first]
        summary = re.search(r'"summary"\s*:\s*"((?:[^"\\]|\\.)*)"', text)
        return {
            "summary": ModelOutputParser._decode_salvaged_summary(summary.group(1))
            if summary
            else "",
            "actions": actions,
            "done": False,
            "truncated": True,
        }
