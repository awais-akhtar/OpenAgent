"""Ollama model names and progress parsing."""

from __future__ import annotations

import json
import re

def ollama_pull_name(model_name: str) -> str:
    value = str(model_name or "").strip()
    if value and (len(value) > 256 or value.startswith("-") or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._:/-]*", value)):
        raise ValueError("Invalid Ollama model name.")
    aliases = {
        "phi4-mini:3.8b-instruct-q4_k_m": "phi4-mini",
        "phi4-mini:3.8b-instruct-q4_K_M": "phi4-mini",
        "qwen2.5-coder:3b-instruct-q4_k_m": "qwen2.5-coder:3b",
        "qwen2.5-coder:3b-instruct-q4_K_M": "qwen2.5-coder:3b",
        "gemma3:2b-it-q4_k_m": "gemma3:2b",
        "gemma3:2b-it-q4_K_M": "gemma3:2b",
        "deepseek-coder:1.3b-instruct-q4_k_m": "deepseek-coder:1.3b",
        "deepseek-coder:1.3b-instruct-q4_K_M": "deepseek-coder:1.3b",
        "llama3.2:3b-instruct-q4_k_m": "llama3.2:3b",
        "llama3.2:3b-instruct-q4_K_M": "llama3.2:3b",
        "qwen2.5:7b-instruct-q4_k_m": "qwen2.5:7b",
        "qwen2.5:7b-instruct-q4_K_M": "qwen2.5:7b",
    }
    return aliases.get(value, aliases.get(value.lower(), value))


def ollama_progress(line: str) -> tuple[int, str]:
    """Convert Ollama CLI or HTTP progress output into a stable percentage."""
    text = str(line or "").strip()
    status = text
    completed = 0
    total = 0
    try:
        payload = json.loads(text)
    except (TypeError, ValueError):
        payload = {}
    if isinstance(payload, dict):
        status = str(payload.get("status", status)).strip() or "Downloading model"
        try:
            completed = max(0, int(payload.get("completed", 0) or 0))
            total = max(0, int(payload.get("total", 0) or 0))
        except (TypeError, ValueError, OverflowError):
            completed = total = 0
    percent_match = re.search(r"(?<!\d)(\d{1,3})\s*%", text)
    if percent_match:
        progress = max(1, min(99, int(percent_match.group(1))))
    elif total > 0:
        progress = max(1, min(99, round(completed * 100 / total)))
    elif any(token in status.lower() for token in ("success", "complete", "writing manifest")):
        progress = 99
    elif "verifying" in status.lower():
        progress = 96
    elif "pulling manifest" in status.lower():
        progress = 3
    else:
        progress = 10
    return progress, status[:160]
