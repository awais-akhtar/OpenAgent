"""Bounded, read-only admission for a local CPU OpenVINO model bundle."""

from __future__ import annotations

import os
import json
from pathlib import Path
import stat

from openagent.infrastructure.util.files import is_link


CPU_MODEL_FILE_LIMIT_BYTES = 4 * 1024**3
CPU_MODEL_ENTRY_LIMIT = 100_000
CPU_MODEL_CONFIG_LIMIT_BYTES = 8 * 1024**2
REQUIRED_OPENVINO_FILES = (
    "config.json",
    "openvino_model.xml",
    "openvino_model.bin",
    "tokenizer.json",
)


class CPUModelAdmissionError(ValueError):
    """The selected local bundle cannot enter the bounded CPU product path."""


def _unique_config_object(pairs):
    value = {}
    for key, item in pairs:
        if key in value:
            raise CPUModelAdmissionError(
                "CPU OpenVINO config contains a duplicate field"
            )
        value[key] = item
    return value


def _reject_config_constant(value):
    raise CPUModelAdmissionError("CPU OpenVINO config contains a non-finite number")


def _admit_qwen25_config(path: Path) -> None:
    config_path = path / "config.json"
    if is_link(config_path) or not config_path.is_file():
        raise CPUModelAdmissionError("CPU OpenVINO config must be a regular local file")
    if config_path.stat().st_size > CPU_MODEL_CONFIG_LIMIT_BYTES:
        raise CPUModelAdmissionError(
            "CPU OpenVINO config exceeds its metadata byte limit"
        )
    with config_path.open("rb") as source:
        before = os.fstat(source.fileno())
        if not stat.S_ISREG(before.st_mode):
            raise CPUModelAdmissionError(
                "CPU OpenVINO config must be a regular local file"
            )
        raw = source.read(CPU_MODEL_CONFIG_LIMIT_BYTES + 1)
        after = os.fstat(source.fileno())
    if len(raw) > CPU_MODEL_CONFIG_LIMIT_BYTES:
        raise CPUModelAdmissionError(
            "CPU OpenVINO config exceeds its metadata byte limit"
        )
    current = config_path.stat()

    def descriptor_identity(info):
        return (
            info.st_dev,
            info.st_ino,
            info.st_size,
            info.st_mtime_ns,
            info.st_ctime_ns,
        )

    def path_identity(info):
        return (
            info.st_dev,
            info.st_ino,
            info.st_size,
            info.st_mtime_ns,
        )

    if (
        is_link(config_path)
        or descriptor_identity(before) != descriptor_identity(after)
        or path_identity(before) != path_identity(current)
    ):
        raise CPUModelAdmissionError("CPU OpenVINO config changed while being admitted")
    try:
        config = json.loads(
            raw.decode("utf-8"),
            object_pairs_hook=_unique_config_object,
            parse_constant=_reject_config_constant,
        )
    except (UnicodeDecodeError, json.JSONDecodeError, RecursionError) as exc:
        raise CPUModelAdmissionError(
            "CPU OpenVINO config is not valid UTF-8 JSON"
        ) from exc
    expected = {
        "model_type": "qwen2",
        "architectures": ["Qwen2ForCausalLM"],
        "hidden_size": 1536,
        "intermediate_size": 8960,
        "num_hidden_layers": 28,
        "num_attention_heads": 12,
        "num_key_value_heads": 2,
        "max_position_embeddings": 32768,
        "vocab_size": 151936,
        "tie_word_embeddings": True,
    }
    if type(config) is not dict or any(
        type(config.get(name)) is not type(value) or config.get(name) != value
        for name, value in expected.items()
    ):
        raise CPUModelAdmissionError(
            "CPU OpenVINO bundle does not match the exact local Qwen2.5-1.5B-Instruct identity"
        )


def _admit_cpu_openvino_bundle(
    path: Path, *, max_bytes: int, model_identity: str | None
) -> int:
    """Check the complete local bundle before starting or loading a worker.

    The check is deliberately limited to storage and bundle completeness. It
    does not claim that a model fits every host's RAM or has acceptable latency.
    """
    candidate = Path(path).expanduser()
    if is_link(candidate):
        raise CPUModelAdmissionError("CPU model directory cannot be a symbolic link")
    root = candidate.resolve()
    if type(max_bytes) is not int or not 0 < max_bytes <= CPU_MODEL_FILE_LIMIT_BYTES:
        raise ValueError("CPU model file budget must fit the fixed local CPU ceiling")
    if model_identity is not None and (
        type(model_identity) is not str or model_identity != "qwen2.5-1.5b-instruct"
    ):
        raise ValueError("unsupported exact CPU OpenVINO model identity")
    if not root.is_dir():
        raise CPUModelAdmissionError(f"CPU model directory does not exist: {root}")
    try:
        from openagent.adaptive_engine.residency.nvme_storage import require_nvme_path

        require_nvme_path(root)
    except (OSError, RuntimeError, ValueError) as exc:
        raise CPUModelAdmissionError(
            "CPU model bundle must reside on a proven local NVMe device"
        ) from exc
    for name in REQUIRED_OPENVINO_FILES:
        file = root / name
        if is_link(file) or not file.is_file():
            raise CPUModelAdmissionError(
                f"CPU model bundle is missing a regular {name}: {root}"
            )
    if model_identity == "qwen2.5-1.5b-instruct":
        _admit_qwen25_config(root)
    total = 0
    entries = 0

    def fail_walk(error: OSError) -> None:
        raise CPUModelAdmissionError(
            f"CPU model bundle could not be inspected: {error}"
        ) from error

    for current, dirs, files in os.walk(root, followlinks=False, onerror=fail_walk):
        entries += len(dirs) + len(files)
        if entries > CPU_MODEL_ENTRY_LIMIT:
            raise CPUModelAdmissionError(
                f"CPU model bundle contains more than {CPU_MODEL_ENTRY_LIMIT} entries"
            )
        for directory in dirs:
            if is_link(Path(current) / directory):
                raise CPUModelAdmissionError(
                    "CPU model bundle cannot contain directory symlinks"
                )
        for name in files:
            file = Path(current) / name
            if is_link(file):
                raise CPUModelAdmissionError(
                    "CPU model bundle cannot contain file symlinks"
                )
            info = file.stat()
            if not stat.S_ISREG(info.st_mode):
                raise CPUModelAdmissionError(
                    "CPU model bundle must contain regular files only"
                )
            total += info.st_size
            if total > max_bytes:
                raise CPUModelAdmissionError(
                    f"CPU model bundle uses more than {max_bytes} bytes; choose a smaller local model"
                )
    return total


def admit_cpu_openvino_bundle(
    path: Path,
    *,
    max_bytes: int = CPU_MODEL_FILE_LIMIT_BYTES,
    model_identity: str | None = None,
) -> int:
    """Expose bundle admission with one stable source-facing error contract."""
    try:
        return _admit_cpu_openvino_bundle(
            path, max_bytes=max_bytes, model_identity=model_identity
        )
    except CPUModelAdmissionError:
        raise
    except OSError as exc:
        raise CPUModelAdmissionError(
            f"CPU model bundle could not be inspected: {exc}"
        ) from exc
