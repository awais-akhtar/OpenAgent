"""Fail-closed CLI adapter for exact Qwen4 text route capture.

Multimodal rows remain outside this text-only capture. Native and public-range
candidates are compared to the independent NumPy decoder; device capture uses
the real Torch decoder on the requested CUDA/MPS device.
"""

from __future__ import annotations

from pathlib import Path
from typing import Sequence

from .device_capture import (
    CaptureError,
    add_text_capture_arguments,
    run_capture_command,
    DEFAULT_EVIDENCE,
    DEFAULT_RECEIPTS,
)
from .native_family_capture import (
    capture_native_text_route,
    resolve_text_capture_libraries,
    text_capture_cli_options,
)

ADMITTED_MODEL_TYPES = ("qwen4_exp_text",)
ADMITTED_SOURCE_FORMATS = ("F32", "F16", "BF16")
ADMITTED_BACKENDS = ("native", "device", "public-range")


def capture_qwen4_route(
    checkpoint: str | Path,
    *,
    model_type: str = "qwen4_exp_text",
    source_format: str,
    backend: str = "native",
    library: str | Path | None = None,
    runtime_library: str | Path | None = None,
    device: str | None = None,
    prompt_ids: Sequence[int],
    max_tokens: int = 4,
    recovery_tokens: int = 2,
    context_tokens: int = 64,
    max_weight_bytes: int = 128 * 1024**3,
    max_runtime_bytes: int = 32 * 1024**3,
    case_id: str | None = None,
    tolerance: float = 1e-3,
    evidence_root: str | Path = DEFAULT_EVIDENCE,
    receipts_path: str | Path = DEFAULT_RECEIPTS,
):
    if model_type not in ADMITTED_MODEL_TYPES:
        raise CaptureError(
            "Qwen4 capture currently supports only the exact text identity; "
            "multimodal media evidence is not implemented"
        )
    if backend == "native" and library is None:
        raise CaptureError(
            "compiled native Qwen4 library is required for native capture"
        )
    if backend == "public-range" and (library is None or runtime_library is None):
        raise CaptureError(
            "Qwen4 public-range capture requires both compiled Qwen4 and Segment/Edge libraries"
        )
    if backend == "device" and (type(device) is not str or not device):
        raise CaptureError("Qwen4 device capture requires an explicit CUDA/MPS device")
    return capture_native_text_route(
        "qwen4",
        checkpoint,
        library=library,
        runtime_library=runtime_library,
        source_format=source_format,
        backend=backend,
        execution_device=device,
        prompt_ids=prompt_ids,
        max_tokens=max_tokens,
        recovery_tokens=recovery_tokens,
        context_tokens=context_tokens,
        max_weight_bytes=max_weight_bytes,
        max_runtime_bytes=max_runtime_bytes,
        case_id=case_id,
        tolerance=tolerance,
        evidence_root=evidence_root,
        receipts_path=receipts_path,
    )


def add_qwen4_subparser(subparsers) -> None:
    p = subparsers.add_parser(
        "qwen4",
        help="capture an exact Qwen4 native, device, or public-range text route",
    )
    p.add_argument("--checkpoint", required=True, type=Path)
    p.add_argument(
        "--model-type", choices=ADMITTED_MODEL_TYPES, default="qwen4_exp_text"
    )
    p.add_argument("--source-format", required=True, choices=ADMITTED_SOURCE_FORMATS)
    p.add_argument("--backend", choices=ADMITTED_BACKENDS, default="native")
    p.add_argument("--device", help="explicit CUDA/MPS device for --backend device")
    p.add_argument("--library", type=Path)
    p.add_argument(
        "--build-directory",
        type=Path,
        help="compile native_qwen4.c into this directory before capture",
    )
    p.add_argument(
        "--runtime-library",
        type=Path,
        help="compiled Segment/Edge runtime for --backend public-range",
    )
    p.add_argument(
        "--build-runtime-directory",
        type=Path,
        help="build the Segment/Edge runtime into this directory for public-range capture",
    )
    add_text_capture_arguments(p)


def run_qwen4_subcommand(args) -> int:
    return run_capture_command(
        lambda: _capture_from_args(args),
        (CaptureError, ValueError, OSError, ImportError),
    )


def _capture_from_args(args):
    library, runtime_library = resolve_text_capture_libraries(args, "qwen4", "Qwen4")
    return capture_qwen4_route(
        args.checkpoint,
        model_type=args.model_type,
        library=library,
        runtime_library=runtime_library,
        **text_capture_cli_options(args),
    )


__all__ = [
    "CaptureError",
    "ADMITTED_BACKENDS",
    "ADMITTED_MODEL_TYPES",
    "ADMITTED_SOURCE_FORMATS",
    "capture_qwen4_route",
    "add_qwen4_subparser",
    "run_qwen4_subcommand",
]
