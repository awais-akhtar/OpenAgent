"""Exact native/device Inkling standalone text route capture.

The standalone ``inkling_text`` identity is text-only and its inventory
planner rejects MTP components. The multimodal ``inkling_mm_model`` identity
has separate MTP/media obligations and is not handled by this runner.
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

ADMITTED_SOURCE_FORMATS = ("F32", "F16", "BF16")
ADMITTED_BACKENDS = ("native", "device", "public-range")


def capture_inkling_route(
    checkpoint: str | Path,
    *,
    source_format: str,
    backend: str = "native",
    library: str | Path | None = None,
    runtime_library: str | Path | None = None,
    device: str | None = None,
    model_type: str = "inkling_text",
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
    if model_type != "inkling_text":
        raise CaptureError(
            "Inkling text capture rejects inkling_mm_model: actual media plus target/draft "
            "speculative evidence is required for that identity"
        )
    if backend in ("native", "public-range"):
        if library is None:
            raise CaptureError("compiled native_inkling.c library is required")
        if device is not None:
            raise CaptureError("--device is valid only for a device route")
        if backend == "public-range" and runtime_library is None:
            raise CaptureError(
                "Inkling public-range capture requires a compiled Segment/Edge runtime library"
            )
        if backend == "native" and runtime_library is not None:
            raise CaptureError(
                "--runtime-library is valid only for --backend public-range"
            )
    elif backend == "device":
        if library is not None:
            raise CaptureError(
                "Inkling device capture does not accept a native C library"
            )
        if runtime_library is not None:
            raise CaptureError(
                "Inkling device capture does not accept a Segment/Edge library"
            )
        if type(device) is not str or not device:
            raise CaptureError(
                "Inkling device capture requires an explicit CUDA/MPS device"
            )
    else:
        raise CaptureError(
            "Inkling capture backend must be native, device, or public-range"
        )
    return capture_native_text_route(
        "inkling",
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


def add_inkling_subparser(subparsers) -> None:
    p = subparsers.add_parser(
        "inkling", help="capture exact Inkling native/device/public-range text routes"
    )
    p.add_argument("--checkpoint", required=True, type=Path)
    p.add_argument("--source-format", required=True, choices=ADMITTED_SOURCE_FORMATS)
    p.add_argument("--backend", choices=ADMITTED_BACKENDS, default="native")
    p.add_argument("--library", type=Path)
    p.add_argument("--device", help="explicit CUDA/MPS device for --backend device")
    p.add_argument(
        "--build-directory",
        type=Path,
        help="compile native_inkling.c into this directory before capture",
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


def run_inkling_subcommand(args) -> int:
    return run_capture_command(
        lambda: _capture_from_args(args),
        (CaptureError, ValueError, OSError, ImportError),
    )


def _capture_from_args(args):
    library, runtime_library = resolve_text_capture_libraries(
        args, "inkling", "Inkling"
    )
    return capture_inkling_route(
        args.checkpoint,
        library=library,
        runtime_library=runtime_library,
        **text_capture_cli_options(args),
    )


__all__ = [
    "CaptureError",
    "ADMITTED_BACKENDS",
    "ADMITTED_SOURCE_FORMATS",
    "capture_inkling_route",
    "add_inkling_subparser",
    "run_inkling_subcommand",
]
