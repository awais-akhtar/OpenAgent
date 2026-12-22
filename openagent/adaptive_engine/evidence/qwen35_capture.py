"""Exact native Qwen3.5 text capture; other identities/backends are separate contracts."""

from __future__ import annotations

from pathlib import Path
from typing import Sequence

from .device_capture import (
    CaptureError,
    add_text_capture_arguments,
    run_capture_command,
    DEFAULT_EVIDENCE,
    DEFAULT_RECEIPTS,
    compile_segment_runtime,
)
from .native_family_capture import (
    capture_native_text_route,
    compile_native_text_kernel,
    text_capture_cli_options,
)

ADMITTED_MODEL_TYPES = ("qwen3_5_moe_text",)
ADMITTED_SOURCE_FORMATS = ("F32", "F16", "BF16")
ADMITTED_BACKENDS = ("native",)


def capture_qwen35_route(
    checkpoint: str | Path,
    *,
    model_type: str = "qwen3_5_moe_text",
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
            "Qwen3.5 capture currently supports only the exact text identity; "
            "multimodal media evidence is not implemented"
        )
    if backend == "native" and library is None:
        raise CaptureError(
            "compiled native Qwen3.5 library is required for native capture"
        )
    if backend == "public-range" and (library is None or runtime_library is None):
        raise CaptureError(
            "Qwen3.5 public-range capture requires both compiled Qwen3.5 and Segment/Edge libraries"
        )
    if backend == "device" and (type(device) is not str or not device):
        raise CaptureError(
            "Qwen3.5 device capture requires an explicit CUDA/MPS device"
        )
    return capture_native_text_route(
        "qwen35",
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


def add_qwen35_subparser(subparsers) -> None:
    p = subparsers.add_parser(
        "qwen35", help="capture Qwen3.5 text routes (native, device, public-range)"
    )
    p.add_argument("--checkpoint", required=True, type=Path)
    p.add_argument(
        "--model-type", choices=ADMITTED_MODEL_TYPES, default="qwen3_5_moe_text"
    )
    p.add_argument("--source-format", required=True, choices=ADMITTED_SOURCE_FORMATS)
    p.add_argument("--backend", choices=ADMITTED_BACKENDS, default="native")
    p.add_argument("--library", type=Path)
    p.add_argument(
        "--build-directory",
        type=Path,
        help="compile native_qwen35.c into this directory before capture",
    )
    p.add_argument(
        "--runtime-library",
        type=Path,
        help="compiled Segment/Edge runtime for public-range capture",
    )
    p.add_argument(
        "--build-runtime-directory",
        type=Path,
        help="build Segment/Edge runtime for public-range capture",
    )
    p.add_argument("--device", help="explicit CUDA/MPS device for device capture")
    add_text_capture_arguments(p)


def run_qwen35_subcommand(args) -> int:
    return run_capture_command(
        lambda: _capture_from_args(args),
        (CaptureError, ValueError, OSError, ImportError, RuntimeError),
    )


def _capture_from_args(args):
    runtime_library = None
    library = None
    if args.backend == "native":
        if (
            args.device is not None
            or args.runtime_library is not None
            or args.build_runtime_directory is not None
        ):
            raise CaptureError(
                "device/runtime options do not apply to native capture"
            )
        if args.library is not None and args.build_directory is not None:
            raise CaptureError("choose --library or --build-directory, not both")
        if args.library is None and args.build_directory is None:
            raise CaptureError("compiled native library required")
        library = (
            args.library
            if args.library is not None
            else compile_native_text_kernel("qwen35", args.build_directory)
        )
    elif args.backend == "device":
        if args.library is not None or args.build_directory is not None:
            raise CaptureError("device capture uses Torch, not native decoder")
        if (
            args.runtime_library is not None
            or args.build_runtime_directory is not None
        ):
            raise CaptureError("device capture does not use Segment/Edge runtime")
        if not args.device:
            raise CaptureError("device capture requires --device")
    else:  # public-range
        if args.device is not None:
            raise CaptureError(
                "public-range capture compares against Torch reference, not a device-placed candidate"
            )
        if args.library is not None and args.build_directory is not None:
            raise CaptureError("choose --library or --build-directory, not both")
        if args.library is None and args.build_directory is None:
            raise CaptureError(
                "public-range capture requires compiled native library"
            )
        if (
            args.runtime_library is not None
            and args.build_runtime_directory is not None
        ):
            raise CaptureError(
                "choose --runtime-library or --build-runtime-directory, not both"
            )
        if args.runtime_library is None and args.build_runtime_directory is None:
            raise CaptureError("public-range capture requires Segment/Edge runtime")
        library = (
            args.library
            if args.library is not None
            else compile_native_text_kernel("qwen35", args.build_directory)
        )
        runtime_library = (
            args.runtime_library
            if args.runtime_library is not None
            else compile_segment_runtime(args.build_runtime_directory)
        )

    return capture_qwen35_route(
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
    "capture_qwen35_route",
    "add_qwen35_subparser",
    "run_qwen35_subcommand",
]
