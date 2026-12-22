"""Capture exact GLM5-next text routes with cross-backend comparison.

Native CPU candidates compare against the separate Torch device implementation;
device candidates compare against the separately compiled native C decoder.
Publisher media routes remain a distinct capture contract.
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
from .device_capture import compile_segment_runtime
from .native_family_capture import (
    capture_native_text_route,
    compile_native_text_kernel,
    text_capture_cli_options,
)


def capture_glm5_route(
    checkpoint: str | Path,
    *,
    source_format: str,
    backend: str = "native",
    library: str | Path | None = None,
    runtime_library: str | Path | None = None,
    reference_device: str | None = None,
    reference_library: str | Path | None = None,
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
    return capture_native_text_route(
        "glm5-next",
        checkpoint,
        library=library,
        source_format=source_format,
        runtime_library=runtime_library,
        backend=backend,
        reference_device=reference_device,
        reference_library=reference_library,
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


def add_glm5_subparser(subparsers) -> None:
    parser = subparsers.add_parser(
        "glm5", help="capture exact GLM5-next text routes with cross-backend comparison"
    )
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument(
        "--source-format", required=True, choices=("F32", "F16", "BF16")
    )
    parser.add_argument(
        "--backend", choices=("native", "device", "public-range"), default="native"
    )
    parser.add_argument("--library", type=Path)
    parser.add_argument(
        "--build-directory",
        type=Path,
        help="compile native_glm5_next.c into this directory",
    )
    parser.add_argument(
        "--runtime-library",
        type=Path,
        help="compiled Segment/Edge runtime for public-range candidate execution",
    )
    parser.add_argument(
        "--build-runtime-directory",
        type=Path,
        help="build the Segment/Edge runtime for public-range candidate execution",
    )
    parser.add_argument(
        "--reference-library",
        type=Path,
        help="compiled native_glm5_next.c reference library for device capture",
    )
    parser.add_argument("--device", help="explicit CUDA/MPS candidate device")
    parser.add_argument(
        "--reference-device",
        help="explicit CUDA/MPS Torch reference device for native capture",
    )
    add_text_capture_arguments(parser)


def run_glm5_subcommand(args) -> int:
    return run_capture_command(
        lambda: _capture_from_args(args),
        (CaptureError, ValueError, OSError, ImportError, RuntimeError),
    )


def _capture_from_args(args):
    runtime_library = None
    if args.backend == "native":
        if (
            args.device is not None
            or args.reference_library is not None
            or args.runtime_library is not None
            or args.build_runtime_directory is not None
        ):
            raise CaptureError(
                "device/reference/runtime options do not apply to native text capture"
            )
        if args.library is not None and args.build_directory is not None:
            raise CaptureError("choose --library or --build-directory, not both")
        if args.library is None and args.build_directory is None:
            raise CaptureError("compiled native GLM5 library required")
        library = (
            args.library
            if args.library is not None
            else compile_native_text_kernel("glm5-next", args.build_directory)
        )
    elif args.backend == "device":
        if args.library is not None or args.build_directory is not None:
            raise CaptureError(
                "the GLM5 device candidate is Torch, not the native decoder"
            )
        if (
            args.runtime_library is not None
            or args.build_runtime_directory is not None
        ):
            raise CaptureError(
                "the GLM5 device candidate does not use the Segment/Edge runtime"
            )
        if not args.device or args.reference_library is None:
            raise CaptureError(
                "device capture requires --device and --reference-library"
            )
        if args.reference_device is not None:
            raise CaptureError(
                "device capture compares against native C, not a second Torch device"
            )
        library = None
    else:
        if args.device is not None or args.reference_library is not None:
            raise CaptureError(
                "public-range GLM5 text is CPU-native and compares against the Torch reference"
            )
        if args.library is not None and args.build_directory is not None:
            raise CaptureError("choose --library or --build-directory, not both")
        if args.library is None and args.build_directory is None:
            raise CaptureError(
                "public-range capture requires a compiled native GLM5 text library"
            )
        if (
            args.runtime_library is not None
            and args.build_runtime_directory is not None
        ):
            raise CaptureError(
                "choose --runtime-library or --build-runtime-directory, not both"
            )
        if args.runtime_library is None and args.build_runtime_directory is None:
            raise CaptureError(
                "public-range capture requires a compiled Segment/Edge runtime"
            )
        library = (
            args.library
            if args.library is not None
            else compile_native_text_kernel("glm5-next", args.build_directory)
        )
        runtime_library = (
            args.runtime_library
            if args.runtime_library is not None
            else compile_segment_runtime(args.build_runtime_directory)
        )
        if not args.reference_device:
            raise CaptureError(
                "public-range capture requires an explicit Torch reference device"
            )
    return capture_glm5_route(
        args.checkpoint,
        library=library,
        reference_device=args.reference_device,
        runtime_library=runtime_library,
        reference_library=args.reference_library,
        **text_capture_cli_options(args),
    )


__all__ = ["capture_glm5_route", "add_glm5_subparser", "run_glm5_subcommand"]
