"""Exact Qwen3.5 packed selected-expert conversion and compiled execution."""

import hashlib
from ...engine_checks import canonical_json_bytes

from ..mixtral.mixtral_streamed_experts import (
    MixtralStreamedExperts,
    pack_merged_bank_moe_experts,
)
from .native_qwen35_ranges import qwen35_tensor_inventory


def qwen35_metadata_fingerprint(config):
    qwen35_tensor_inventory(config)
    return hashlib.sha256(canonical_json_bytes(dict(config))).hexdigest()


class Qwen35StreamedExperts(MixtralStreamedExperts):
    architecture = "qwen3_5_moe_text"


def pack_qwen35_experts(
    directory,
    destination,
    *,
    model_id,
    dtype,
    alignment=4096,
    progress=None,
    lattice_contract=None,
    iq3_grid=None,
    max_conversion_bytes=1024 * 1024 * 1024,
):
    return pack_merged_bank_moe_experts(
        directory,
        destination,
        family_label="Qwen3.5",
        architecture="qwen3_5_moe_text",
        metadata_fingerprint=qwen35_metadata_fingerprint,
        model_id=model_id,
        dtype=dtype,
        alignment=alignment,
        progress=progress,
        lattice_contract=lattice_contract,
        iq3_grid=iq3_grid,
        max_conversion_bytes=max_conversion_bytes,
    )


__all__ = [
    "Qwen35StreamedExperts",
    "pack_qwen35_experts",
    "qwen35_metadata_fingerprint",
]
