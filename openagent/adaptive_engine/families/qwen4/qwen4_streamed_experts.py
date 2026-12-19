"""Qwen4 packed selected experts with exact family fingerprinting."""

import hashlib
from ...engine_checks import canonical_json_bytes

from ..mixtral.mixtral_streamed_experts import (
    MixtralStreamedExperts,
    pack_merged_bank_moe_experts,
)


def qwen4_metadata_fingerprint(config):
    from .native_qwen4_ranges import qwen4_tensor_inventory

    qwen4_tensor_inventory(config, max_bytes=(1 << 63) - 1)
    return hashlib.sha256(canonical_json_bytes(dict(config))).hexdigest()


class Qwen4StreamedExperts(MixtralStreamedExperts):
    architecture = "qwen4_exp_text"


def pack_qwen4_experts(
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
        family_label="Qwen4",
        architecture="qwen4_exp_text",
        metadata_fingerprint=qwen4_metadata_fingerprint,
        model_id=model_id,
        dtype=dtype,
        alignment=alignment,
        progress=progress,
        lattice_contract=lattice_contract,
        iq3_grid=iq3_grid,
        max_conversion_bytes=max_conversion_bytes,
    )


__all__ = ["Qwen4StreamedExperts", "pack_qwen4_experts", "qwen4_metadata_fingerprint"]
