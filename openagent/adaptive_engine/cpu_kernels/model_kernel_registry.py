"""Phase 1C: Model-Specific Expert FFN Kernels.

Phase 1B uses a single ``routed_swiglu_batch`` path for all families.  Phase 1C
adds model-specific fast paths that exploit structural differences between the
nine OpenAgent families:

  GLM 5.2 / 5.3 / DSA
    Uses a gated linear unit (GLU) where gate and up projections are fused in the
    weight layout.  ``glm_fused_gate_up`` loads them in one contiguous read, then
    applies SiLU-gated multiplication without materialising an intermediate gate
    tensor separately.

  Qwen 3 (3.8B / 3.6B)
    Same SwiGLU structure as the generic path, but has a fixed set of "shared
    experts" that activate for every token.  ``qwen_shared_expert_bypass`` pins
    those weights permanently in RAM at session open (they are tiny relative to
    the routed experts) and skips the expert store completely for those IDs.

  DeepSeek V4 / V4.1
    Uses Multi-head Latent Attention (MLA) compression: the KV cache is stored in
    a low-rank factored form.  Expert FFN weights for V4 use a 256-dimensional
    routed hidden size.  ``deepseek_mla_expert_dispatch`` adjusts the expert
    dispatch shape and skips the KV-expand step when the caller supplies a
    pre-computed latent.

All three fast paths fall back to the generic ``routed_swiglu_batch`` call when
their preconditions are not met (e.g. NumPy not available, weight not yet
loaded).  They never call each other and share no mutable state.

This module does not start threads and has no I/O.
"""

from __future__ import annotations

import logging
from typing import Optional

import numpy as np

from ..experts.expert_kernels import silu  # noqa: F401 - re-exported, one SiLU
from .cpu_kernel_dispatch import (
    DeepSeekMoEKernel,
    FusedGLMKernel,
    Phase1DKernelDispatch,
    QwenSharedKernel,
    _np_fused_glm_forward,
    _np_swiglu_forward,
)

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Phase 1C kernels: the shared family kernels computed with plain NumPy
# ---------------------------------------------------------------------------


class GLMExpertKernel(FusedGLMKernel):
    """FFN kernel for GLM 5.x / DSA families.

    GLM checkpoints store gate and up projections concatenated along axis=0 in a
    single ``gate_up_proj.weight`` tensor of shape ``(2 * D_ff, D_in)``.

    Usage::

        kernel = GLMExpertKernel(d_model=4096, d_ff=13824)
        kernel.load_expert(expert_id, fused_weight_bytes, down_weight_bytes)
        out = kernel.forward(hidden_states, expert_id)
    """

    _fused = staticmethod(_np_fused_glm_forward)

    def stats(self) -> dict:
        with self._lock:
            return {"glm_experts_cached": len(self._cache)}


class QwenSharedExpertBypass(QwenSharedKernel):
    """Pin Qwen shared experts permanently in RAM, bypassing the expert store.

    The shared expert IDs must be declared at construction from the checkpoint
    config (``config.json`` field ``num_experts_per_tok`` vs ``num_shared_experts``).
    """

    _swiglu = staticmethod(_np_swiglu_forward)

    def pin(
        self, expert_id: str, gate_bytes: bytes, up_bytes: bytes, down_bytes: bytes
    ) -> None:
        super().pin(expert_id, gate_bytes, up_bytes, down_bytes)
        logger.debug("qwen: pinned shared expert %s", expert_id)

    def forward(self, hidden: np.ndarray, expert_id: str) -> Optional[np.ndarray]:
        """Apply shared expert FFN without any I/O.  Returns None if not pinned."""
        out = super().forward(hidden, expert_id)
        if out is None:
            logger.warning("qwen: shared expert %s not yet pinned", expert_id)
        return out

    def stats(self) -> dict:
        with self._lock:
            return {
                "qwen_shared_experts_declared": len(self._shared_ids),
                "qwen_shared_experts_pinned": len(self._cache),
                # all_pinned() takes this non-reentrant lock itself.
                "qwen_all_shared_pinned": self._shared_ids.issubset(self._cache),
            }


class DeepSeekMLAExpertDispatch(DeepSeekMoEKernel):
    """DeepSeek V4/V4.1 routed experts with MLA latent accounting.

    The KV projection is not part of the routed expert FFN, so a supplied latent
    is only counted in the metrics.
    """

    _swiglu = staticmethod(_np_swiglu_forward)

    def stats(self) -> dict:
        with self._lock:
            return {
                "deepseek_experts_cached": len(self._cache),
                "deepseek_dispatch_calls": self._calls,
                "deepseek_latent_skips": self._latent_skips,
                "deepseek_moe_intermediate_size": self.moe_dim,
            }


# ---------------------------------------------------------------------------
# KernelRegistry: unified dispatch entry point
# ---------------------------------------------------------------------------


class Phase1CKernelRegistry(Phase1DKernelDispatch):
    """The Phase 1D dispatch with no generic fallback kernel.

    If no kernel is registered for a family, ``forward`` returns ``None`` and the
    caller falls back to the generic expert store path.
    """

    register_qwen_bypass = Phase1DKernelDispatch.register_qwen

    def stats(self) -> dict:
        s = super().stats()
        s.pop("has_numba", None)
        return s


__all__ = [
    "GLMExpertKernel",
    "QwenSharedExpertBypass",
    "DeepSeekMLAExpertDispatch",
    "Phase1CKernelRegistry",
]
