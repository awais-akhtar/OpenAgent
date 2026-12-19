"""Per-request generation budgets for CodeQ."""

import math
import os

from ..model_gateway import model_timeout_seconds

DEFAULT_OUTPUT_TOKENS = 8192
DEFAULT_CODEQ_MODEL_TIMEOUT_SECONDS = 120.0


def codeq_model_timeout_seconds() -> float:
    """Resolve autonomous CodeQ's per-call timeout.

    Planning and repair responses from small local models can legitimately take
    longer than interactive chat. An explicit CodeQ value wins; otherwise an
    explicit installation-wide timeout remains authoritative. Fresh installs
    get a bounded two-minute CodeQ default while chat keeps its shorter default.
    """
    configured = os.environ.get("OPENAGENT_CODEQ_MODEL_TIMEOUT_SECONDS", "").strip()
    if configured:
        try:
            seconds = float(configured)
            if not math.isfinite(seconds):
                return DEFAULT_CODEQ_MODEL_TIMEOUT_SECONDS
            return max(5.0, min(900.0, seconds))
        except ValueError:
            return DEFAULT_CODEQ_MODEL_TIMEOUT_SECONDS
    if "OPENAGENT_MODEL_TIMEOUT_SECONDS" in os.environ:
        return model_timeout_seconds()
    return DEFAULT_CODEQ_MODEL_TIMEOUT_SECONDS


def codeq_output_token_budget(role: str = "") -> int:
    """Cap a single model response in a run.

    A cap is an upper bound, not a target: a model that finishes early costs
    nothing extra. It bounds a runaway answer, which is what matters locally,
    where 16,384 tokens for implementation roles meant roughly an hour per call
    against a 30B model producing a few tokens a second.

    One budget applies to every role. An earlier split that halved the
    non-implementation roles starved ``project_manager``, whose reply is the
    whole task plan, and a truncated plan is not valid JSON, so the run fell
    back to a generic plan instead. 8,192 is the value those roles already
    worked at, so nothing that was passing is reduced. Raise
    OPENAGENT_CODEQ_OUTPUT_TOKENS for a model fast enough to afford more.
    """
    try:
        configured = int(
            os.environ.get("OPENAGENT_CODEQ_OUTPUT_TOKENS", "").strip() or 0
        )
    except ValueError:
        configured = 0
    budget = configured if configured > 0 else DEFAULT_OUTPUT_TOKENS
    return max(512, min(32768, budget))


def _codeq_context_chars() -> int:
    """Task-context character budget. Default 48,000; a local CPU model can set a smaller one.

    OPENAGENT_CODEQ_CONTEXT_CHARS is read per call and clamped to 4,000..48,000.
    """
    try:
        value = int(os.environ.get("OPENAGENT_CODEQ_CONTEXT_CHARS", "48000"))
    except ValueError:
        value = 48_000
    return max(4_000, min(48_000, value))
