"""Serving adapter for the bounded native leased OLMoE CPU route."""

from __future__ import annotations

from pathlib import Path
import math
import threading
from typing import Any

import numpy as np

from .olmoe import (
    _sample_next_token,
    _validate_sampling_controls,
    _validated_olmoe_stop_token_ids,
)
from .olmoe_batch import _token_vector


NUMBA_LEASED_FORMATS = frozenset(
    {
        "int2-row",
        "int3-grouped-g64",
        "int4-row",
        "int4-grouped-g64",
        "mxfp4-e2m1-g32-ue8m0",
        "fp8-e4m3-b128-f32",
    }
)
C_LEASED_CPU_FORMATS = frozenset(
    {
        "float32",
        "int8-row",
        "q4_0",
        "q4_1",
        "q5_0",
        "q5_1",
        "q8_0",
        "q8_1",
    }
)
LEASED_CPU_FORMATS = C_LEASED_CPU_FORMATS | NUMBA_LEASED_FORMATS
RESIDENT_CPU_FORMATS = frozenset(
    {
        "float32",
        "int2-row",
        "int3-grouped-g64",
        "int4-row",
        "int4-grouped-g64",
        "q4_0",
        "q4_1",
        "q5_0",
        "q5_1",
        "q8_0",
        "q8_1",
        "mxfp4-e2m1-g32-ue8m0",
        "fp8-e4m3-b128-f32",
    }
)
MAX_CHECKPOINT_RESIDENT_BYTES = 8 * 1024**3
MAX_EDGE_RESIDENT_BYTES = 2 * 1024**3
MAX_TRANSFER_BYTES = 1024**3
MAX_STAGING_BYTES = 2 * 1024**3
MAX_CONVERSION_BYTES = 2 * 1024**3
MAX_EXPERT_CACHE_BYTES = 8 * 1024**3
MAX_TOKENIZER_BYTES = 64 * 1024**2
MAX_PROMPT_TEXT_BYTES = 64 * 1024


def _validate_budget(name: str, value: int, maximum: int) -> None:
    if type(value) is not int or not 0 < value <= maximum:
        raise ValueError(f"{name} must be a positive integer within its CPU budget")


def _bounded_token_array(
    values, limit: int, *, allow_empty: bool = False
) -> np.ndarray:
    """Consume token iterables only through one item beyond the model context."""
    try:
        iterator = iter(values)
    except TypeError as exc:
        raise ValueError("token IDs must be an iterable") from exc
    selected = []
    for index, token in enumerate(iterator):
        if index >= limit:
            raise ValueError("token sequence exceeds the admitted OLMoE context")
        if not isinstance(token, (int, np.integer)) or isinstance(
            token, (bool, np.bool_)
        ):
            raise ValueError("token IDs must be integers")
        selected.append(int(token))
    if not selected and not allow_empty:
        raise ValueError("token IDs must be nonempty")
    return _token_vector(selected, allow_empty=allow_empty)


def olmoe_cpu_format_route(
    persisted_format: str,
    *,
    model_bytes: int,
    resident_limit_bytes: int,
    resident_working_set_bytes: int | None = None,
) -> str:
    """Return a CPU consumer only when its real bounded path admits the tuple."""
    if type(persisted_format) is not str or not persisted_format:
        raise ValueError("persisted_format must be a nonempty exact format name")
    if type(model_bytes) is not int or model_bytes < 0:
        raise ValueError("model_bytes must be a nonnegative integer")
    _validate_budget(
        "resident_limit_bytes", resident_limit_bytes, MAX_CHECKPOINT_RESIDENT_BYTES
    )
    if resident_working_set_bytes is not None and (
        type(resident_working_set_bytes) is not int or resident_working_set_bytes <= 0
    ):
        raise ValueError("resident_working_set_bytes must be a positive integer")
    admitted_bytes = (
        model_bytes
        if resident_working_set_bytes is None
        else resident_working_set_bytes
    )
    if (
        persisted_format in RESIDENT_CPU_FORMATS
        and admitted_bytes <= resident_limit_bytes
    ):
        return "numba-cpu"
    if persisted_format in LEASED_CPU_FORMATS:
        return "native-leased-cpu"
    raise ValueError(
        f"OLMoE persisted format {persisted_format!r} has no bounded CPU consumer "
        "within the admitted resident working-set budget"
    )


def olmoe_resident_working_set_bytes(
    config, *, context_tokens: int, expert_cache_bytes: int
) -> int:
    """Conservatively admit the actual FP32 CPU working set, not disk bundle size."""
    dimensions = (
        config.hidden_size,
        config.intermediate_size,
        config.num_hidden_layers,
        config.num_attention_heads,
        config.num_key_value_heads,
        config.num_experts,
        config.vocab_size,
    )
    if any(type(value) is not int or value <= 0 for value in dimensions):
        raise ValueError("OLMoE working-set dimensions must be positive integers")
    if (
        config.hidden_size % config.num_attention_heads
        or config.num_attention_heads % config.num_key_value_heads
    ):
        raise ValueError("OLMoE working-set attention geometry is invalid")
    if (
        type(config.max_position_embeddings) is not int
        or config.max_position_embeddings <= 0
        or type(context_tokens) is not int
        or not 0 < context_tokens <= config.max_position_embeddings
    ):
        raise ValueError("OLMoE working-set context is outside the checkpoint limit")
    _validate_budget("expert_cache_bytes", expert_cache_bytes, MAX_EXPERT_CACHE_BYTES)

    hidden = config.hidden_size
    head_dim = hidden // config.num_attention_heads
    kv_width = config.num_key_value_heads * head_dim
    # OlmoeModel retains these dense matrices in FP32 for the entire session.
    per_layer_elements = (
        3 * hidden
        + kv_width
        + 2 * hidden * hidden
        + 2 * kv_width * hidden
        + config.num_experts * hidden
    )
    dense_elements = (
        config.num_hidden_layers * per_layer_elements
        + 2 * config.vocab_size * hidden
        + hidden
    )
    dense_bytes = dense_elements * 4

    # Decode workspace admission follows _read_float_matrix's 12-byte charge
    # per source element, including source bytes and promoted FP32 output.
    largest_dense_tensor_elements = max(
        config.vocab_size * hidden,
        hidden * hidden,
        kv_width * hidden,
        config.num_experts * hidden,
        hidden,
        kv_width,
    )
    decode_workspace = largest_dense_tensor_elements * 12

    kv_bytes = (
        2
        * config.num_hidden_layers
        * config.num_key_value_heads
        * context_tokens
        * head_dim
        * 4
    )
    # One selected expert is decoded to three FP32 matrices by the streamed
    # CPU backend. Include activations and fixed bookkeeping headroom.
    expert_workspace = 3 * hidden * config.intermediate_size * 4
    activation_workspace = (8 * hidden + 8 * config.intermediate_size) * 4
    fixed_headroom = 512 * 1024**2
    return (
        dense_bytes
        + decode_workspace
        + kv_bytes
        + expert_cache_bytes
        + expert_workspace
        + activation_workspace
        + fixed_headroom
    )


def olmoe_numba_backend(persisted_format: str):
    """Check the exact optional Numba owner before resident model admission."""
    from ...experts.native_expert import NativeExpertBackend
    from ...experts.native_fp8_block_expert import NativeFP8BlockExpertBackend
    from ...experts.native_grouped_int4_expert import NativeGroupedInt4ExpertBackend
    from ...experts.native_lowbit_expert import NativeLowBitExpertBackend
    from ...experts.native_mxfp4_expert import NativeMXFP4ExpertBackend
    from ...experts.native_packed_expert import NativePackedExpertBackend
    from ...experts.native_q4_0_expert import NativeQ4_0ExpertBackend
    from ...experts.native_q4_1_expert import NativeQ4_1ExpertBackend
    from ...experts.native_q5_0_expert import NativeQ5_0ExpertBackend
    from ...experts.native_q5_1_expert import NativeQ5_1ExpertBackend
    from ...experts.native_q8_0_expert import NativeQ8_0ExpertBackend
    from ...experts.native_q8_1_expert import NativeQ8_1ExpertBackend

    factories = {
        "float32": NativeExpertBackend,
        "int8-row": NativeExpertBackend,
        "int2-row": lambda: NativeLowBitExpertBackend("int2-row"),
        "int3-grouped-g64": lambda: NativeLowBitExpertBackend("int3-grouped-g64"),
        "int4-row": NativePackedExpertBackend,
        "int4-grouped-g64": NativeGroupedInt4ExpertBackend,
        "mxfp4-e2m1-g32-ue8m0": NativeMXFP4ExpertBackend,
        "q4_0": NativeQ4_0ExpertBackend,
        "q4_1": NativeQ4_1ExpertBackend,
        "q5_0": NativeQ5_0ExpertBackend,
        "q5_1": NativeQ5_1ExpertBackend,
        "q8_0": NativeQ8_0ExpertBackend,
        "q8_1": NativeQ8_1ExpertBackend,
        "fp8-e4m3-b128-f32": NativeFP8BlockExpertBackend,
    }
    factory = factories.get(persisted_format)
    if factory is None:
        raise ValueError(
            f"no registered CPU backend for OLMoE format {persisted_format!r}"
        )
    backend = factory()
    if not backend.info().available:
        raise ValueError(f"OLMoE CPU backend for {persisted_format!r} is unavailable")
    return backend


class NativeLeasedOlmoeCPUDecoder:
    """Own one admitted full-range leased decoder and its native Segment edge."""

    def __init__(
        self,
        model_directory: str | Path,
        manifest: str | Path,
        library: str | Path,
        *,
        expert_cache_bytes: int,
        context_tokens: int,
        storage_roots: dict[str, str | Path] | None = None,
        max_resident_bytes: int = 8 * 1024**3,
        max_edge_resident_bytes: int = 2 * 1024**3,
        max_transfer_bytes: int = 1024**3,
        max_staging_bytes: int = 2 * 1024**3,
        max_conversion_bytes: int = 2 * 1024**3,
    ) -> None:
        _validate_budget(
            "max_resident_bytes", max_resident_bytes, MAX_CHECKPOINT_RESIDENT_BYTES
        )
        _validate_budget(
            "max_edge_resident_bytes", max_edge_resident_bytes, MAX_EDGE_RESIDENT_BYTES
        )
        _validate_budget("max_transfer_bytes", max_transfer_bytes, MAX_TRANSFER_BYTES)
        _validate_budget("max_staging_bytes", max_staging_bytes, MAX_STAGING_BYTES)
        _validate_budget(
            "max_conversion_bytes", max_conversion_bytes, MAX_CONVERSION_BYTES
        )
        _validate_budget(
            "expert_cache_bytes", expert_cache_bytes, MAX_EXPERT_CACHE_BYTES
        )
        if type(context_tokens) is not int or context_tokens <= 0:
            raise ValueError("context_tokens must be a positive integer")
        from ...experts.expert_runtime import SparseExpertManifest
        from .native_leased_olmoe_segments import NativeLeasedOlmoeSegmentEngine
        from .native_olmoe_segments import NativeOlmoeEdge
        from .olmoe import OlmoeConfig

        self.root = Path(model_directory).resolve(strict=True)
        self.manifest_path = Path(manifest).resolve(strict=True)
        self.library = Path(library).resolve(strict=True)
        self.config = OlmoeConfig.read(self.root)
        self.manifest = SparseExpertManifest.read(self.manifest_path)
        formats = {layer.dtype for layer in self.manifest.layers}
        if len(formats) != 1 or not formats.issubset(LEASED_CPU_FORMATS):
            raise ValueError(
                "native leased OLMoE CPU route requires one supported exact format"
            )
        if (
            type(context_tokens) is not int
            or not 1 <= context_tokens <= self.config.max_position_embeddings
        ):
            raise ValueError("context_tokens exceeds the OLMoE checkpoint limit")
        self.context_tokens = context_tokens
        self.max_resident_bytes = max_resident_bytes
        self.max_edge_resident_bytes = max_edge_resident_bytes
        self.max_transfer_bytes = max_transfer_bytes
        self.max_staging_bytes = max_staging_bytes
        self.max_conversion_bytes = max_conversion_bytes
        self.expert_cache_bytes = expert_cache_bytes
        self._lock = threading.RLock()
        # One stream at a time. A plain Lock is held across the generator's yield
        # (it may be released from another thread on close); _lock guards state only.
        self._generation_lock = threading.Lock()
        self._closed = False
        self._tokenizer = None
        self._tokenizer_identity = None
        self.engine = None
        self.edge = None
        self.session = None
        try:
            # Tokenizer admission is independent of native owners and must be
            # completed before loading the Segment/Edge libraries or KV state.
            self._get_tokenizer()
            self.engine = NativeLeasedOlmoeSegmentEngine(
                self.root,
                self.manifest,
                0,
                self.config.num_hidden_layers,
                self.library,
                max_resident_bytes=max_resident_bytes,
                expert_cache_bytes=expert_cache_bytes,
                context_tokens=context_tokens,
                max_bytes=max_transfer_bytes,
                max_staging_bytes=max_staging_bytes,
                max_conversion_bytes=max_conversion_bytes,
                storage_roots=storage_roots,
            )
            self.edge = NativeOlmoeEdge(
                self.root,
                self.library,
                max_resident_bytes=max_edge_resident_bytes,
                max_bytes=max_transfer_bytes,
                max_conversion_bytes=max_conversion_bytes,
            )
            self.session = self.engine.create_decoder_session(
                self.edge, context_tokens=context_tokens
            )
        except BaseException as primary:
            try:
                self.close()
            except BaseException as cleanup:
                try:
                    primary.add_note(
                        "native leased OLMoE construction cleanup failed: "
                        + str(cleanup)[:240]
                    )
                except BaseException:
                    pass
            raise

    def _check(self) -> None:
        if self._closed:
            raise RuntimeError("native leased OLMoE decoder is closed")

    def _get_tokenizer(self):
        with self._lock:
            self._check()
            if self._tokenizer is None:
                from tokenizers import Tokenizer

                path = self.root / "tokenizer.json"
                if path.is_symlink() or not path.is_file():
                    raise ValueError("OLMoE tokenizer must be a regular local file")
                before = path.stat()
                if not 0 < before.st_size <= MAX_TOKENIZER_BYTES:
                    raise ValueError("OLMoE tokenizer exceeds its metadata byte limit")
                tokenizer = Tokenizer.from_file(str(path))
                after = path.stat()
                signature = (
                    before.st_dev,
                    before.st_ino,
                    before.st_size,
                    before.st_mtime_ns,
                )
                after_signature = (
                    after.st_dev,
                    after.st_ino,
                    after.st_size,
                    after.st_mtime_ns,
                )
                if signature != after_signature or path.is_symlink():
                    raise ValueError("OLMoE tokenizer changed during loading")
                self._tokenizer = tokenizer
                self._tokenizer_identity = signature
            else:
                path = self.root / "tokenizer.json"
                if path.is_symlink() or not path.is_file():
                    raise ValueError(
                        "OLMoE tokenizer is no longer a regular local file"
                    )
                current = path.stat()
                signature = (
                    current.st_dev,
                    current.st_ino,
                    current.st_size,
                    current.st_mtime_ns,
                )
                if signature != self._tokenizer_identity:
                    raise ValueError("OLMoE tokenizer changed after loading")
            return self._tokenizer

    def encode(self, text: str) -> list[int]:
        if not isinstance(text, str) or not text:
            raise ValueError("text must be a non-empty string")
        try:
            encoded = text.encode("utf-8")
        except UnicodeEncodeError as exc:
            raise ValueError("prompt text must be valid UTF-8") from exc
        if len(encoded) > MAX_PROMPT_TEXT_BYTES:
            raise ValueError("prompt text exceeds the local OLMoE byte limit")
        with self._lock:
            self._check()
            ids = self._get_tokenizer().encode(text).ids
            if len(ids) > self.context_tokens:
                raise ValueError("prompt exceeds the admitted OLMoE context capacity")
            return list(ids)

    def decode(self, token_ids) -> str:
        with self._lock:
            self._check()
            ids = [
                int(value)
                for value in _bounded_token_array(
                    token_ids, self.context_tokens, allow_empty=True
                )
            ]
            if any(value < 0 or value >= self.config.vocab_size for value in ids):
                raise ValueError("token id is outside the OLMoE vocabulary")
            return self._get_tokenizer().decode(ids)

    def generate(
        self,
        prompt: str,
        *,
        max_tokens: int = 64,
        temperature: float = 0.0,
        cancelled=None,
        stop_token_ids=(),
        seed: int | None = None,
        top_p: float = 1.0,
        top_k: int = 0,
    ) -> str:
        if cancelled is not None and not callable(cancelled):
            raise ValueError("cancelled must be callable")
        if cancelled is not None and cancelled():
            raise InterruptedError("OLMoE generation was cancelled")
        return self.decode(
            self.generate_ids(
                self.encode(prompt),
                max_tokens=max_tokens,
                temperature=temperature,
                cancelled=cancelled,
                stop_token_ids=stop_token_ids,
                seed=seed,
                top_p=top_p,
                top_k=top_k,
            )
        )

    def generate_ids(
        self,
        prompt_ids,
        *,
        max_tokens: int = 64,
        temperature: float = 0.0,
        cancelled=None,
        stop_token_ids=(),
        seed: int | None = None,
        top_p: float = 1.0,
        top_k: int = 0,
    ) -> list[int]:
        return list(
            self.generate_id_stream(
                prompt_ids,
                max_tokens=max_tokens,
                temperature=temperature,
                cancelled=cancelled,
                stop_token_ids=stop_token_ids,
                seed=seed,
                top_p=top_p,
                top_k=top_k,
            )
        )

    def generate_id_stream(
        self,
        prompt_ids,
        *,
        max_tokens: int = 64,
        temperature: float = 0.0,
        cancelled=None,
        stop_token_ids=(),
        seed: int | None = None,
        top_p: float = 1.0,
        top_k: int = 0,
    ):
        if type(max_tokens) is not int or max_tokens <= 0:
            raise ValueError("max_tokens must be a positive integer")
        if (
            isinstance(temperature, bool)
            or not isinstance(temperature, (int, float))
            or temperature > 4
            or temperature < 0
            or not math.isfinite(temperature)
        ):
            raise ValueError("temperature must be a finite nonnegative number")
        if cancelled is not None and not callable(cancelled):
            raise ValueError("cancelled must be callable")
        if seed is not None and (type(seed) is not int or not 0 <= seed < 2**64):
            raise ValueError("seed must be an unsigned 64-bit integer")
        _validate_sampling_controls(
            temperature=temperature,
            top_p=top_p,
            top_k=top_k,
            vocabulary_size=self.config.vocab_size,
        )
        bounded_ids = _bounded_token_array(prompt_ids, self.context_tokens)
        if any(value < 0 or value >= self.config.vocab_size for value in bounded_ids):
            raise ValueError("prompt token id is outside the OLMoE vocabulary")
        ids = np.asarray(bounded_ids, dtype=np.int64)
        if max_tokens > self.context_tokens - ids.size:
            raise ValueError(
                "requested output exceeds the remaining OLMoE context capacity"
            )
        stops = _validated_olmoe_stop_token_ids(
            stop_token_ids,
            vocabulary_size=self.config.vocab_size,
            eos_token_id=self.config.eos_token_id,
        )
        rng = np.random.default_rng(seed)
        with self._generation_lock:
            completed = False
            primary: BaseException | None = None
            try:
                self._session_step(lambda session: session.reset())
                if cancelled is not None and cancelled():
                    raise InterruptedError("OLMoE generation was cancelled")
                logits = None
                for offset in range(0, len(ids), 32):
                    if cancelled is not None and cancelled():
                        raise InterruptedError("OLMoE generation was cancelled")
                    logits = self._session_step(
                        lambda session, offset=offset: session.forward(
                            ids[offset : offset + 32], cancelled=cancelled
                        )
                    )
                for index in range(max_tokens):
                    if cancelled is not None and cancelled():
                        raise InterruptedError("OLMoE generation was cancelled")
                    scores = np.asarray(logits[-1], dtype=np.float64)
                    token = _sample_next_token(
                        scores,
                        temperature=temperature,
                        top_p=top_p,
                        top_k=top_k,
                        rng=rng,
                        vocabulary_size=self.config.vocab_size,
                    )
                    if token in stops:
                        break
                    yield token
                    if index + 1 < max_tokens:
                        logits = self._session_step(
                            lambda session, token=token: session.forward(
                                [token], cancelled=cancelled
                            )
                        )
                if cancelled is not None and cancelled():
                    raise InterruptedError("OLMoE generation was cancelled")
                completed = True
            except BaseException as exc:
                primary = exc
                raise
            finally:
                if completed or primary is not None:
                    try:
                        with self._lock:
                            if self.session is not None:
                                self.session.reset()
                    except BaseException as cleanup:
                        if primary is None:
                            raise
                        try:
                            primary.add_note(
                                "native OLMoE KV reset failed: " + str(cleanup)[:240]
                            )
                        except BaseException:
                            pass

    def _session_step(self, action):
        """Run one session operation under the state lock; never held across a yield."""
        with self._lock:
            self._check()
            return action(self.session)

    def status(self) -> dict[str, Any]:
        with self._lock:
            self._check()
            return {
                "architecture": "olmoe",
                "backend": "native-leased-cpu",
                "storage_tier": "nvme",
                "persisted_format": self.engine.dtype,
                "position": self.session.position,
                "context_tokens": self.context_tokens,
                "budgets": {
                    "range_resident_bytes": self.max_resident_bytes,
                    "edge_resident_bytes": self.max_edge_resident_bytes,
                    "transfer_bytes": self.max_transfer_bytes,
                    "staging_bytes": self.max_staging_bytes,
                    "conversion_bytes": self.max_conversion_bytes,
                    "expert_cache_bytes": self.expert_cache_bytes,
                },
                "engine": self.engine.status(),
            }

    def snapshot_state(self) -> dict[str, Any]:
        with self._lock:
            self._check()
            return {
                "format": "openagent.native-leased-olmoe-serving.v1",
                "architecture": "olmoe",
                "checkpoint_fingerprint": self.manifest.fingerprint,
                "execution_identity": self.engine.execution_identity,
                "edge_execution_identity": self.edge.execution_identity,
                "persisted_format": self.engine.dtype,
                "context_tokens": self.context_tokens,
                "session": self.session.snapshot_state(),
            }

    def restore_state(self, state: dict[str, Any]) -> None:
        with self._lock:
            self._check()
            if self._generation_lock.locked():
                raise RuntimeError(
                    "native leased OLMoE state cannot be restored during generation"
                )
            expected = {
                "format": "openagent.native-leased-olmoe-serving.v1",
                "architecture": "olmoe",
                "checkpoint_fingerprint": self.manifest.fingerprint,
                "execution_identity": self.engine.execution_identity,
                "edge_execution_identity": self.edge.execution_identity,
                "persisted_format": self.engine.dtype,
                "context_tokens": self.context_tokens,
            }
            if type(state) is not dict or set(state) != set(expected) | {"session"}:
                raise ValueError("invalid native leased OLMoE serving snapshot fields")
            if any(
                type(state[key]) is not type(value) or state[key] != value
                for key, value in expected.items()
            ):
                raise ValueError("native leased OLMoE snapshot identity mismatch")
            self.session.restore_state(state["session"])

    def close(self) -> None:
        with self._lock:
            if self._closed:
                return
            failures: list[BaseException] = []
            session_closed = self.session is None
            if self.session is not None:
                try:
                    self.session.close()
                except BaseException as exc:
                    failures.append(exc)
                else:
                    self.session = None
                    session_closed = True
            # The session borrows both native owners. Preserve them if session
            # teardown failed so a later close() can retry without invalidating
            # a still-live session's dependencies.
            if session_closed and self.edge is not None:
                try:
                    self.edge.close()
                except BaseException as exc:
                    failures.append(exc)
                else:
                    self.edge = None
            if session_closed and self.engine is not None:
                try:
                    self.engine.close()
                except BaseException as exc:
                    failures.append(exc)
                else:
                    self.engine = None
            if failures:
                primary = failures[0]
                for cleanup in failures[1:]:
                    try:
                        primary.add_note(
                            "additional native OLMoE close failure: "
                            + str(cleanup)[:240]
                        )
                    except BaseException:
                        pass
                raise primary
            self._tokenizer = None
            self._tokenizer_identity = None
            self._closed = True
