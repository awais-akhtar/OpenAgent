"""C transformer phases and exact-format sparse experts with bounded leases.

Attention, routing and residual phases execute in C. Persisted expert formats
with a native C consumer execute there as well; the remaining supported local
CPU formats use their exact Numba backend while a single verified expert lease
is live. No decoded expert bank or Python transformer math is retained.
"""

import ctypes as C
import copy
from dataclasses import replace
from contextlib import ExitStack, contextmanager
import hashlib
from ...engine_checks import canonical_json_bytes
from pathlib import Path
import threading
import time
from types import SimpleNamespace

import numpy as np

from ...experts.expert_runtime import SparseExpertManifest, SparseExpertRuntime
from ...experts.expert_packing import _scan_directory
from .olmoe import (
    OlmoeModel,
    validate_olmoe_tensors,
    olmoe_metadata_fingerprint,
    dense_execution_fingerprint,
)
from ...segments.native_segment_executor import (
    NativeSegmentExecutor,
    RangeConfig,
    RangeLayer,
    VERSION,
    _tensor,
    _array,
)
from .native_olmoe_segments import (
    NativeOlmoeSegmentEngine,
    NativeOlmoeSegmentSession,
    NativeOlmoeDecoderSession,
    NativeOlmoeEdge,
    _budget,
    _bytes,
    _shapes,
    _admit,
    _finite,
)
from .olmoe import OlmoeConfig
from .olmoe_batch import _token_vector
from .olmoe_leased_cpu_decoder import NUMBA_LEASED_FORMATS, olmoe_numba_backend
from .olmoe_segments import OlmoeSegmentEngine, _cancel
from ...engine_checks import bounded_int


NUMERIC_CLASS = "c-fp32-dense-double-dot-native-int8-row-leased-v1"
Q8_NUMERIC_CLASS = "c-fp32-dense-double-block-dot-native-q8_0-leased-v1"
Q4_NUMERIC_CLASS = "c-fp32-dense-double-block-dot-native-q4_0-leased-v1"
F32_NUMERIC_CLASS = "c-fp32-dense-double-dot-native-f32-leased-v1"
_BLOCK_BYTES = {"q4_0": 18, "q4_1": 20, "q5_0": 22, "q5_1": 24, "q8_0": 34, "q8_1": 36}
_APPLY_ATTRIBUTES = {
    "int8-row": "_apply_packed",
    "q4_0": "_apply_q4",
    "q8_0": "_apply_q8",
    "q4_1": "_apply_q4_1",
    "q5_0": "_apply_q5_0",
    "q5_1": "_apply_q5_1",
    "q8_1": "_apply_q8_1",
    "float32": "_apply_f32",
}
_COMPOSITION_LOCK = threading.RLock()
_MAX_COMPOSED_RANGES = 4096


def _bounded_compose_inputs(values):
    try:
        iterator = iter(values)
    except TypeError as exc:
        raise TypeError("expected an iterable of leased engine ranges") from exc
    selected = []
    for index, engine in enumerate(iterator):
        if index >= _MAX_COMPOSED_RANGES:
            raise ValueError("leased composition exceeds its range-count limit")
        selected.append(engine)
    return tuple(selected)


def _bounded_token_vector(tokens, limit: int, cancelled=None):
    if type(limit) is not int or limit <= 0:
        raise ValueError("positive token admission limit required")
    try:
        iterator = iter(tokens)
    except TypeError as exc:
        raise ValueError("token IDs must be an iterable") from exc
    selected = []
    for index, token in enumerate(iterator):
        _cancel(cancelled)
        if index >= limit:
            raise ValueError("token sequence exceeds remaining decoder context")
        if not isinstance(token, (int, np.integer)) or isinstance(
            token, (bool, np.bool_)
        ):
            raise ValueError("token IDs must be integers")
        selected.append(int(token))
    _cancel(cancelled)
    return _token_vector(selected)


class _VerifiedLeasedPayloadSource:
    """Expose one checksum-verified expert lease to the exact CPU format kernel."""

    def __init__(self, runtime, layer_id, regions, *, cancelled=None):
        self.runtime, self.layer_id, self.regions = runtime, layer_id, regions
        self.cancelled = cancelled

    @contextmanager
    def acquire(self, expert_id):
        if type(expert_id) is not str or expert_id not in self.regions:
            raise KeyError("routed expert is absent from the admitted manifest")
        region = self.regions[expert_id]
        key = self.runtime.key(self.layer_id, expert_id)
        _cancel(self.cancelled)
        with self.runtime.store.acquire(key) as payload:
            _cancel(self.cancelled)
            view = memoryview(payload).toreadonly()
            try:
                if (
                    len(view) != region.size
                    or hashlib.sha256(view).hexdigest() != region.sha256
                ):
                    raise ValueError("leased expert checksum or length mismatch")
                _cancel(self.cancelled)
                yield view
            finally:
                view.release()


class _LeasedDenseLoader:
    _tensor = OlmoeModel._tensor

    def __init__(
        self,
        root,
        manifest,
        begin,
        end,
        capacity,
        cache,
        storage_roots,
        *,
        dtype="q8_0",
        max_dense_decode_bytes=1024 * 1024 * 1024,
    ):
        self.root, self.config, self.manifest = root, OlmoeConfig.read(root), manifest
        c = self.config
        if (
            dtype not in _BLOCK_BYTES
            and dtype not in NUMBA_LEASED_FORMATS
            and dtype not in _APPLY_ATTRIBUTES
        ):
            raise ValueError("unsupported native streamed loader dtype")
        if dtype in _BLOCK_BYTES and (c.hidden_size % 32 or c.intermediate_size % 32):
            raise ValueError("native block-packed row widths must be multiples of 32")
        payload_bytes = (
            3 * c.hidden_size * c.intermediate_size // 32 * _BLOCK_BYTES[dtype]
            if dtype in _BLOCK_BYTES
            else 3 * c.hidden_size * c.intermediate_size * 4
            if dtype == "float32"
            else manifest.layers[begin].regions["0"].size
        )
        if (
            manifest.architecture != "olmoe"
            or manifest.fingerprint != olmoe_metadata_fingerprint(root)
            or len(manifest.layers) != c.num_hidden_layers
        ):
            raise ValueError(f"{dtype} manifest does not match checkpoint")
        for index, layer in enumerate(manifest.layers):
            if (
                layer.id != f"model.layers.{index}"
                or layer.dtype != dtype
                or layer.hidden_size != c.hidden_size
                or layer.intermediate_size != c.intermediate_size
                or layer.experts_used != c.num_experts_per_tok
                or set(layer.regions) != {str(i) for i in range(c.num_experts)}
                or any(
                    not r.sha256 or r.size != payload_bytes
                    for r in layer.regions.values()
                )
            ):
                raise ValueError(f"{dtype} manifest layer contract mismatch")
        if type(max_dense_decode_bytes) is not int or max_dense_decode_bytes <= 0:
            raise ValueError("max_dense_decode_bytes must be positive")
        self._index, self.layers, self.experts = {}, [], None
        self._matrix_decode_bytes = max_dense_decode_bytes
        self._borrow_lock = threading.Lock()
        self._active_layer_bytes = 0
        try:
            self._load_dense(root, manifest, begin, end, cache, storage_roots, dtype)
        except BaseException as primary:
            try:
                self.close()
            except BaseException as cleanup:
                try:
                    primary.add_note(
                        "leased dense loader cleanup failed: " + str(cleanup)[:240]
                    )
                except BaseException:
                    pass
            raise

    def _load_dense(self, root, manifest, begin, end, cache, storage_roots, dtype):
        c = self.config
        self._index = _scan_directory(root)
        validate_olmoe_tensors(c, self._index)
        selected = replace(manifest, layers=manifest.layers[begin:end])
        # Fingerprint one dense layer at a time. The leased execution route must
        # not retain every attention/router tensor merely to form its identity.
        dense = []
        for layer_index in range(begin, end):
            layer = self.load_layer(layer_index)
            try:
                dense.append(
                    (
                        layer_index,
                        dense_execution_fingerprint(
                            (f"layer.{layer_index}.{name}", value)
                            for name, value in sorted(layer.items())
                        ),
                    )
                )
            finally:
                layer.clear()
        identity = dict(
            checkpoint=olmoe_metadata_fingerprint(root),
            dense=dense,
            experts=[layer.to_dict() for layer in selected.layers],
        )
        self.execution_identity = hashlib.sha256(
            canonical_json_bytes(identity, allow_nan=True, compact=False)
        ).hexdigest()
        preferred = (
            olmoe_numba_backend(dtype).info().name
            if dtype in NUMBA_LEASED_FORMATS
            else "numpy-reference"
            if dtype == "float32"
            else "numpy-reference"
            if dtype == "int8-row"
            else "q8_0-numpy"
            if dtype == "q8_0"
            else dtype + "-reference"
        )
        self.experts = SparseExpertRuntime(
            root,
            selected,
            capacity_bytes=cache,
            io_mode="buffered",
            storage_roots=storage_roots,
            preferred_kernel=preferred,
        )

    def load_layer(self, layer_index, cancelled=None):
        if (
            type(layer_index) is not int
            or not 0 <= layer_index < self.config.num_hidden_layers
        ):
            raise ValueError("dense layer index is outside the checkpoint")
        _cancel(cancelled)
        hidden = self.config.hidden_size
        kv_width = self.config.num_key_value_heads * (
            hidden // self.config.num_attention_heads
        )
        prefix = f"model.layers.{layer_index}."
        tensors = {
            "input_norm": ("input_layernorm.weight", (hidden,)),
            "post_norm": ("post_attention_layernorm.weight", (hidden,)),
            "q": ("self_attn.q_proj.weight", (hidden, hidden)),
            "k": ("self_attn.k_proj.weight", (kv_width, hidden)),
            "v": ("self_attn.v_proj.weight", (kv_width, hidden)),
            "o": ("self_attn.o_proj.weight", (hidden, hidden)),
            "q_norm": ("self_attn.q_norm.weight", (hidden,)),
            "k_norm": ("self_attn.k_norm.weight", (kv_width,)),
            "router": ("mlp.gate.weight", (self.config.num_experts, hidden)),
        }
        layer = {}
        try:
            for key, (suffix, shape) in tensors.items():
                _cancel(cancelled)
                layer[key] = self._tensor(prefix + suffix, shape)
                _cancel(cancelled)
            for value in layer.values():
                if (
                    not value.flags.c_contiguous
                    or not value.flags.aligned
                    or not _finite(value)
                ):
                    raise ValueError("leased dense layer contains an invalid tensor")
                value.flags.writeable = False
        except BaseException:
            layer.clear()
            raise
        return layer

    @contextmanager
    def borrow_layer(self, descriptors, descriptor_index, layer_index, cancelled=None):
        """Read, pin and release exactly one dense layer around its C phases."""
        with self._borrow_lock:
            _cancel(cancelled)
            layer = self.load_layer(layer_index, cancelled)
            expected = {
                name: shape
                for name, shape in _shapes(self.config).items()
                if name not in ("gate", "up", "down")
            }
            if set(layer) != set(expected) or any(
                layer[name].shape != shape for name, shape in expected.items()
            ):
                layer.clear()
                raise ValueError(
                    "leased dense layer fields or geometry differ from admission"
                )
            active = RangeLayer()
            for name, value in layer.items():
                setattr(active, name, _tensor(value))
            descriptors[descriptor_index] = active
            self._active_layer_bytes = sum(value.nbytes for value in layer.values())
            try:
                _cancel(cancelled)
                yield layer
            finally:
                descriptors[descriptor_index] = RangeLayer()
                layer.clear()
                self._active_layer_bytes = 0

    def close(self):
        if self.experts is not None:
            self.experts.close()
            self.experts = None
        self.layers.clear()
        self._index.clear()


class NativeLeasedOlmoeSegmentEngine(NativeOlmoeSegmentEngine):
    """Lease one dense checkpoint layer and routed experts at a time.

    expert_cache_bytes bounds leased expert payload cache storage, not OS cache or process RSS.
    max_staging_bytes admits conservative Python+C transaction scratch bytes.
    Dense weights are loaded from their SafeTensors shard only for the active
    layer; the expert store reads exact checkpoint/manifest regions from its
    configured local storage roots. Buffered exact-format storage; C handles common packed formats and
    format-specific Numba CPU kernels handle the remaining admitted local set.
    """

    sparse_streamed_experts = True
    range_resident_weights = False
    numeric_class = NUMERIC_CLASS

    def __init__(
        self,
        model_directory,
        manifest,
        begin,
        end,
        library,
        max_resident_bytes,
        expert_cache_bytes,
        context_tokens=None,
        *,
        max_bytes=256 * 1024 * 1024,
        max_staging_bytes=256 * 1024 * 1024,
        max_snapshot_bytes=256 * 1024 * 1024,
        max_conversion_bytes=2 * 1024 * 1024 * 1024,
        storage_roots=None,
    ):
        self.root = Path(model_directory).resolve(strict=True)
        from ...residency.nvme_storage import require_nvme_path

        require_nvme_path(self.root)
        self.config = c = OlmoeConfig.read(self.root)
        self.begin = bounded_int(
            begin, "begin", minimum=0, maximum=c.num_hidden_layers - 1
        )
        self.end = bounded_int(
            end, "end", minimum=self.begin + 1, maximum=c.num_hidden_layers
        )
        self.context_tokens = bounded_int(
            c.max_position_embeddings if context_tokens is None else context_tokens,
            "context_tokens",
            minimum=1,
            maximum=c.max_position_embeddings,
        )
        self.max_resident_bytes = _budget(max_resident_bytes, "max_resident_bytes")
        self.max_bytes = _budget(max_bytes, "max_bytes")
        self.max_staging_bytes = _budget(max_staging_bytes, "max_staging_bytes")
        self.max_snapshot_bytes = _budget(max_snapshot_bytes, "max_snapshot_bytes")
        self.max_conversion_bytes = _budget(
            max_conversion_bytes, "max_conversion_bytes"
        )
        self.expert_cache_bytes = _budget(expert_cache_bytes, "expert_cache_bytes")
        self.manifest = (
            SparseExpertManifest.read(manifest)
            if isinstance(manifest, (str, Path))
            else copy.deepcopy(manifest)
        )
        if not isinstance(self.manifest, SparseExpertManifest):
            raise TypeError("expected SparseExpertManifest or manifest path")
        self.manifest.validate()
        if len(self.manifest.layers) != c.num_hidden_layers:
            raise ValueError("leased manifest layer count does not match checkpoint")
        dtype = self.manifest.layers[begin].dtype
        if dtype not in _APPLY_ATTRIBUTES and dtype not in NUMBA_LEASED_FORMATS:
            raise ValueError("unsupported native leased dtype: " + dtype)
        # Bind the original checkpoint inventory to the exact expert format
        # selected by this leased executor before loading the native ABI or
        # reading any tensor payload.  The manifest format is not inferable
        # from the dense SafeTensors dtype.
        from ...source_scope import require_checkpoint_inventory_admission

        source_inventory = require_checkpoint_inventory_admission(
            self.root,
            family="olmoe",
            model_type="olmoe",
            backend="native",
            arithmetic="fp32",
            max_metadata_bytes=self.max_snapshot_bytes,
            persisted_format=dtype,
        )
        self.dtype = dtype
        self.numeric_class = (
            f"c-fp32-dense-double-block-dot-native-{dtype}-leased-v1"
            if dtype in _BLOCK_BYTES
            else F32_NUMERIC_CLASS
            if dtype == "float32"
            else NUMERIC_CLASS
            if dtype == "int8-row"
            else f"c-fp32-router-numba-{dtype}-leased-v1"
        )
        shapes = {
            name: shape
            for name, shape in _shapes(c).items()
            if name not in ("gate", "up", "down")
        }
        self.resident_weight_bytes = _admit(
            [_bytes(shape) for shape in shapes.values()],
            self.max_resident_bytes,
            self.max_bytes,
        )
        # The generic engine's status reports these; here at most one dense
        # layer is active per source loader.
        self._layer_weight_bytes = self.resident_weight_bytes
        self._active_weight_bytes = 0
        if dtype in _BLOCK_BYTES and (c.hidden_size % 32 or c.intermediate_size % 32):
            raise ValueError("native block-packed row widths must be multiples of 32")
        selected = self.manifest.layers[begin:end]
        self.payload_bytes = (
            3 * c.hidden_size * c.intermediate_size // 32 * _BLOCK_BYTES[dtype]
            if dtype in _BLOCK_BYTES
            else 3 * c.hidden_size * c.intermediate_size * 4
            if dtype == "float32"
            else 3 * c.hidden_size * c.intermediate_size
            + 4 * (2 * c.intermediate_size + c.hidden_size)
            if dtype == "int8-row"
            else selected[0].regions["0"].size
        )
        if len(selected) != end - begin or any(
            layer.dtype != dtype
            or any(
                region.size != self.payload_bytes for region in layer.regions.values()
            )
            for layer in selected
        ):
            raise ValueError(
                "leased native engine requires exact single-format regions"
            )
        if (
            self.payload_bytes > self.expert_cache_bytes
            or self.payload_bytes > self.max_bytes
        ):
            raise MemoryError(
                "one leased expert exceeds cache or native transfer budget"
            )
        self.executor = NativeSegmentExecutor(library, max_bytes=self.max_bytes)
        self._lock, self._sessions, self._closed = threading.RLock(), set(), False
        self._compositions = set()
        self.expert_scratch_bound_bytes = (
            self.payload_bytes + 3 * c.hidden_size * c.intermediate_size * 4
            if dtype in NUMBA_LEASED_FORMATS
            else 0
        )
        self.conversion_temporary_bound_bytes = max(
            2 * max(_bytes(s) for s in shapes.values()) + 16 * 65536,
            self.expert_scratch_bound_bytes,
        )
        if self.conversion_temporary_bound_bytes > self.max_conversion_bytes:
            raise MemoryError(
                "active dense/expert conversion exceeds max_conversion_bytes"
            )
        loader = None
        try:
            if dtype in _BLOCK_BYTES:
                self.executor.require_quantized(dtype)
            elif dtype == "float32":
                self.executor.require_f32_leased()
            elif dtype in NUMBA_LEASED_FORMATS:
                if self.executor._prepare is None or self.executor._residual is None:
                    raise RuntimeError(
                        "native library lacks leased routing/residual phases"
                    )
                olmoe_numba_backend(dtype)
            else:
                self.executor.require_leased()
            if (
                dtype in _BLOCK_BYTES
                or dtype == "float32"
                or dtype in NUMBA_LEASED_FORMATS
                or dtype in _APPLY_ATTRIBUTES
            ):
                loader = _LeasedDenseLoader(
                    self.root,
                    self.manifest,
                    begin,
                    end,
                    self.context_tokens,
                    self.expert_cache_bytes,
                    storage_roots,
                    dtype=dtype,
                    max_dense_decode_bytes=min(
                        self.max_conversion_bytes, OlmoeModel._matrix_decode_bytes
                    ),
                )
            else:
                loader = OlmoeSegmentEngine(
                    self.root,
                    self.manifest,
                    begin,
                    end,
                    self.context_tokens,
                    expert_cache_bytes=self.expert_cache_bytes,
                    io_mode="buffered",
                    storage_roots=storage_roots,
                )
            source_inventory.assert_unchanged()
            descriptors = (RangeLayer * (end - begin))()
            owned = []
            cfg = RangeConfig(
                VERSION,
                c.num_attention_heads,
                c.num_key_value_heads,
                c.num_experts_per_tok,
                int(c.norm_topk_prob),
                0,
                c.hidden_size,
                c.intermediate_size,
                c.num_experts,
                end - begin,
                self.context_tokens,
                c.rms_norm_eps,
                c.rope_theta,
            )
            self._range = SimpleNamespace(
                executor=self.executor, config=cfg, _layers=descriptors, _weights=owned
            )
            identity = dict(
                numeric_class=self.numeric_class,
                loader_identity=loader.execution_identity,
                range=[begin, end],
                heads=c.num_attention_heads,
                kv_heads=c.num_key_value_heads,
                epsilon=c.rms_norm_eps,
                theta=c.rope_theta,
                topk=c.num_experts_per_tok,
                normalize_topk=c.norm_topk_prob,
            )
            self.execution_identity = hashlib.sha256(
                canonical_json_bytes(identity)
            ).hexdigest()
            self._loader = loader
        except BaseException as primary:
            try:
                if loader is not None:
                    loader.close()
            except BaseException as cleanup:
                try:
                    primary.add_note(
                        "leased native loader cleanup failed: " + str(cleanup)[:240]
                    )
                except BaseException:
                    pass
            self._range = None
            executor = self.executor
            if executor is not None:
                try:
                    executor._release()
                except BaseException as cleanup:
                    try:
                        primary.add_note(
                            "leased native executor cleanup failed: "
                            + str(cleanup)[:240]
                        )
                    except BaseException:
                        pass
            self.executor = None
            raise

    @classmethod
    def compose(
        cls,
        engines,
        *,
        max_resident_bytes=None,
        max_bytes=None,
        context_tokens=None,
        max_staging_bytes=None,
        max_snapshot_bytes=None,
    ):
        """Share adjacent immutable dense ranges and pin their leased stores.

        Source sessions are never adopted. Closing sources is rejected until
        this composition closes; new sessions own one range-wide KV transaction.
        """
        engines = _bounded_compose_inputs(engines)
        if not engines or any(type(e) is not cls for e in engines):
            raise TypeError("expected nonempty leased engine sequence")
        if len({id(e) for e in engines}) != len(engines):
            raise ValueError("duplicate source ranges")
        with _COMPOSITION_LOCK, ExitStack() as locks:
            for e in sorted(engines, key=id):
                locks.enter_context(e._lock)
                e._check()
            first = engines[0]
            if any(
                e.config != first.config or e.manifest != first.manifest
                for e in engines
            ):
                raise ValueError("source checkpoint configs or exact manifests differ")
            if any(
                e.dtype != first.dtype or e.numeric_class != first.numeric_class
                for e in engines
            ):
                raise ValueError("source leased formats or numeric classes differ")
            if any(a.end != b.begin for a, b in zip(engines, engines[1:])):
                raise ValueError("source ranges must be adjacent and ordered")
            # Dense tensors are leased one layer at a time by the composed
            # executor; admit the largest active source layer, not their sum.
            resident = max(e.resident_weight_bytes for e in engines)
            budget = (
                resident
                if max_resident_bytes is None
                else _budget(max_resident_bytes, "max_resident_bytes")
            )
            limit = (
                min(e.max_bytes for e in engines)
                if max_bytes is None
                else _budget(max_bytes, "max_bytes")
            )
            if resident > budget:
                raise MemoryError(
                    "active composed dense layer exceeds max_resident_bytes"
                )
            largest_tensor = max(
                _bytes(shape)
                for name, shape in _shapes(first.config).items()
                if name not in ("gate", "up", "down")
            )
            if largest_tensor > limit:
                raise MemoryError("active composed dense tensor exceeds max_bytes")
            weights = []
            if max(first.payload_bytes, first.expert_scratch_bound_bytes) > limit:
                raise MemoryError(
                    "one packed expert or exact-format scratch exceeds composed transfer budget"
                )
            capacity_limit = min(e.context_tokens for e in engines)
            capacity = (
                capacity_limit
                if context_tokens is None
                else bounded_int(
                    context_tokens, "context_tokens", minimum=1, maximum=capacity_limit
                )
            )
            merged = cls.__new__(cls)
            merged.root, merged.config, merged.manifest = (
                first.root,
                first.config,
                first.manifest,
            )
            merged.begin, merged.end = first.begin, engines[-1].end
            merged.context_tokens = capacity
            merged.max_bytes, merged.max_resident_bytes = limit, budget
            merged.max_staging_bytes = (
                min(e.max_staging_bytes for e in engines)
                if max_staging_bytes is None
                else _budget(max_staging_bytes, "max_staging_bytes")
            )
            merged.max_snapshot_bytes = (
                min(e.max_snapshot_bytes for e in engines)
                if max_snapshot_bytes is None
                else _budget(max_snapshot_bytes, "max_snapshot_bytes")
            )
            merged.resident_weight_bytes = merged._layer_weight_bytes = resident
            merged._active_weight_bytes = 0
            merged.payload_bytes = first.payload_bytes
            merged.dtype, merged.numeric_class = first.dtype, first.numeric_class
            merged.expert_scratch_bound_bytes = first.expert_scratch_bound_bytes
            merged.conversion_temporary_bound_bytes = max(
                e.conversion_temporary_bound_bytes for e in engines
            )
            merged.max_conversion_bytes = min(e.max_conversion_bytes for e in engines)
            merged._sources = engines
            merged._source_layers = tuple(
                source
                for e in engines
                for source in getattr(e, "_source_layers", (e,) * (e.end - e.begin))
            )
            merged.expert_cache_bytes = sum(e.expert_cache_bytes for e in engines)
            merged.executor = copy.copy(first.executor)
            merged.executor.max_bytes = limit
            cfg = RangeConfig.from_buffer_copy(first._range.config)
            cfg.layers, cfg.capacity = merged.end - merged.begin, capacity
            descriptors = (RangeLayer * cfg.layers)()
            offset = 0
            for e in engines:
                for layer in e._range._layers:
                    descriptors[offset] = layer
                    offset += 1
            merged._range = SimpleNamespace(
                executor=merged.executor,
                config=cfg,
                _layers=descriptors,
                _weights=weights,
            )
            merged._lock, merged._sessions, merged._closed = (
                threading.RLock(),
                set(),
                False,
            )
            merged._compositions = set()
            identity = dict(
                numeric_class=merged.numeric_class,
                range=[merged.begin, merged.end],
                constituent_identities=[e.execution_identity for e in engines],
            )
            merged.execution_identity = hashlib.sha256(
                canonical_json_bytes(identity, allow_nan=True)
            ).hexdigest()
            try:
                for e in engines:
                    e._compositions.add(merged)
            except BaseException:
                for e in engines:
                    e._compositions.discard(merged)
                raise
            return merged

    def create_session(self, *, context_tokens=None):
        with self._lock:
            self._check()
            capacity = bounded_int(
                self.context_tokens if context_tokens is None else context_tokens,
                "context_tokens",
                minimum=1,
                maximum=self.context_tokens,
            )
            session = NativeLeasedOlmoeSegmentSession(self, capacity)
            try:
                self._sessions.add(session)
            except BaseException:
                session.close()
                raise
            return session

    def create_decoder_session(self, edge, *, context_tokens=None):
        if not isinstance(edge, NativeOlmoeEdge):
            raise TypeError("expected NativeOlmoeEdge")
        with self._lock, edge._lock:
            self._check()
            edge._check("both")
            if (
                self.begin != 0
                or self.end != self.config.num_hidden_layers
                or self.config != edge.config
            ):
                raise ValueError(
                    "leased decoder requires full matching range and edge configs"
                )
            decoder = NativeLeasedOlmoeDecoderSession(edge, self, context_tokens)
            try:
                edge._decoder_sessions.add(decoder)
            except BaseException:
                decoder.close()
                raise
            return decoder

    def staging_required(self, rows, capacity, *, vocab=None):
        if (
            type(rows) is not int
            or rows <= 0
            or type(capacity) is not int
            or not 1 <= capacity <= self.context_tokens
            or rows > self.context_tokens
        ):
            raise ValueError("positive batch rows and admitted KV capacity required")
        if vocab is not None and (
            type(vocab) is not int or not 0 < vocab <= self.config.vocab_size
        ):
            raise ValueError("vocabulary staging dimension exceeds the checkpoint")
        c = self.config
        n = rows * c.hidden_size
        kv = c.num_key_value_heads * (c.hidden_size // c.num_attention_heads)
        cache = capacity * kv
        routes = rows * c.num_experts_per_tok
        prepare = (
            4
            * (
                2 * n
                + 2 * cache
                + 3 * c.hidden_size
                + 2 * kv
                + capacity
                + c.num_experts
                + routes
            )
            + 8 * routes
        )
        apply = 4 * (n + c.intermediate_size + c.hidden_size)
        format_activation = (
            rows * (3 * c.intermediate_size + c.hidden_size) * 4
            if self.dtype in NUMBA_LEASED_FORMATS
            else 0
        )
        amount = (
            8 * (self.end - self.begin) * cache
            + 28 * n
            + 12 * routes
            + self.payload_bytes
            + self.expert_scratch_bound_bytes
            + format_activation
            + max(prepare, apply)
        )
        if vocab is not None:
            amount += 4 * (2 * n + 2 * rows * vocab + c.hidden_size) + 16 * rows
        return amount

    def _admit_call(self, rows, capacity, *, vocab=None):
        if self.staging_required(rows, capacity, vocab=vocab) > self.max_staging_bytes:
            raise MemoryError("leased transaction exceeds max_staging_bytes")
        c = self.config
        n = rows * c.hidden_size
        kv = c.num_key_value_heads * (c.hidden_size // c.num_attention_heads)
        routes = rows * c.num_experts_per_tok
        prepare = (
            4
            * (
                2 * n
                + 2 * capacity * kv
                + 3 * c.hidden_size
                + 2 * kv
                + capacity
                + c.num_experts
                + routes
            )
            + 8 * routes
        )
        apply = 4 * (n + c.intermediate_size + c.hidden_size)
        format_activation = (
            rows * (3 * c.intermediate_size + c.hidden_size) * 4
            if self.dtype in NUMBA_LEASED_FORMATS
            else 0
        )
        if (
            max(
                prepare,
                apply,
                8 * routes,
                self.payload_bytes,
                self.expert_scratch_bound_bytes + format_activation,
            )
            > self.max_bytes
        ):
            raise MemoryError("leased native phase exceeds max_bytes")

    def status(self):
        with self._lock:
            result = super().status()
            active = (
                0
                if self._closed
                else sum(
                    e._loader._active_layer_bytes
                    for e in set(getattr(self, "_source_layers", (self,)))
                    if e._loader is not None
                )
            )
            result.update(
                expert_storage=f"leased-{self.dtype}",
                disk_runtime_open=not self._closed,
                expert_cache_bytes=self.expert_cache_bytes,
                max_staging_bytes=self.max_staging_bytes,
                sparse_streamed_experts=True,
                resident_expert_weight_bytes=0,
                range_resident_weights=False,
                dense_resident_weights=False,
                dense_storage="checkpoint-file-layer-lease",
                resident_weight_bytes=active,
                active_layer_loaded=bool(active),
                max_active_dense_layer_bytes=self.resident_weight_bytes,
                checksum_policy="sha256-every-lease",
            )
            if not self._closed:
                sources = set(getattr(self, "_source_layers", (self,)))
                result["expert_cache_used_bytes"] = sum(
                    e._loader.experts.store._used() for e in sources
                )
            result["live_compositions"] = len(self._compositions)
            return result

    def close(self):
        with _COMPOSITION_LOCK, self._lock:
            if self._sessions:
                raise RuntimeError(
                    "close live sessions before closing native leased engine"
                )
            if self._compositions:
                raise RuntimeError(
                    "close live compositions before closing native leased engine"
                )
            if not self._closed:
                if hasattr(self, "_sources"):
                    with ExitStack() as locks:
                        for source in sorted(self._sources, key=id):
                            locks.enter_context(source._lock)
                        for source in self._sources:
                            source._compositions.discard(self)
                    self._sources = self._source_layers = ()
                else:
                    self._loader.close()
                    self._loader = None
                self._range = None
                self.executor = None
                self._closed = True


class NativeLeasedOlmoeSegmentSession(NativeOlmoeSegmentSession):
    numeric_class = NUMERIC_CLASS

    def __init__(self, engine, capacity):
        super().__init__(engine, capacity)
        self.numeric_class = engine.numeric_class

    def _layer(self, x, keys, values, position, index, cancelled=None):
        engine = self._engine
        source = (
            engine._source_layers[index]
            if hasattr(engine, "_source_layers")
            else engine
        )
        absolute_layer = engine.begin + index
        with source._loader.borrow_layer(
            engine._range._layers, index, absolute_layer, cancelled
        ):
            return self._layer_with_active_dense(
                x, keys, values, position, index, cancelled
            )

    def _layer_with_active_dense(
        self, x, keys, values, position, index, cancelled=None
    ):
        engine = self._engine
        executor = engine.executor
        c = RangeConfig.from_buffer_copy(self._native.engine.config)
        c.layers = 1
        residual, normalized = np.empty_like(x), np.empty_like(x)
        ids = np.empty((len(x), c.topk), np.uint64)
        weights = np.empty(ids.shape, np.float32)
        executor._check(
            executor._prepare(
                C.byref(c),
                C.byref(engine._range._layers[index]),
                _tensor(x),
                len(x),
                residual.ctypes.data,
                normalized.ctypes.data,
                x.size,
                ids.ctypes.data,
                weights.ctypes.data,
                ids.size,
                keys.ctypes.data,
                values.ctypes.data,
                keys.size,
                position,
                engine.max_bytes,
            )
        )
        accumulator = np.zeros_like(x)
        layer_id = f"model.layers.{engine.begin + index}"
        source = (
            engine._source_layers[index]
            if hasattr(engine, "_source_layers")
            else engine
        )
        started = time.perf_counter()
        # Group order follows first occurrence in the native route table. Only
        # selection/lease coordination happens here; weighting is performed in C.
        # Each distinct expert is leased once for every row (batch-union).
        if engine.dtype in NUMBA_LEASED_FORMATS:
            backend = olmoe_numba_backend(engine.dtype)
            runtime = source._loader.experts
            payload_source = _VerifiedLeasedPayloadSource(
                runtime,
                layer_id,
                source.manifest.layers[engine.begin + index].regions,
                cancelled=cancelled,
            )
            for expert in dict.fromkeys(map(int, ids.flat)):
                _cancel(cancelled)
                # The backends reject a row without routes, so only the rows
                # that selected this expert are submitted.
                rows = np.flatnonzero((ids == expert).any(axis=1))
                route_batch = [
                    [
                        (str(expert), float(weights[row, slot]))
                        for slot in range(c.topk)
                        if int(ids[row, slot]) == expert
                    ]
                    for row in rows
                ]
                contribution = backend.execute_batch(
                    payload_source,
                    normalized[rows],
                    route_batch,
                    hidden_size=c.hidden,
                    intermediate_size=c.intermediate,
                    dtype=engine.dtype,
                )
                updated = accumulator.copy()
                updated[rows] += contribution
                if not _finite(updated):
                    raise ValueError("leased Numba expert accumulation is nonfinite")
                accumulator = updated
        else:
            for expert in dict.fromkeys(map(int, ids.flat)):
                _cancel(cancelled)
                region = source.manifest.layers[engine.begin + index].regions[
                    str(expert)
                ]
                key = source._loader.experts.key(layer_id, str(expert))
                with source._loader.experts.store.acquire(key) as payload:
                    _cancel(cancelled)
                    if len(payload) != engine.payload_bytes:
                        raise ValueError("leased expert length mismatch")
                    # The lease is a read-only view of the store's buffer.
                    # Borrow its address without copying the expert; the
                    # array must be dropped before the lease releases the view.
                    packed = np.frombuffer(payload, dtype=np.uint8)
                    try:
                        if hashlib.sha256(packed).hexdigest() != region.sha256:
                            raise ValueError("leased expert checksum mismatch")
                        _cancel(cancelled)
                        updated = np.empty_like(x)
                        apply = getattr(executor, _APPLY_ATTRIBUTES[engine.dtype])
                        packed_pointer = C.cast(
                            C.c_void_p(packed.ctypes.data), C.c_char_p
                        )
                        executor._check(
                            apply(
                                _tensor(normalized),
                                len(x),
                                c.hidden,
                                c.intermediate,
                                ids.ctypes.data,
                                weights.ctypes.data,
                                ids.size,
                                c.topk,
                                c.experts,
                                expert,
                                packed_pointer,
                                packed.size,
                                _tensor(accumulator),
                                updated.ctypes.data,
                                x.size,
                                engine.max_bytes,
                            )
                        )
                        accumulator = updated
                    finally:
                        packed_pointer = packed = None
        # Route learning and lookahead are advisory. A rejected prefetch must
        # not discard a valid arithmetic result or prevent its KV transaction
        # from committing.
        _cancel(cancelled)
        try:
            source._loader.experts.record_external_routes(
                layer_id,
                [[str(expert) for expert in row] for row in ids.tolist()],
                elapsed=time.perf_counter() - started,
            )
        except Exception:
            pass
        _cancel(cancelled)
        out = np.empty_like(x)
        executor._check(
            executor._residual(
                _tensor(residual),
                _tensor(accumulator),
                out.ctypes.data,
                out.size,
                engine.max_bytes,
            )
        )
        return out

    def _execute(self, hidden, keys, values, position, cancelled=None):
        x = np.asarray(hidden)
        if x.ndim != 2 or not x.shape[0]:
            raise ValueError("hidden must be a nonempty FP32 matrix")
        x = _array(
            x,
            (len(x), self._engine.config.hidden_size),
            self._engine.max_bytes,
            "hidden",
        )
        for index in range(self._engine.end - self._engine.begin):
            _cancel(cancelled)
            x = self._layer(x, keys[index], values[index], position, index, cancelled)
        return x

    def _forward(self, hidden, cancelled):
        _cancel(cancelled)
        x = np.asarray(hidden)
        if x.ndim != 2 or not x.shape[0]:
            raise ValueError("hidden must be a nonempty FP32 matrix")
        if len(x) > self.context_tokens - self.position:
            raise ValueError("context capacity exceeded")
        self._engine._admit_call(len(x), self.context_tokens)
        n = self._native
        keys, values = n._keys.copy(), n._values.copy()
        out = self._execute(hidden, keys, values, n.position, cancelled)
        _cancel(cancelled)
        position = n.position + len(x)
        n._keys, n._values = keys, values
        n._position.value = position
        return out


class NativeLeasedOlmoeDecoderSession(NativeOlmoeDecoderSession):
    """Storage-coordinated C phases through head, with range-wide KV rollback."""

    numeric_class = NUMERIC_CLASS

    def __init__(self, edge, engine, capacity):
        super().__init__(edge, engine, capacity)
        self.numeric_class = engine.numeric_class

    def forward(self, token_ids, *, cancelled=None):
        with self._engine._lock, self._edge._lock, self._session._lock:
            self._check()
            session = self._session
            session._active = True
            try:
                _cancel(cancelled)
                remaining = session.context_tokens - session.position
                if remaining <= 0:
                    raise ValueError("context capacity exceeded")
                ids = _bounded_token_vector(token_ids, remaining, cancelled)
                if any(
                    value < 0 or value >= self._edge.config.vocab_size for value in ids
                ):
                    raise ValueError("token id is outside the OLMoE vocabulary")
                self._engine._admit_call(
                    len(ids), session.context_tokens, vocab=self._edge.config.vocab_size
                )
                native = session._native
                keys, values = native._keys.copy(), native._values.copy()
                hidden = self._edge.embeddings(ids)
                hidden = session._execute(
                    hidden, keys, values, native.position, cancelled
                )
                _cancel(cancelled)
                logits = self._edge.final_head(hidden)
                _cancel(cancelled)
                position = native.position + len(ids)
                native._keys, native._values = keys, values
                native._position.value = position
                return logits
            finally:
                session._active = False
