"""Checkpoint-backed native OLMoE ranges with admitted resident FP32 experts.

Packed INT8-row is decoded at load time, not by C during execution. No Python
range math, fallback, JIT or hidden disk runtime survives successful loading.
"""

import ctypes as C
import copy
from contextlib import ExitStack
import hashlib
from ...engine_checks import canonical_json_bytes
import math
import mmap
import os
from pathlib import Path
import sys
import threading
from types import SimpleNamespace

import numpy as np

from ...experts.expert_kernels import _decode_payload
from ...experts.expert_packing import _scan_directory, _source_stamp
from ...experts.expert_runtime import SparseExpertManifest
from ...segments.native_segment_executor import (
    NativeSegmentExecutor,
    NativeRangeSession,
    NativeExecutionError,
    RangeConfig,
    RangeLayer,
    VERSION,
    NUMERIC_CLASS,
    _tensor,
    _array,
)
from .olmoe import (
    OlmoeConfig,
    OlmoeModel,
    dense_execution_fingerprint,
    validate_olmoe_tensors,
)
from .olmoe_batch import _token_vector
from .olmoe_segments import OlmoeSegmentEngine, _cancel
from ...engine_checks import all_finite, bounded_int


_CHUNK = 65536


def _budget(value, name):
    return bounded_int(value, name, minimum=1, maximum=int(np.iinfo(np.intp).max))


def _finite(array):
    return all_finite(array, _CHUNK)


def _shapes(c):
    h, i, e = c.hidden_size, c.intermediate_size, c.num_experts
    w = c.num_key_value_heads * (h // c.num_attention_heads)
    return dict(
        input_norm=(h,),
        q=(h, h),
        k=(w, h),
        v=(w, h),
        o=(h, h),
        q_norm=(h,),
        k_norm=(w,),
        post_norm=(h,),
        router=(e, h),
        gate=(e, i, h),
        up=(e, i, h),
        down=(e, h, i),
    )


def _bytes(shape):
    return int(np.prod(shape, dtype=object)) * 4


def _admit(sizes, resident_limit, tensor_limit):
    required = sum(sizes)
    if required > resident_limit:
        raise MemoryError(
            f"resident FP32 weights require {required} bytes; budget is {resident_limit}"
        )
    if any(size > tensor_limit for size in sizes):
        raise MemoryError("weight tensor exceeds native max_bytes")
    return required


def _decode_expert(payload, banks, expert, h, i):
    # No view escapes the lease. Multiplication writes directly into owned banks.
    # Copy packed bytes so exception tracebacks cannot pin mmap-exported arrays
    # while loader cleanup closes the disk store.
    g, u, d, gs, us, ds = _decode_payload(
        memoryview(bytes(payload)), h, i, "int8-row", len(payload)
    )
    for bank, matrix, scales in zip(banks, (g, u, d), (gs, us, ds)):
        for row in range(matrix.shape[0]):
            for offset in range(0, matrix.shape[1], _CHUNK):
                np.multiply(
                    matrix[row, offset : offset + _CHUNK],
                    scales[row],
                    out=bank[expert, row, offset : offset + _CHUNK],
                    dtype=np.float32,
                )
        if not _finite(bank[expert]):
            raise ValueError("nonfinite decoded expert")


class _OwnedRange:
    """Register already privately owned loader arrays without duplicating banks."""

    def __init__(self, executor, c, layers, capacity):
        self.executor = executor
        self.config = RangeConfig(
            VERSION,
            c.num_attention_heads,
            c.num_key_value_heads,
            c.num_experts_per_tok,
            int(c.norm_topk_prob),
            0,
            c.hidden_size,
            c.intermediate_size,
            c.num_experts,
            len(layers),
            capacity,
            c.rms_norm_eps,
            c.rope_theta,
        )
        shapes = _shapes(c)
        self._layers = (RangeLayer * len(layers))()
        self._weights = []
        for index, layer in enumerate(layers):
            if set(layer) != set(shapes):
                raise ValueError("native layer fields mismatch")
            for name, shape in shapes.items():
                value = layer[name]
                if (
                    value.dtype != np.dtype("float32")
                    or value.shape != shape
                    or not value.flags.c_contiguous
                    or not _finite(value)
                ):
                    raise ValueError(f"invalid owned native tensor {name}")
                value.flags.writeable = False
                self._weights.append(value)
                setattr(self._layers[index], name, _tensor(value))


class NativeOlmoeSegmentEngine:
    """Load one checkpoint layer at a time for the generic native range path.

    Dense weights and all experts of the active layer are decoded to FP32 for
    the existing range ABI, then released before the next layer is loaded.
    ``max_resident_bytes`` bounds that active layer's final weights only; it
    does not bound KV, C scratch, conversion temporaries, OS cache or RSS.
    INT8-row manifests only. The explicit leased subclass keeps its own path.
    """

    native_range_execution = True
    range_resident_weights = False
    layerwise_loading = True
    sparse_streamed_experts = False
    numeric_class = NUMERIC_CLASS
    upstream_abi_compatible = False

    def __init__(
        self,
        model_directory,
        manifest,
        begin,
        end,
        library,
        max_resident_bytes,
        context_tokens=None,
        *,
        max_bytes=256 * 1024 * 1024,
        max_conversion_bytes=None,
        max_snapshot_bytes=256 * 1024 * 1024,
    ):
        self.root = Path(model_directory).resolve(strict=True)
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
        self.max_snapshot_bytes = _budget(max_snapshot_bytes, "max_snapshot_bytes")
        self.manifest = (
            SparseExpertManifest.read(manifest)
            if isinstance(manifest, (str, Path))
            else manifest
        )
        self.manifest.validate()
        shapes = _shapes(c)
        sizes = [_bytes(s) for s in shapes.values()]
        self._layer_weight_bytes = _admit(
            sizes, self.max_resident_bytes, self.max_bytes
        )
        h, i = c.hidden_size, c.intermediate_size
        payload_bytes = 3 * h * i + 4 * (2 * i + h)
        selected = self.manifest.layers[begin:end]
        if len(selected) != end - begin or any(
            layer.dtype != "int8-row"
            or any(region.size != payload_bytes for region in layer.regions.values())
            for layer in selected
        ):
            raise ValueError(
                "native checkpoint loader requires exact INT8-row payload lengths"
            )
        self.expert_cache_bytes = payload_bytes
        # Conservative array/byte temporary allowance beyond final owned weights.
        # Includes packed cache/copy, dense reads or endian fingerprint conversion
        # and bounded finite checks/ufunc work; excludes metadata, mmap VA and RSS.
        self.conversion_temporary_bound_bytes = (
            2 * max(sizes) + 2 * payload_bytes + 8 * (2 * i + h) + 16 * _CHUNK
        )
        if (
            max_conversion_bytes is not None
            and self.conversion_temporary_bound_bytes
            > _budget(max_conversion_bytes, "max_conversion_bytes")
        ):
            raise MemoryError("checkpoint conversion exceeds max_conversion_bytes")
        self.executor = NativeSegmentExecutor(library, max_bytes=self.max_bytes)
        self._lock = threading.RLock()
        self._sessions = set()
        self._closed = False
        self._active_weight_bytes = 0
        self.resident_weight_bytes = 0
        self._layer_identities = {}
        identities = []
        # Pin exact dense content without retaining the range. Each loader is
        # constrained to one layer and released before the next begins.
        for layer_index in range(begin, end):
            loader = OlmoeSegmentEngine(
                self.root,
                self.manifest,
                layer_index,
                layer_index + 1,
                self.context_tokens,
                expert_cache_bytes=payload_bytes,
            )
            try:
                self._layer_identities[layer_index] = loader.execution_identity
                identities.append(loader.execution_identity)
            finally:
                loader.close()
        self._range = SimpleNamespace(
            executor=self.executor,
            config=RangeConfig(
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
            ),
            _layers=(RangeLayer * (end - begin))(),
            _weights=[],
        )
        identity = dict(
            numeric_class=self.numeric_class,
            layer_identities=identities,
            range=[begin, end],
            hidden=h,
            intermediate=i,
            experts=c.num_experts,
            heads=c.num_attention_heads,
            kv_heads=c.num_key_value_heads,
            topk=c.num_experts_per_tok,
            normalize_topk=c.norm_topk_prob,
            epsilon=c.rms_norm_eps,
            theta=c.rope_theta,
        )
        self.execution_identity = hashlib.sha256(
            canonical_json_bytes(identity)
        ).hexdigest()

    def _check(self):
        if self._closed:
            raise RuntimeError("native engine is closed")

    def _load_active_range(self, layer_index, cancelled):
        """Materialize one admitted checkpoint layer for one native call."""
        _cancel(cancelled)
        h, i = self.config.hidden_size, self.config.intermediate_size
        payload_bytes = self.expert_cache_bytes
        loader = OlmoeSegmentEngine(
            self.root,
            self.manifest,
            layer_index,
            layer_index + 1,
            self.context_tokens,
            expert_cache_bytes=payload_bytes,
        )
        active = None
        try:
            if loader.execution_identity != self._layer_identities.get(layer_index):
                raise ValueError(
                    "checkpoint layer changed after native engine admission"
                )
            layer = dict(loader.layers[0])
            shapes = _shapes(self.config)
            banks = [
                np.empty(shapes[name], np.float32) for name in ("gate", "up", "down")
            ]
            for expert in range(self.config.num_experts):
                _cancel(cancelled)
                key = loader.experts.key(f"model.layers.{layer_index}", str(expert))
                with loader.experts.store.acquire(key) as payload:
                    _decode_expert(payload, banks, expert, h, i)
            layer.update(zip(("gate", "up", "down"), banks))
            active = _OwnedRange(
                self.executor, self.config, [layer], self.context_tokens
            )
            if (
                sum(weight.nbytes for weight in active._weights)
                != self._layer_weight_bytes
            ):
                raise RuntimeError("active layer weight admission mismatch")
            self._active_weight_bytes = self._layer_weight_bytes
            self.resident_weight_bytes = self._layer_weight_bytes
            return active
        finally:
            loader.close()

    def _forward_layerwise(self, native, hidden, *, context_tokens, cancelled):
        """Run a range as sequential one-layer C transactions.

        KV writes for each layer target only the uncommitted token suffix. The
        shared session position is published after every layer and cancellation
        boundary succeeds, so partial failures cannot expose an incomplete step.
        """
        _cancel(cancelled)
        c = native.engine.config
        x = np.asarray(hidden)
        if x.ndim != 2 or not x.shape[0]:
            raise ValueError("hidden must be nonempty FP32 rows x hidden")
        x = _array(x, (x.shape[0], c.hidden), self.max_bytes, "hidden")
        start = native.position
        if x.shape[0] > context_tokens - start:
            raise NativeExecutionError(5)
        stop = start + x.shape[0]
        try:
            for local, layer_index in enumerate(range(self.begin, self.end)):
                active = None
                try:
                    _cancel(cancelled)
                    active = self._load_active_range(layer_index, cancelled)
                    layer_config = RangeConfig.from_buffer_copy(active.config)
                    layer_config.capacity = context_tokens
                    keys, values = native._keys[local], native._values[local]
                    position = C.c_uint64(start)
                    output = np.empty_like(x)
                    self.executor._check(
                        self.executor.lib.oa_executor_range(
                            C.byref(layer_config),
                            active._layers,
                            1,
                            _tensor(x),
                            len(x),
                            output.ctypes.data,
                            output.size,
                            keys.ctypes.data,
                            values.ctypes.data,
                            keys.size,
                            C.byref(position),
                            self.max_bytes,
                        )
                    )
                    if position.value != stop:
                        raise RuntimeError(
                            "native layer did not advance the admitted token range"
                        )
                    x = output
                finally:
                    active = None
                    self._active_weight_bytes = 0
                    self.resident_weight_bytes = 0
            _cancel(cancelled)
            return x, stop
        finally:
            # Any per-layer KV writes are beyond the still-unpublished shared
            # position on failure, and therefore cannot become live history.
            self._active_weight_bytes = 0
            self.resident_weight_bytes = 0

    @classmethod
    def compose(
        cls, engines, *, max_resident_bytes=None, max_bytes=None, context_tokens=None
    ):
        """Compose adjacent checkpoint ranges without retaining their weights.

        The composed engine reopens each source layer on demand. It has its own
        identity and new KV sessions; no existing KV is migrated.
        """
        engines = tuple(engines)
        if not engines or any(not isinstance(e, cls) for e in engines):
            raise TypeError("expected a nonempty sequence of NativeOlmoeSegmentEngine")
        if len({id(e) for e in engines}) != len(engines):
            raise ValueError("duplicate source ranges")
        if any(e.sparse_streamed_experts for e in engines):
            raise ValueError("resident composition cannot accept leased expert ranges")
        with ExitStack() as locks:
            for engine in sorted(engines, key=id):
                locks.enter_context(engine._lock)
                engine._check()
            first = engines[0]
            if any(
                e.config != first.config
                or e.manifest.fingerprint != first.manifest.fingerprint
                for e in engines
            ):
                raise ValueError(
                    "source range checkpoint configs or fingerprints differ"
                )
            if any(
                left.end != right.begin for left, right in zip(engines, engines[1:])
            ):
                raise ValueError("source ranges must be adjacent and ordered")
            resident = max(e._layer_weight_bytes for e in engines)
            budget = (
                min(e.max_resident_bytes for e in engines)
                if max_resident_bytes is None
                else _budget(max_resident_bytes, "max_resident_bytes")
            )
            if resident > budget:
                raise MemoryError("composed active layer exceeds max_resident_bytes")
            limit = (
                min(e.max_bytes for e in engines)
                if max_bytes is None
                else _budget(max_bytes, "max_bytes")
            )
            _admit(
                [_bytes(shape) for shape in _shapes(first.config).values()],
                budget,
                limit,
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
                copy.deepcopy(first.manifest),
            )
            merged.begin, merged.end = first.begin, engines[-1].end
            merged.context_tokens = capacity
            merged.max_resident_bytes, merged.max_bytes = budget, limit
            merged.max_snapshot_bytes = min(e.max_snapshot_bytes for e in engines)
            merged._layer_weight_bytes = resident
            merged.resident_weight_bytes = 0
            merged.conversion_temporary_bound_bytes = max(
                e.conversion_temporary_bound_bytes for e in engines
            )
            merged.expert_cache_bytes = min(e.expert_cache_bytes for e in engines)
            merged.executor = copy.copy(first.executor)
            merged.executor.max_bytes = limit
            merged._lock, merged._sessions, merged._closed = (
                threading.RLock(),
                set(),
                False,
            )
            merged._active_weight_bytes = 0
            merged._layer_identities = {
                layer: engine._layer_identities[layer]
                for engine in engines
                for layer in range(engine.begin, engine.end)
            }
            config = RangeConfig.from_buffer_copy(first._range.config)
            config.layers = sum(e.end - e.begin for e in engines)
            config.capacity = capacity
            descriptors = (RangeLayer * config.layers)()
            merged._range = SimpleNamespace(
                executor=merged.executor,
                config=config,
                _layers=descriptors,
                _weights=[],
            )
            identity = dict(
                numeric_class=merged.numeric_class,
                range=[merged.begin, merged.end],
                layer_identities=[
                    merged._layer_identities[layer]
                    for layer in range(merged.begin, merged.end)
                ],
            )
            merged.execution_identity = hashlib.sha256(
                canonical_json_bytes(identity, allow_nan=True)
            ).hexdigest()
            return merged

    def create_session(self, *, context_tokens=None):
        with self._lock:
            self._check()
            capacity = bounded_int(
                self.context_tokens if context_tokens is None else context_tokens,
                "session context_tokens",
                minimum=1,
                maximum=self.context_tokens,
            )
            session = NativeOlmoeSegmentSession(self, capacity)
            self._sessions.add(session)
            return session

    def forward(self, session, hidden, *, cancelled=None):
        if (
            not isinstance(session, NativeOlmoeSegmentSession)
            or session._engine is not self
        ):
            raise ValueError("session belongs to another native engine")
        return session.forward(hidden, cancelled=cancelled)

    def status(self):
        with self._lock:
            return dict(
                range=(self.begin, self.end),
                numeric_class=self.numeric_class,
                native_range_execution=True,
                range_resident_weights=False,
                layerwise_loading=True,
                sparse_streamed_experts=False,
                expert_storage="one-layer-fp32-decoded-int8-row",
                resident_weight_bytes=0 if self._closed else self._active_weight_bytes,
                admitted_weight_bytes=self._layer_weight_bytes,
                max_resident_bytes=self.max_resident_bytes,
                max_active_weight_bytes=self._layer_weight_bytes,
                conversion_temporary_bound_bytes=self.conversion_temporary_bound_bytes,
                shares_resident_weights=False,
                active_layer_loaded=bool(self._active_weight_bytes),
                disk_runtime_open=False,
                live_sessions=len(self._sessions),
                closed=self._closed,
            )

    def close(self):
        with self._lock:
            if self._sessions:
                raise RuntimeError("close live sessions before closing native engine")
            if not self._closed:
                self._range = None
                self._layer_identities.clear()
                self._active_weight_bytes = 0
                self.resident_weight_bytes = 0
                self._closed = True

    def __enter__(self):
        self._check()
        return self

    def __exit__(self, *exc):
        self.close()


class NativeOlmoeSegmentSession:
    native_range_execution = True
    numeric_class = NUMERIC_CLASS

    def __init__(self, engine, capacity):
        self._engine = engine
        self.context_tokens = capacity
        self._lock = threading.RLock()
        self._closed = False
        self._active = False
        owned = engine._range
        config = RangeConfig.from_buffer_copy(owned.config)
        config.capacity = capacity
        view = SimpleNamespace(
            executor=engine.executor, config=config, _layers=owned._layers
        )
        self._native = NativeRangeSession(view)
        self.kv_bytes = self._native.kv_bytes

    def _check(self):
        self._engine._check()
        if self._closed:
            raise RuntimeError("native session is closed")
        if self._active:
            raise RuntimeError("native session is executing")

    @property
    def position(self):
        with self._lock:
            return self._native.position

    def forward(self, hidden, *, cancelled=None):
        with self._engine._lock, self._lock:
            self._check()
            self._active = True
            try:
                return self._forward(hidden, cancelled)
            finally:
                self._active = False

    def _forward(self, hidden, cancelled):
        out, position = self._forward_staged(hidden, cancelled)
        self._native._position.value = position
        return out

    def _forward_staged(self, hidden, cancelled):
        return self._engine._forward_layerwise(
            self._native,
            hidden,
            context_tokens=self.context_tokens,
            cancelled=cancelled,
        )

    def reset(self):
        with self._engine._lock, self._lock:
            self._check()
            self._native.reset()

    def snapshot_metadata(self):
        with self._engine._lock, self._lock:
            self._check()
            e = self._engine
            return dict(
                format="openagent.native-olmoe-segment.v1",
                fingerprint=e.manifest.fingerprint,
                execution_identity=e.execution_identity,
                range=(e.begin, e.end),
                numeric_class=self.numeric_class,
                context_tokens=self.context_tokens,
            )

    def snapshot_state(self):
        with self._engine._lock, self._lock:
            metadata = self.snapshot_metadata()
            pos = self.position
            n = self._native
            active_bytes = (
                2 * n._keys.shape[0] * n._keys.shape[1] * pos * n._keys.shape[3] * 4
            )
            if active_bytes > self._engine.max_snapshot_bytes:
                raise MemoryError("snapshot arrays exceed max_snapshot_bytes")
            return dict(
                metadata,
                position=pos,
                keys=[a[:, :pos].copy() for a in n._keys],
                values=[a[:, :pos].copy() for a in n._values],
            )

    def restore_state(self, state):
        with self._engine._lock, self._lock:
            expected = self.snapshot_metadata()
            if type(state) is not dict or set(state) != set(expected) | {
                "position",
                "keys",
                "values",
            }:
                raise ValueError("invalid native snapshot fields")
            for name, value in expected.items():
                if type(state[name]) is not type(value) or state[name] != value:
                    raise ValueError(f"native snapshot {name} mismatch")
            if any(type(i) is not int for i in state["range"]):
                raise ValueError("invalid native snapshot range")
            pos = bounded_int(
                state["position"],
                "snapshot position",
                minimum=0,
                maximum=self.context_tokens,
            )
            n = self._native
            if n.kv_bytes > self._engine.max_snapshot_bytes:
                raise MemoryError("restore staging exceeds max_snapshot_bytes")
            for field, targets in (("keys", n._keys), ("values", n._values)):
                if type(state[field]) is not list or len(state[field]) != len(targets):
                    raise ValueError("invalid native snapshot layer count")
                for source, target in zip(state[field], targets):
                    if (
                        not isinstance(source, np.ndarray)
                        or source.dtype != np.dtype("float32")
                        or source.shape != target[:, :pos].shape
                        or not _finite(source)
                    ):
                        raise ValueError("invalid native snapshot KV")
            keys, values = np.zeros_like(n._keys), np.zeros_like(n._values)
            for destination, field in ((keys, "keys"), (values, "values")):
                for target, source in zip(destination, state[field]):
                    target[:, :pos] = source
            n._keys, n._values = keys, values
            n._position.value = pos

    def close(self):
        with self._engine._lock, self._lock:
            if self._active:
                raise RuntimeError("native session is executing")
            if not self._closed:
                self._native.close()
                self._engine._sessions.discard(self)
                self._closed = True

    def __enter__(self):
        self._check()
        return self

    def __exit__(self, *exc):
        self.close()


class NativeOlmoeEdge:
    """Load only requested embedding/head payloads; no layer or expert payloads."""

    _tensor = OlmoeModel._tensor
    native_range_execution = True
    numeric_class = NUMERIC_CLASS

    def __init__(
        self,
        model_directory,
        library,
        max_resident_bytes,
        *,
        mode="both",
        max_bytes=256 * 1024 * 1024,
        max_conversion_bytes=None,
        max_mapped_bytes=64 * 1024 * 1024 * 1024,
    ):
        if mode not in ("embedding", "head", "both"):
            raise ValueError("mode must be embedding, head or both")
        self.root = Path(model_directory).resolve(strict=True)
        self.mode = mode
        self.max_resident_bytes = _budget(max_resident_bytes, "max_resident_bytes")
        self.max_bytes = _budget(max_bytes, "max_bytes")
        self.max_mapped_bytes = _budget(max_mapped_bytes, "max_mapped_bytes")
        self.max_conversion_bytes = _budget(
            OlmoeModel._matrix_decode_bytes
            if max_conversion_bytes is None
            else max_conversion_bytes,
            "max_conversion_bytes",
        )
        self._matrix_decode_bytes = self.max_conversion_bytes
        self._mapped_regions = []
        self._mapped_tensors = {}
        self._mapped_file_stamps = {}
        self._mapped_tensor_bytes = 0
        self._mapped_region_bytes = 0
        self._lock = threading.RLock()
        self._closed = False
        self._closing = False
        self._decoder_sessions = set()
        self.embed = self.lm_head = self.final_norm = None
        self._index = {}
        # The edge loads dense checkpoint tensors independently of the leased
        # range engine. Guard this public loader boundary itself so direct
        # callers cannot rely on a separate engine/CLI admission having run.
        # Admission comes first: nothing in the checkpoint, not even its
        # config, is read until the exact tuple is admitted.
        from ...source_scope import require_checkpoint_inventory_admission

        source_inventory = require_checkpoint_inventory_admission(
            self.root,
            family="olmoe",
            model_type="olmoe",
            backend="native",
            arithmetic="fp32",
            max_metadata_bytes=self.max_bytes,
            persisted_format="float32",
        )
        self.executor = None
        try:
            self.config = c = OlmoeConfig.read(self.root)
            self._index = _scan_directory(self.root)
            validate_olmoe_tensors(c, self._index)
            shape = (c.vocab_size, c.hidden_size)
            selected = []
            if mode in ("embedding", "both"):
                selected.append(("model.embed_tokens.weight", shape, "embed"))
            if mode in ("head", "both"):
                selected.append(("lm_head.weight", shape, "lm_head"))
            map_specs = {
                name: self._mapped_f32_extent(name, expected_shape)
                for name, expected_shape, _ in selected
                if self._can_map_f32(name, expected_shape)
            }
            mapped_bytes = sum(item[1] for item in map_specs.values())
            mapped_regions = sum(item[4] for item in map_specs.values())
            if (
                mapped_bytes > self.max_mapped_bytes
                or mapped_regions > self.max_mapped_bytes
            ):
                raise MemoryError(
                    "mapped embedding/head ranges exceed max_mapped_bytes"
                )
            resident_sizes = []
            decoded_elements = []
            for name, expected_shape, _ in selected:
                size = math.prod(expected_shape) * 4
                if name not in map_specs:
                    resident_sizes.append(size)
                    decoded_elements.append(math.prod(expected_shape))
            if mode in ("head", "both"):
                norm_size = c.hidden_size * 4
                resident_sizes.append(norm_size)
                decoded_elements.append(c.hidden_size)
            self.resident_weight_bytes = sum(resident_sizes)
            if self.resident_weight_bytes > self.max_resident_bytes:
                raise MemoryError("resident edge tensors exceed max_resident_bytes")
            self.conversion_temporary_bound_bytes = max(
                [3 * elements for elements in decoded_elements] + [16 * _CHUNK]
            )
            if self.conversion_temporary_bound_bytes > self.max_conversion_bytes:
                raise MemoryError("edge decode scratch exceeds max_conversion_bytes")
            self.executor = NativeSegmentExecutor(library, max_bytes=self.max_bytes)
            for name, expected_shape, attribute in selected:
                if name in map_specs:
                    array = self._map_f32_tensor(name, expected_shape)
                    setattr(self, attribute, array)
                else:
                    array = self._tensor(name, expected_shape)
                    if not _finite(array):
                        raise ValueError("nonfinite native edge weights")
                    array.flags.writeable = False
                    setattr(self, attribute, array)
            if mode in ("head", "both"):
                self.final_norm = self._tensor("model.norm.weight", (c.hidden_size,))
                if not _finite(self.final_norm):
                    raise ValueError("nonfinite native edge weights")
                self.final_norm.flags.writeable = False
            source_inventory.assert_unchanged()
            self._assert_mapped_identity()
            tensors = [
                (name, array)
                for name, array in (
                    ("embedding", self.embed),
                    ("head", self.lm_head),
                    ("norm", self.final_norm),
                )
                if array is not None
            ]
            identity = dict(
                weights=dense_execution_fingerprint(tensors),
                mode=mode,
                hidden=c.hidden_size,
                vocab=c.vocab_size,
                epsilon=c.rms_norm_eps,
                numeric_class=self.numeric_class,
            )
            self.execution_identity = hashlib.sha256(
                canonical_json_bytes(identity)
            ).hexdigest()
        except BaseException as primary:
            self.embed = self.lm_head = self.final_norm = None
            self._mapped_tensors.clear()
            self._index.clear()
            array = None
            tensors = None
            cleanup_errors = self._close_mapped_regions()
            if self.executor is not None:
                try:
                    self.executor._release()
                except BaseException as cleanup:
                    cleanup_errors.append(cleanup)
            for cleanup in cleanup_errors:
                try:
                    primary.add_note(
                        "native edge construction cleanup failed: " + str(cleanup)[:240]
                    )
                except BaseException:
                    pass
            raise

    def _check(self, required):
        if self._closed or self._closing:
            raise RuntimeError("native edge is closed")
        if self.mode not in (required, "both"):
            raise RuntimeError(f"native edge did not load {required} weights")

    def _mapped_f32_extent(self, name, expected_shape):
        try:
            path, tensor, data_base = self._index[name]
        except KeyError:
            raise ValueError(
                "mapped SafeTensors weight is absent from the checkpoint"
            ) from None
        if (
            tensor.get("dtype") != "F32"
            or tensor.get("shape") != list(expected_shape)
            or type(tensor.get("data_offsets")) is not list
            or len(tensor["data_offsets"]) != 2
        ):
            raise ValueError(
                "mapped edge weights require exact F32 SafeTensors geometry"
            )
        start, end = tensor["data_offsets"]
        byte_count = math.prod(expected_shape) * 4
        if (
            type(start) is not int
            or type(end) is not int
            or start < 0
            or end - start != byte_count
        ):
            raise ValueError(
                "mapped edge tensor byte extent differs from its admitted shape"
            )
        absolute = data_base + start
        path_size = path.stat().st_size
        if absolute < data_base or absolute + byte_count > path_size:
            raise ValueError("mapped edge tensor exceeds its checkpoint shard")
        granularity = mmap.ALLOCATIONGRANULARITY
        map_offset = absolute - (absolute % granularity)
        delta = absolute - map_offset
        map_length = delta + byte_count
        if map_offset < 0 or map_offset + map_length > path_size:
            raise ValueError("mapped edge range exceeds its checkpoint shard")
        stamp = tensor.get("_source_stamp")
        if type(stamp) is not tuple:
            raise ValueError("mapped edge tensor lacks its admitted file identity")
        return path, byte_count, map_offset, delta, map_length, stamp

    def _can_map_f32(self, name, expected_shape):
        if sys.byteorder != "little" or self._index[name][1].get("dtype") != "F32":
            return False
        _, _, map_offset, delta, _, _ = self._mapped_f32_extent(name, expected_shape)
        return (map_offset + delta) % np.dtype("<f4").alignment == 0

    def _map_f32_tensor(self, name, expected_shape):
        path, byte_count, map_offset, delta, map_length, stamp = (
            self._mapped_f32_extent(name, expected_shape)
        )
        if path.is_symlink():
            raise ValueError("mapped checkpoint shards cannot be symbolic links")
        if self._mapped_region_bytes + map_length > self.max_mapped_bytes:
            raise MemoryError("mapped edge ranges exceed max_mapped_bytes")
        mapping = None
        try:
            with path.open("rb", buffering=0) as source:
                if _source_stamp(os.fstat(source.fileno())) != stamp:
                    raise ValueError("checkpoint shard changed before edge mapping")
                mapping = mmap.mmap(
                    source.fileno(),
                    map_length,
                    access=mmap.ACCESS_READ,
                    offset=map_offset,
                )
                if (
                    _source_stamp(os.fstat(source.fileno())) != stamp
                    or _source_stamp(path.stat()) != stamp
                    or path.is_symlink()
                ):
                    raise ValueError("checkpoint shard changed during edge mapping")
            array = np.ndarray(
                expected_shape,
                dtype=np.dtype("<f4"),
                buffer=mapping,
                offset=delta,
                order="C",
            )
            if (
                array.dtype != np.dtype("float32")
                or not array.flags.c_contiguous
                or not array.flags.aligned
                or not _finite(array)
            ):
                raise ValueError("mapped F32 edge weights are invalid or nonfinite")
            array.flags.writeable = False
            self._mapped_regions.append(mapping)
            self._mapped_tensors[name] = array
            self._mapped_file_stamps[path] = stamp
            self._mapped_tensor_bytes += byte_count
            self._mapped_region_bytes += map_length
            return array
        except BaseException as primary:
            array = None
            if mapping is not None:
                try:
                    mapping.close()
                except BaseException as cleanup:
                    try:
                        primary.add_note(
                            "mapped edge cleanup failed: " + str(cleanup)[:240]
                        )
                    except BaseException:
                        pass
            raise

    def _assert_mapped_identity(self):
        for path, stamp in self._mapped_file_stamps.items():
            if path.is_symlink() or _source_stamp(path.stat()) != stamp:
                raise ValueError("mapped checkpoint shard changed after edge admission")
            with path.open("rb", buffering=0) as source:
                if (
                    _source_stamp(os.fstat(source.fileno())) != stamp
                    or _source_stamp(path.stat()) != stamp
                    or path.is_symlink()
                ):
                    raise ValueError("mapped checkpoint shard changed during edge use")

    def _close_mapped_regions(self):
        failures = []
        remaining = []
        for mapping in reversed(self._mapped_regions):
            try:
                mapping.close()
            except BaseException as exc:
                failures.append(exc)
                remaining.append(mapping)
        self._mapped_regions = list(reversed(remaining))
        return failures

    def embeddings(self, token_ids):
        with self._lock:
            self._check("embedding")
            self._assert_mapped_identity()
            ids = np.ascontiguousarray(_token_vector(token_ids), dtype=np.int64)
            h = self.config.hidden_size
            if ids.nbytes > self.max_bytes or len(ids) * h * 4 > self.max_bytes:
                raise NativeExecutionError(5)
            if np.any(ids < 0) or np.any(ids >= self.config.vocab_size):
                raise ValueError("token id is outside the OLMoE vocabulary")
            # Embedding is an exact row gather. Index the mapped F32 payload
            # directly rather than passing its full tensor length to the v1 C
            # ABI, whose `max_bytes` contract intentionally caps full tensors.
            out = np.array(self.embed[ids], dtype=np.float32, order="C", copy=True)
            if not _finite(out):
                raise ValueError("mapped embedding rows are nonfinite")
            self._assert_mapped_identity()
            return out

    def final_head(self, hidden):
        with self._lock:
            self._check("head")
            x = np.asarray(hidden)
            h, v = self.config.hidden_size, self.config.vocab_size
            if x.ndim != 2 or not x.shape[0]:
                raise ValueError("hidden must be nonempty FP32 rows x hidden")
            x = _array(x, (len(x), h), self.max_bytes, "hidden")
            if len(x) * v * 4 > self.max_bytes:
                raise NativeExecutionError(5)
            self._assert_mapped_identity()
            out = np.empty((len(x), v), np.float32)
            limit_elements = self.max_bytes // 4
            scratch_elements = self.max_conversion_bytes // 4
            max_weight_rows = limit_elements // h
            max_scratch_rows = (scratch_elements - h) // (2 * len(x))
            chunk = min(v, max_weight_rows, max_scratch_rows)
            if chunk <= 0:
                raise NativeExecutionError(5)
            for start in range(0, v, chunk):
                stop = min(v, start + chunk)
                weight = self.lm_head[start:stop]
                chunk_output = np.empty((len(x), stop - start), np.float32)
                self.executor._check(
                    self.executor.lib.oa_executor_head(
                        _tensor(x),
                        len(x),
                        h,
                        _tensor(self.final_norm),
                        _tensor(weight),
                        stop - start,
                        self.config.rms_norm_eps,
                        chunk_output.ctypes.data,
                        chunk_output.size,
                        self.max_bytes,
                    )
                )
                out[:, start:stop] = chunk_output
            self._assert_mapped_identity()
            return out

    def status(self):
        with self._lock:
            return dict(
                mode=self.mode,
                native_range_execution=True,
                numeric_class=self.numeric_class,
                resident_weight_bytes=0 if self._closed else self.resident_weight_bytes,
                admitted_weight_bytes=self.resident_weight_bytes,
                max_resident_bytes=self.max_resident_bytes,
                conversion_temporary_bound_bytes=self.conversion_temporary_bound_bytes,
                mapped_tensor_bytes=0 if self._closed else self._mapped_tensor_bytes,
                mapped_region_bytes=0 if self._closed else self._mapped_region_bytes,
                max_mapped_bytes=self.max_mapped_bytes,
                live_decoder_sessions=len(self._decoder_sessions),
                closed=self._closed,
            )

    def create_session(self, engine, *, context_tokens=None):
        """Full-checkpoint token-to-logit session with atomic C KV/head execution."""
        if not isinstance(engine, NativeOlmoeSegmentEngine):
            raise TypeError("expected NativeOlmoeSegmentEngine")
        with engine._lock, self._lock:
            engine._check()
            self._check("both")
            if engine.sparse_streamed_experts:
                raise RuntimeError(
                    "leased ranges require engine.create_decoder_session(edge)"
                )
            if engine.begin != 0 or engine.end != engine.config.num_hidden_layers:
                raise ValueError("decoder session requires the full layer range")
            if engine.config != self.config:
                raise ValueError("edge and range checkpoint configs differ")
            if (
                not engine.layerwise_loading
                and engine.executor._decode is None
                and not self._mapped_tensor_bytes
            ):
                raise RuntimeError(
                    "native library lacks atomic decode; rebuild segment_executor.c"
                )
            session = NativeOlmoeDecoderSession(self, engine, context_tokens)
            self._decoder_sessions.add(session)
            return session

    def close(self):
        with self._lock:
            if self._decoder_sessions:
                raise RuntimeError(
                    "close live decoder sessions before closing native edge"
                )
            self._closing = True
            self.embed = self.lm_head = self.final_norm = None
            self._mapped_tensors.clear()
            failures = self._close_mapped_regions()
            if failures:
                raise RuntimeError(
                    "mapped OLMoE edge regions could not be released"
                ) from failures[0]
            self._mapped_file_stamps.clear()
            self._index.clear()
            self._mapped_tensor_bytes = self._mapped_region_bytes = 0
            self._closed = True
            self._closing = False

    def __enter__(self):
        if self._closed:
            raise RuntimeError("native edge is closed")
        return self

    def __exit__(self, *exc):
        self.close()


class NativeOlmoeDecoderSession:
    """Token IDs -> all-row logits, with one C transaction through final head.

    Owns a range session and pins edge weights. Snapshot identity includes both
    edges and range. This does not provide sampling or packed expert streaming.
    """

    native_range_execution = True
    numeric_class = NUMERIC_CLASS

    def __init__(self, edge, engine, capacity):
        self._edge, self._engine = edge, engine
        self._session = engine.create_session(context_tokens=capacity)
        self.context_tokens = self._session.context_tokens
        self.kv_bytes = self._session.kv_bytes
        self._closed = False

    @property
    def position(self):
        return self._session.position

    def _check(self):
        if self._closed:
            raise RuntimeError("native decoder session is closed")
        self._edge._check("both")
        self._session._check()

    def forward(self, token_ids, *, cancelled=None):
        with self._engine._lock, self._edge._lock, self._session._lock:
            self._check()
            session = self._session
            session._active = True
            try:
                _cancel(cancelled)
                ids = np.ascontiguousarray(_token_vector(token_ids), dtype=np.int64)
                native = session._native
                c = native.engine.config
                limit = min(self._engine.max_bytes, self._edge.max_bytes)
                vocab = self._edge.config.vocab_size
                if ids.nbytes > limit or len(ids) * vocab * 4 > limit:
                    raise NativeExecutionError(5)
                if len(ids) > self.context_tokens - native.position:
                    raise NativeExecutionError(5)
                if self._engine.layerwise_loading:
                    # Generic ranges stream one loaded layer through the range
                    # ABI. Keep the session position unpublished until both
                    # the final head and cancellation boundary have succeeded.
                    hidden = self._edge.embeddings(ids)
                    hidden, next_position = session._forward_staged(hidden, cancelled)
                    logits = self._edge.final_head(hidden)
                    _cancel(cancelled)
                    native._position.value = next_position
                    return logits
                if self._edge._mapped_tensor_bytes:
                    # The atomic v1 decode symbol bounds full edge tensors by
                    # max_bytes. Keep the same C range/head arithmetic with
                    # mapped edges by staging KV around the two bounded C calls.
                    old_keys, old_values, old_position = (
                        native._keys,
                        native._values,
                        native._position,
                    )
                    native._keys, native._values = old_keys.copy(), old_values.copy()
                    native._position = C.c_uint64(old_position.value)
                    try:
                        hidden = self._edge.embeddings(ids)
                        hidden = native.forward(hidden)
                        logits = self._edge.final_head(hidden)
                        _cancel(cancelled)
                        return logits
                    except BaseException:
                        native._keys, native._values, native._position = (
                            old_keys,
                            old_values,
                            old_position,
                        )
                        raise
                keys, values = native._keys, native._values
                if cancelled is not None:
                    keys, values = keys.copy(), values.copy()
                pos = C.c_uint64(native.position)
                out = np.empty((len(ids), vocab), np.float32)
                self._engine.executor._check(
                    self._engine.executor._decode(
                        C.byref(c),
                        native.engine._layers,
                        c.layers,
                        _tensor(self._edge.embed),
                        _tensor(self._edge.final_norm),
                        _tensor(self._edge.lm_head),
                        vocab,
                        ids.ctypes.data,
                        len(ids),
                        out.ctypes.data,
                        out.size,
                        keys.ctypes.data,
                        values.ctypes.data,
                        keys.size,
                        C.byref(pos),
                        limit,
                    )
                )
                _cancel(cancelled)
                native._keys, native._values = keys, values
                native._position.value = pos.value
                return out
            finally:
                session._active = False

    def reset(self):
        with self._engine._lock, self._edge._lock, self._session._lock:
            self._check()
            self._session.reset()

    def snapshot_metadata(self):
        with self._engine._lock, self._edge._lock, self._session._lock:
            self._check()
            return dict(
                format="openagent.native-olmoe-decoder.v1",
                edge_execution_identity=self._edge.execution_identity,
                range_metadata=self._session.snapshot_metadata(),
            )

    def snapshot_state(self):
        with self._engine._lock, self._edge._lock, self._session._lock:
            self._check()
            return dict(
                format="openagent.native-olmoe-decoder.v1",
                edge_execution_identity=self._edge.execution_identity,
                range_state=self._session.snapshot_state(),
            )

    def restore_state(self, state):
        with self._engine._lock, self._edge._lock, self._session._lock:
            self._check()
            if type(state) is not dict or set(state) != {
                "format",
                "edge_execution_identity",
                "range_state",
            }:
                raise ValueError("invalid native decoder snapshot fields")
            if (
                type(state["format"]) is not str
                or state["format"] != "openagent.native-olmoe-decoder.v1"
            ):
                raise ValueError("native decoder snapshot format mismatch")
            if (
                type(state["edge_execution_identity"]) is not str
                or state["edge_execution_identity"] != self._edge.execution_identity
            ):
                raise ValueError(
                    "native decoder snapshot edge_execution_identity mismatch"
                )
            self._session.restore_state(state["range_state"])

    def close(self):
        with self._engine._lock, self._edge._lock, self._session._lock:
            if not self._closed:
                self._session.close()
                self._edge._decoder_sessions.discard(self)
                self._closed = True

    def __enter__(self):
        self._check()
        return self

    def __exit__(self, *exc):
        self.close()
