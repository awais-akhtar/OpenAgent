"""Independent OLMoE checkpoint contract for OpenAgent's sparse runtime."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
from itertools import islice
import json
from ...engine_checks import canonical_json_bytes
import math
import os
from pathlib import Path
from typing import Any, Callable

import numpy as np

from openagent.infrastructure.util.numbers import validate_u64_seed
from ...experts.expert_packing import (
    ExpertLayerBinding,
    ExpertTensorBinding,
    pack_safetensors_directory_int8,
    _read_float_matrix,
    _scan_directory,
)
from ...recovery.session_recovery import _file_stat_stamp
from ...experts.expert_runtime import SparseExpertManifest, SparseExpertRuntime


@dataclass(frozen=True)
class OlmoeConfig:
    hidden_size: int
    intermediate_size: int
    num_hidden_layers: int
    num_attention_heads: int
    num_key_value_heads: int
    num_experts: int
    num_experts_per_tok: int
    vocab_size: int
    max_position_embeddings: int
    rms_norm_eps: float
    rope_theta: float
    norm_topk_prob: bool
    eos_token_id: int

    @classmethod
    def read(cls, model_directory: str | Path) -> "OlmoeConfig":
        path = Path(model_directory).resolve(strict=True) / "config.json"
        try:
            raw = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, UnicodeError, json.JSONDecodeError) as exc:
            raise ValueError(f"cannot read OLMoE config: {exc}") from exc
        if not isinstance(raw, dict) or raw.get("model_type") != "olmoe":
            raise ValueError("checkpoint is not an OLMoE model")
        if type(raw.get("norm_topk_prob", False)) is not bool:
            raise ValueError("norm_topk_prob must be a boolean")
        config = cls(
            hidden_size=_positive_int(raw, "hidden_size"),
            intermediate_size=_positive_int(raw, "intermediate_size"),
            num_hidden_layers=_positive_int(raw, "num_hidden_layers"),
            num_attention_heads=_positive_int(raw, "num_attention_heads"),
            num_key_value_heads=_positive_int(raw, "num_key_value_heads"),
            num_experts=_positive_int(raw, "num_experts"),
            num_experts_per_tok=_positive_int(raw, "num_experts_per_tok"),
            vocab_size=_positive_int(raw, "vocab_size"),
            max_position_embeddings=_positive_int(raw, "max_position_embeddings"),
            rms_norm_eps=_positive_float(raw, "rms_norm_eps"),
            rope_theta=_rope_theta(raw),
            norm_topk_prob=bool(raw.get("norm_topk_prob", False)),
            eos_token_id=_nonnegative_int(raw, "eos_token_id", default=50279),
        )
        if config.hidden_size % config.num_attention_heads:
            raise ValueError("hidden_size must be divisible by num_attention_heads")
        if config.num_attention_heads % config.num_key_value_heads:
            raise ValueError("attention heads must be divisible by key/value heads")
        if config.num_experts_per_tok > config.num_experts:
            raise ValueError("num_experts_per_tok exceeds num_experts")
        if (config.hidden_size // config.num_attention_heads) % 2:
            raise ValueError("RoPE requires an even attention head dimension")
        if config.eos_token_id >= config.vocab_size:
            raise ValueError("eos_token_id must be inside the vocabulary")
        # Bind a geometrically valid family config to the concrete decoder
        # class. Keep schema/geometry diagnostics useful for malformed config
        # documents while still failing closed before any checkpoint tensors
        # or native libraries are admitted.
        architectures = raw.get("architectures")
        if (
            type(architectures) is not list
            or len(architectures) != 1
            or architectures[0] != "OlmoeForCausalLM"
        ):
            raise ValueError(
                "OLMoE route requires the exact OlmoeForCausalLM architecture declaration"
            )
        return config

    def expert_bindings(self) -> tuple[ExpertLayerBinding, ...]:
        return tuple(
            ExpertLayerBinding(
                id=f"model.layers.{layer}",
                hidden_size=self.hidden_size,
                intermediate_size=self.intermediate_size,
                experts_used=self.num_experts_per_tok,
                experts=tuple(
                    ExpertTensorBinding(
                        id=str(expert),
                        gate=f"model.layers.{layer}.mlp.experts.{expert}.gate_proj.weight",
                        up=f"model.layers.{layer}.mlp.experts.{expert}.up_proj.weight",
                        down=f"model.layers.{layer}.mlp.experts.{expert}.down_proj.weight",
                    )
                    for expert in range(self.num_experts)
                ),
            )
            for layer in range(self.num_hidden_layers)
        )


def pack_olmoe_experts(
    model_directory: str | Path,
    destination: str | Path,
    *,
    model_id: str = "allenai/OLMoE-1B-7B-0125-Instruct",
    progress: Callable[[int, int, str, str], None] | None = None,
    storage_destinations: dict[str, str | Path] | None = None,
    dtype: str = "int8-row",
    lattice_contract=None,
    iq3_grid=None,
    max_conversion_bytes: int = 1024 * 1024 * 1024,
) -> SparseExpertManifest:
    root = Path(model_directory).resolve(strict=True)
    config = OlmoeConfig.read(root)
    fingerprint = olmoe_metadata_fingerprint(root)
    return pack_safetensors_directory_int8(
        root,
        destination,
        model_id=model_id,
        architecture="olmoe",
        fingerprint=fingerprint,
        layers=config.expert_bindings(),
        progress=progress,
        storage_destinations=storage_destinations,
        dtype=dtype,
        lattice_contract=lattice_contract,
        iq3_grid=iq3_grid,
        max_conversion_bytes=max_conversion_bytes,
    )


def olmoe_metadata_fingerprint(model_directory: str | Path) -> str:
    """Bind generated artifacts to config, index and exact shard sizes."""
    root = Path(model_directory).resolve(strict=True)
    digest = hashlib.sha256()
    for name in ("config.json", "model.safetensors.index.json"):
        path = root / name
        if path.is_file():
            digest.update(name.encode("utf-8"))
            digest.update(path.read_bytes())
    shards = sorted(root.glob("*.safetensors"))
    if not shards:
        raise ValueError("OLMoE checkpoint has no SafeTensors shards")
    for shard in shards:
        digest.update(shard.name.encode("utf-8"))
        digest.update(shard.stat().st_size.to_bytes(8, "little"))
    return "sha256:" + digest.hexdigest()


def dense_execution_fingerprint(tensors) -> str:
    """Hash loaded dense values without duplicating contiguous FP32 buffers."""
    digest = hashlib.sha256()
    for name, value in tensors:
        encoded = canonical_json_bytes(
            [name, list(value.shape)], sort_keys=False, allow_nan=True
        )
        digest.update(len(encoded).to_bytes(8, "little"))
        digest.update(encoded)
        digest.update(memoryview(np.ascontiguousarray(value, dtype="<f4")).cast("B"))
    return digest.hexdigest()


def validate_olmoe_tensors(config: OlmoeConfig, tensors: dict) -> None:
    """Check the complete tensor contract without loading weight payloads."""
    hidden = config.hidden_size
    kv_width = config.num_key_value_heads * (hidden // config.num_attention_heads)
    expected = {
        "model.embed_tokens.weight": (config.vocab_size, hidden),
        "lm_head.weight": (config.vocab_size, hidden),
        "model.norm.weight": (hidden,),
    }
    for index in range(config.num_hidden_layers):
        prefix = f"model.layers.{index}."
        for suffix, shape in {
            "input_layernorm.weight": (hidden,),
            "post_attention_layernorm.weight": (hidden,),
            "self_attn.q_proj.weight": (hidden, hidden),
            "self_attn.k_proj.weight": (kv_width, hidden),
            "self_attn.v_proj.weight": (kv_width, hidden),
            "self_attn.o_proj.weight": (hidden, hidden),
            "self_attn.q_norm.weight": (hidden,),
            "self_attn.k_norm.weight": (kv_width,),
            "mlp.gate.weight": (config.num_experts, hidden),
        }.items():
            expected[prefix + suffix] = shape
        for expert in range(config.num_experts):
            base = prefix + f"mlp.experts.{expert}."
            expected[base + "gate_proj.weight"] = (config.intermediate_size, hidden)
            expected[base + "up_proj.weight"] = (config.intermediate_size, hidden)
            expected[base + "down_proj.weight"] = (hidden, config.intermediate_size)
    if set(tensors) != set(expected):
        missing = sorted(set(expected) - set(tensors))
        extra = sorted(set(tensors) - set(expected))
        raise ValueError(
            f"OLMoE tensor names differ: missing={missing}, unexpected={extra}"
        )
    for name, shape in expected.items():
        metadata = tensors[name][1]
        if tuple(metadata["shape"]) != shape:
            raise ValueError(f"OLMoE tensor {name} shape differs: expected {shape}")
        if metadata["dtype"] not in {"F32", "F16", "BF16"}:
            raise ValueError(f"OLMoE tensor {name} has unsupported dtype")


def _source_float32(raw: bytes, dtype: str) -> np.ndarray:
    if dtype == "BF16":
        words = np.frombuffer(raw, dtype="<u2")
        return (words.astype(np.uint32) << np.uint32(16)).view("<f4")
    return np.frombuffer(raw, dtype="<f2" if dtype == "F16" else "<f4").astype(
        np.float32
    )


class _MappedDenseTensor:
    """Read-only source mapping with bounded materialization for dense vectors/matrices."""

    _chunk_elements = 4 * 1024 * 1024

    def __init__(self, index, name, shape):
        path, metadata, data_base = index[name]
        if path.is_symlink():
            raise ValueError(
                f"mapped checkpoint tensor {name} cannot use a symlink shard"
            )
        self.path = path
        self.metadata = metadata
        self.data_base = data_base
        self.name = name
        self.shape = tuple(shape)
        self.dtype = metadata["dtype"]
        self._stamp = metadata.get("_source_stamp")
        self._mapping_dtype = {"F32": "<f4", "F16": "<f2", "BF16": "<u2"}[self.dtype]
        start, end = metadata["data_offsets"]
        itemsize = {"F32": 4, "F16": 2, "BF16": 2}[self.dtype]
        if end - start != math.prod(self.shape) * itemsize:
            raise ValueError(f"mapped tensor {name} has an invalid byte extent")
        self._array = np.memmap(
            path,
            mode="r",
            dtype=self._mapping_dtype,
            offset=data_base + start,
            shape=self.shape,
            order="C",
        )
        self.mapped_bytes = end - start

    def _check_identity(self):
        if (
            self.path.is_symlink()
            or self._stamp is None
            or _file_stat_stamp(self.path.stat()) != self._stamp
        ):
            raise ValueError(
                f"checkpoint shard changed during mapped read: {self.name}"
            )

    def _to_float32(self, value):
        if self.dtype == "BF16":
            words = np.asarray(value, dtype=np.uint16)
            result = (words.astype(np.uint32) << np.uint32(16)).view("<f4")
        else:
            result = np.asarray(value, dtype=np.float32)
        if not np.isfinite(result).all():
            raise ValueError(f"tensor {self.name} must contain only finite weights")
        return result

    def rows(self, ids, *, cancelled=None):
        if ids.size and (int(ids.min()) < 0 or int(ids.max()) >= self.shape[0]):
            raise ValueError(f"token id outside the {self.name} row range")
        self._check_identity()
        result = np.empty((*ids.shape, self.shape[1]), dtype=np.float32)
        target = result.reshape(-1, self.shape[1])
        try:
            for index, token in enumerate(ids.reshape(-1)):
                if cancelled is not None and cancelled():
                    raise InterruptedError("OLMoE generation was cancelled")
                target[index] = self._to_float32(self._array[int(token)])
        finally:
            self._check_identity()
        return result

    def project(self, vector, *, cancelled=None):
        self._check_identity()
        result = np.empty((self.shape[0], *vector.shape[1:]), dtype=np.float32)
        rows_per_chunk = max(1, self._chunk_elements // self.shape[1])
        try:
            for start in range(0, self.shape[0], rows_per_chunk):
                if cancelled is not None and cancelled():
                    raise InterruptedError("OLMoE generation was cancelled")
                end = min(self.shape[0], start + rows_per_chunk)
                matrix = self._to_float32(self._array[start:end])
                result[start:end] = matrix @ vector
                del matrix
        finally:
            self._check_identity()
        return result

    def close(self):
        mapping = getattr(self._array, "_mmap", None)
        if mapping is not None and not mapping.closed:
            mapping.close()


class OlmoeModel:
    """Complete NumPy OLMoE decoder using OpenAgent's streamed expert tier.

    Resident mode keeps dense tensors in FP32. File-backed mode maps the
    embedding/output payloads and streams one dense layer at a time. Routed
    experts use the exact admitted persisted format through the selected CPU
    kernel. Both modes keep activations and KV state in RAM.
    """

    # Working-memory admission for decoding one dense source matrix
    # (``_read_float_matrix`` charges 12 bytes per element).  Callers loading
    # large vocabularies pass an explicit ``max_matrix_decode_bytes``.
    _matrix_decode_bytes = 1024 * 1024 * 1024
    _file_layer_resident_limit = 1024 * 1024 * 1024
    _file_read_chunk_bytes = 16 * 1024 * 1024
    _file_context_limit = 8192
    _file_kv_limit_bytes = 2 * 1024 * 1024 * 1024
    _file_attention_copy_limit_bytes = 512 * 1024 * 1024
    _file_logits_limit_bytes = 256 * 1024 * 1024
    _file_forward_tokens = 32

    def __init__(
        self,
        model_directory: str | Path,
        manifest: SparseExpertManifest | str | Path,
        *,
        expert_cache_bytes: int,
        context_tokens: int | None = None,
        io_mode: str = "direct",
        storage_roots: dict[str, str | Path] | None = None,
        prefetch_workers: int = 2,
        prefetch_depth: int = 8,
        kernels=None,
        preferred_kernel: str | None = None,
        max_matrix_decode_bytes: int | None = None,
        weight_storage: str = "file-backed",
    ) -> None:
        if type(weight_storage) is not str or weight_storage != "file-backed":
            raise ValueError("OLMoE serving requires file-backed weights")
        self.weight_storage = weight_storage
        self.root = Path(model_directory).resolve(strict=True)
        from ...residency.nvme_storage import require_nvme_path

        require_nvme_path(self.root)
        if max_matrix_decode_bytes is not None:
            if type(max_matrix_decode_bytes) is not int or max_matrix_decode_bytes <= 0:
                raise ValueError("max_matrix_decode_bytes must be a positive integer")
            self._matrix_decode_bytes = max_matrix_decode_bytes
        self.config = OlmoeConfig.read(self.root)
        self.manifest = (
            SparseExpertManifest.read(manifest)
            if isinstance(manifest, (str, Path))
            else manifest
        )
        if self.manifest.architecture != "olmoe":
            raise ValueError("expert manifest is not for OLMoE")
        expected_fingerprint = olmoe_metadata_fingerprint(self.root)
        if self.manifest.fingerprint != expected_fingerprint:
            raise ValueError(
                "expert manifest does not match the configured OLMoE checkpoint"
            )
        if len(self.manifest.layers) != self.config.num_hidden_layers:
            raise ValueError("expert manifest layer count does not match OLMoE config")
        for index, layer in enumerate(self.manifest.layers):
            if (
                layer.id != f"model.layers.{index}"
                or layer.hidden_size != self.config.hidden_size
                or layer.intermediate_size != self.config.intermediate_size
                or layer.experts_used != self.config.num_experts_per_tok
                or set(layer.regions)
                != {str(i) for i in range(self.config.num_experts)}
                or layer.dtype
                not in {
                    "float32",
                    "int8-row",
                    "int2-row",
                    "int3-grouped-g64",
                    "int4-row",
                    "int4-grouped-g64",
                    "mxfp4-e2m1-g32-ue8m0",
                    "q8_0",
                    "q8_1",
                    "q4_0",
                    "q4_1",
                    "q5_0",
                    "q5_1",
                    "fp8-e4m3-b128-f32",
                }
            ):
                raise ValueError(
                    f"expert manifest layer {index} does not match OLMoE config"
                )
            if any(not region.sha256 for region in layer.regions.values()):
                raise ValueError("OLMoE expert regions require SHA-256 content hashes")
        # This independently callable decoder also backs the production
        # model_gateway direct provider; the native CLI's planner is not its
        # admission boundary. Bind every selected manifest format to the
        # complete dense tensor header inventory before reading any weights.
        from ...source_scope import require_checkpoint_inventory_admission

        for persisted_format in sorted({layer.dtype for layer in self.manifest.layers}):
            require_checkpoint_inventory_admission(
                self.root,
                family="olmoe",
                model_type="olmoe",
                backend="native",
                arithmetic="fp32",
                persisted_format=persisted_format,
            )
        self.context_tokens = (
            self.config.max_position_embeddings
            if context_tokens is None
            else context_tokens
        )
        if (
            type(self.context_tokens) is not int
            or self.context_tokens <= 0
            or self.context_tokens > self.config.max_position_embeddings
        ):
            raise ValueError("context_tokens exceeds the checkpoint limit")
        if self.weight_storage == "file-backed":
            if self.context_tokens > self._file_context_limit:
                raise ValueError("file-backed OLMoE context exceeds its RAM admission")
            head_dim = self.config.hidden_size // self.config.num_attention_heads
            kv_bytes = (
                2
                * self.config.num_hidden_layers
                * self.config.num_key_value_heads
                * self.context_tokens
                * head_dim
                * np.dtype(np.float32).itemsize
            )
            if kv_bytes > self._file_kv_limit_bytes:
                raise MemoryError("file-backed OLMoE KV cache exceeds RAM admission")
            attention_copy_bytes = (
                2
                * self.config.num_attention_heads
                * self.context_tokens
                * head_dim
                * np.dtype(np.float32).itemsize
            )
            if attention_copy_bytes > self._file_attention_copy_limit_bytes:
                raise MemoryError(
                    "file-backed OLMoE attention working set exceeds RAM admission"
                )
            if (
                self.config.vocab_size * np.dtype(np.float32).itemsize
                > self._file_logits_limit_bytes
            ):
                raise MemoryError(
                    "file-backed OLMoE output logits exceed RAM admission"
                )
        self._index = _scan_directory(self.root)
        validate_olmoe_tensors(self.config, self._index)
        if self.weight_storage == "file-backed":
            for layer_index in range(self.config.num_hidden_layers):
                self._file_layer_resident_bytes(layer_index)
        # Everything below opens mappings or worker owners: release them if any
        # later step fails, instead of leaving the shard locked until GC.
        try:
            embed_shape = (self.config.vocab_size, self.config.hidden_size)
            if self.weight_storage == "file-backed":
                self.embed = _MappedDenseTensor(
                    self._index, "model.embed_tokens.weight", embed_shape
                )
                self.lm_head = _MappedDenseTensor(
                    self._index, "lm_head.weight", embed_shape
                )
            else:
                self.embed = self._tensor("model.embed_tokens.weight", embed_shape)
                self.lm_head = self._tensor("lm_head.weight", embed_shape)
            self.final_norm = self._tensor(
                "model.norm.weight", (self.config.hidden_size,)
            )
            self.layers = (
                [
                    self._load_layer(index)
                    for index in range(self.config.num_hidden_layers)
                ]
                if self.weight_storage == "resident"
                else None
            )
            from ...experts.expert_store import DEFAULT_EXPERT_KERNELS

            registry = kernels or DEFAULT_EXPERT_KERNELS
            identity = [
                {
                    "id": layer.id,
                    "dtype": layer.dtype,
                    "hidden": layer.hidden_size,
                    "intermediate": layer.intermediate_size,
                    "experts": {
                        key: {"sha256": region.sha256, "size": region.size}
                        for key, region in layer.regions.items()
                    },
                    "backend": registry.resolve(
                        dtype=layer.dtype,
                        preferred=preferred_kernel,
                        allow_fallback=preferred_kernel is None,
                    )
                    .info()
                    .name,
                }
                for layer in self.manifest.layers
            ]
            if self.weight_storage == "file-backed":
                dense_identity = self._file_backed_dense_fingerprint()
            else:
                dense = [
                    ("embeddings", self.embed),
                    ("lm_head", self.lm_head),
                    ("final_norm", self.final_norm),
                ]
                dense.extend(
                    (f"layer.{index}.{key}", value)
                    for index, layer in enumerate(self.layers)
                    for key, value in sorted(layer.items())
                )
                dense_identity = dense_execution_fingerprint(dense)
            self._state_identity = hashlib.sha256(
                canonical_json_bytes(
                    {
                        "experts": identity,
                        "dense": dense_identity,
                        "weight_storage": self.weight_storage,
                    },
                    allow_nan=True,
                    compact=False,
                )
            ).hexdigest()
            head_dim = self.config.hidden_size // self.config.num_attention_heads
            self._k = [
                np.zeros(
                    (self.config.num_key_value_heads, self.context_tokens, head_dim),
                    dtype=np.float32,
                )
                for _ in range(self.config.num_hidden_layers)
            ]
            self._v = [np.zeros_like(value) for value in self._k]
            self.position = 0
            self._active_layer_bytes = 0
            self._tokenizer = None
            self._closed = False
            # Validate identity and allocate KV before opening stores and worker threads.
            self.experts = SparseExpertRuntime(
                self.root,
                self.manifest,
                capacity_bytes=expert_cache_bytes,
                io_mode=io_mode,
                storage_roots=storage_roots,
                prefetch_workers=prefetch_workers,
                prefetch_depth=prefetch_depth,
                kernels=kernels,
                preferred_kernel=preferred_kernel,
                allow_kernel_fallback=preferred_kernel is None,
            )
        except BaseException as primary:
            for failure in self._close_owners():
                try:
                    primary.add_note(
                        "OLMoE construction cleanup failed: " + str(failure)[:240]
                    )
                except BaseException:
                    pass
            raise

    def _file_backed_dense_fingerprint(self) -> str:
        digest = hashlib.sha256()
        chunk_bytes = 4 * 1024 * 1024
        for name in sorted(
            value for value in self._index if ".mlp.experts." not in value
        ):
            path, metadata, data_base = self._index[name]
            if path.is_symlink():
                raise ValueError(
                    "dense checkpoint identity cannot traverse a symlink shard"
                )
            stamp = metadata.get("_source_stamp")
            encoded = canonical_json_bytes(
                [name, metadata.get("dtype"), metadata.get("shape")],
                sort_keys=False,
                allow_nan=True,
            )
            digest.update(len(encoded).to_bytes(8, "little"))
            digest.update(encoded)
            start, end = metadata["data_offsets"]
            with path.open("rb", buffering=0) as source:
                if (
                    stamp is None
                    or _file_stat_stamp(os.fstat(source.fileno())) != stamp
                ):
                    raise ValueError(
                        "checkpoint shard changed before dense weight identity capture"
                    )
                source.seek(data_base + start)
                remaining = end - start
                while remaining:
                    raw = source.read(min(chunk_bytes, remaining))
                    if not raw:
                        raise OSError(
                            f"dense checkpoint tensor {name} ended during identity capture"
                        )
                    values = _source_float32(raw, metadata["dtype"])
                    if not np.isfinite(values).all():
                        raise ValueError(
                            f"tensor {name} must contain only finite weights"
                        )
                    digest.update(raw)
                    remaining -= len(raw)
                if (
                    _file_stat_stamp(os.fstat(source.fileno())) != stamp
                    or _file_stat_stamp(path.stat()) != stamp
                ):
                    raise ValueError(
                        "checkpoint shard changed during dense weight identity capture"
                    )
        return digest.hexdigest()

    def _tensor(
        self, name: str, shape: tuple[int, ...], *, cancelled=None
    ) -> np.ndarray:
        # Borrowed by NativeOlmoeEdge/OlmoeSegmentEngine, which are not subclasses.
        if getattr(self, "weight_storage", "resident") == "file-backed":
            value = self._read_float_matrix_streaming(name, shape, cancelled=cancelled)
        else:
            value = _read_float_matrix(
                self._index,
                name,
                max_bytes=getattr(
                    self, "_matrix_decode_bytes", OlmoeModel._matrix_decode_bytes
                ),
            )
        if value.shape != shape:
            raise ValueError(f"tensor {name} has shape {value.shape}; expected {shape}")
        flat = value.reshape(-1)
        for offset in range(0, flat.size, 65536):
            if not np.isfinite(flat[offset : offset + 65536]).all():
                raise ValueError(f"tensor {name} must contain only finite weights")
        return np.ascontiguousarray(value, dtype=np.float32)

    def _read_float_matrix_streaming(self, name, expected_shape, *, cancelled=None):
        path, metadata, data_base = self._index[name]
        if path.is_symlink():
            raise ValueError("file-backed layer shard cannot be a symlink")
        dtype = metadata["dtype"]
        shape = tuple(metadata["shape"])
        start, end = metadata["data_offsets"]
        itemsize = {"F32": 4, "F16": 2, "BF16": 2}.get(dtype)
        if (
            itemsize is None
            or shape != tuple(expected_shape)
            or end - start != math.prod(shape) * itemsize
        ):
            raise ValueError(f"tensor {name} has invalid file-backed metadata")
        elements = math.prod(shape)
        if elements * 12 > self._matrix_decode_bytes:
            raise MemoryError(
                f"source matrix {name} exceeds file-backed decode admission"
            )
        stamp = metadata.get("_source_stamp")
        result = np.empty(elements, dtype=np.float32)
        chunk_elements = max(1, self._file_read_chunk_bytes // itemsize)
        with path.open("rb", buffering=0) as source:
            if stamp is None or _file_stat_stamp(os.fstat(source.fileno())) != stamp:
                raise ValueError(
                    "checkpoint shard changed before file-backed layer read"
                )
            source.seek(data_base + start)
            offset = 0
            while offset < elements:
                if cancelled is not None and cancelled():
                    raise InterruptedError("OLMoE generation was cancelled")
                count = min(chunk_elements, elements - offset)
                raw = source.read(count * itemsize)
                if len(raw) != count * itemsize:
                    raise OSError(f"source matrix {name} ended during file-backed read")
                result[offset : offset + count] = _source_float32(raw, dtype)
                if not np.isfinite(result[offset : offset + count]).all():
                    raise ValueError(f"tensor {name} must contain only finite weights")
                offset += count
            if (
                _file_stat_stamp(os.fstat(source.fileno())) != stamp
                or _file_stat_stamp(path.stat()) != stamp
            ):
                raise ValueError(
                    "checkpoint shard changed during file-backed layer read"
                )
        return result.reshape(shape)

    def _load_layer(self, index: int, *, cancelled=None) -> dict[str, np.ndarray]:
        prefix = f"model.layers.{index}."
        hidden = self.config.hidden_size
        kv_width = self.config.num_key_value_heads * (
            hidden // self.config.num_attention_heads
        )
        specs = (
            ("input_norm", "input_layernorm.weight", (hidden,)),
            ("post_norm", "post_attention_layernorm.weight", (hidden,)),
            ("q", "self_attn.q_proj.weight", (hidden, hidden)),
            ("k", "self_attn.k_proj.weight", (kv_width, hidden)),
            ("v", "self_attn.v_proj.weight", (kv_width, hidden)),
            ("o", "self_attn.o_proj.weight", (hidden, hidden)),
            ("q_norm", "self_attn.q_norm.weight", (hidden,)),
            ("k_norm", "self_attn.k_norm.weight", (kv_width,)),
            ("router", "mlp.gate.weight", (self.config.num_experts, hidden)),
        )
        result = {}
        try:
            for key, name, shape in specs:
                if cancelled is not None and cancelled():
                    raise InterruptedError("OLMoE generation was cancelled")
                if getattr(self, "weight_storage", "resident") == "file-backed":
                    self._active_layer_bytes = (
                        sum(value.nbytes for value in result.values())
                        + math.prod(shape) * np.dtype(np.float32).itemsize
                    )
                result[key] = self._tensor(prefix + name, shape, cancelled=cancelled)
                if getattr(self, "weight_storage", "resident") == "file-backed":
                    self._active_layer_bytes = sum(
                        value.nbytes for value in result.values()
                    )
            return result
        except BaseException:
            result.clear()
            if getattr(self, "weight_storage", "resident") == "file-backed":
                self._active_layer_bytes = 0
            raise

    def reset(self) -> None:
        self.position = 0
        for key, value in zip(self._k, self._v):
            key.fill(0)
            value.fill(0)

    def _file_layer_resident_bytes(self, index: int) -> int:
        prefix = f"model.layers.{index}."
        total = 0
        largest = 0
        for name, (_, metadata, _) in self._index.items():
            if name.startswith(prefix) and ".mlp.experts." not in name:
                size = math.prod(metadata["shape"]) * 4
                total += size
                largest = max(largest, size)
        # Include a bounded raw conversion chunk while the completed FP32 layer
        # remains resident. The whole layer is released before loading the next.
        peak = total + min(self._file_read_chunk_bytes, largest)
        if peak > self._file_layer_resident_limit:
            raise MemoryError("OLMoE file-backed active layer exceeds RAM admission")
        return total

    def forward(self, token_ids, *, cancelled=None) -> np.ndarray:
        if self._closed:
            raise RuntimeError("OLMoE model is closed")
        if cancelled is not None and not callable(cancelled):
            raise ValueError("OLMoE cancellation must be callable")
        if cancelled is not None and cancelled():
            raise InterruptedError("OLMoE generation was cancelled")
        ids = np.asarray(token_ids, dtype=np.int64)
        if ids.ndim != 1 or not ids.size:
            raise ValueError("token_ids must be a non-empty vector")
        if np.any(ids < 0) or np.any(ids >= self.config.vocab_size):
            raise ValueError("token id is outside the OLMoE vocabulary")
        if self.position + ids.size > self.context_tokens:
            raise ValueError("OLMoE context capacity exceeded")
        if (
            self.weight_storage == "file-backed"
            and ids.size > self._file_forward_tokens
        ):
            raise ValueError(
                "file-backed OLMoE forward chunk exceeds its RAM admission"
            )
        x = (
            self.embed.rows(ids, cancelled=cancelled)
            if self.weight_storage == "file-backed"
            else self.embed[ids].copy()
        )
        start = self.position
        for layer_index in range(self.config.num_hidden_layers):
            if cancelled is not None and cancelled():
                raise InterruptedError("OLMoE generation was cancelled")
            layer = None
            try:
                if self.weight_storage == "file-backed":
                    self._file_layer_resident_bytes(layer_index)
                    layer = self._load_layer(layer_index, cancelled=cancelled)
                else:
                    layer = self.layers[layer_index]
                normalized = _rms_norm(x, layer["input_norm"], self.config.rms_norm_eps)
                x += self._attention(layer_index, layer, normalized, start)
                normalized = _rms_norm(x, layer["post_norm"], self.config.rms_norm_eps)
                probabilities = _softmax(normalized @ layer["router"].T)
                order = np.argsort(-probabilities, axis=1, kind="stable")[
                    :, : self.config.num_experts_per_tok
                ]
                weights = np.take_along_axis(probabilities, order, axis=1)
                if self.config.norm_topk_prob:
                    weights /= np.sum(weights, axis=1, keepdims=True)
                routes = [
                    [
                        (str(expert), float(weight))
                        for expert, weight in zip(row_ids, row_weights)
                    ]
                    for row_ids, row_weights in zip(order, weights)
                ]
                if cancelled is not None and cancelled():
                    raise InterruptedError("OLMoE generation was cancelled")
                x += self.experts.execute_batch(
                    f"model.layers.{layer_index}", normalized, routes
                )
            finally:
                if self.weight_storage == "file-backed":
                    if layer is not None:
                        layer.clear()
                    self._active_layer_bytes = 0
        if cancelled is not None and cancelled():
            raise InterruptedError("OLMoE generation was cancelled")
        final = _rms_norm(x[-1:], self.final_norm, self.config.rms_norm_eps)[0]
        if self.weight_storage == "file-backed":
            logits = self.lm_head.project(final, cancelled=cancelled)
        else:
            logits = self.lm_head @ final
        self.position += ids.size
        return logits

    def _forward_prompt(self, token_ids, *, cancelled=None):
        ids = np.asarray(token_ids, dtype=np.int64)
        if self.weight_storage == "resident" or ids.size <= self._file_forward_tokens:
            return self.forward(ids, cancelled=cancelled)
        logits = None
        for start in range(0, ids.size, self._file_forward_tokens):
            if cancelled is not None and cancelled():
                raise InterruptedError("OLMoE generation was cancelled")
            end = min(ids.size, start + self._file_forward_tokens)
            logits = self.forward(ids[start:end], cancelled=cancelled)
        return logits

    def _attention(
        self, layer_index: int, layer: dict[str, np.ndarray], x: np.ndarray, start: int
    ) -> np.ndarray:
        config = self.config
        sequence = x.shape[0]
        head_dim = config.hidden_size // config.num_attention_heads
        q = _rms_norm(x @ layer["q"].T, layer["q_norm"], config.rms_norm_eps)
        k = _rms_norm(x @ layer["k"].T, layer["k_norm"], config.rms_norm_eps)
        v = x @ layer["v"].T
        q = q.reshape(sequence, config.num_attention_heads, head_dim)
        k = k.reshape(sequence, config.num_key_value_heads, head_dim)
        v = v.reshape(sequence, config.num_key_value_heads, head_dim)
        positions = np.arange(start, start + sequence, dtype=np.float32)
        q = _rope(q, positions, config.rope_theta)
        k = _rope(k, positions, config.rope_theta)
        self._k[layer_index][:, start : start + sequence] = np.transpose(k, (1, 0, 2))
        self._v[layer_index][:, start : start + sequence] = np.transpose(v, (1, 0, 2))
        groups = config.num_attention_heads // config.num_key_value_heads
        keys = np.repeat(self._k[layer_index][:, : start + sequence], groups, axis=0)
        values = np.repeat(self._v[layer_index][:, : start + sequence], groups, axis=0)
        context = np.empty_like(q)
        scale = np.float32(1.0 / np.sqrt(head_dim))
        for row in range(sequence):
            available = start + row + 1
            queries = q[row]
            scores = np.einsum("hd,htd->ht", queries, keys[:, :available]) * scale
            attention = _softmax(scores)
            context[row] = np.einsum("ht,htd->hd", attention, values[:, :available])
        return context.reshape(sequence, config.hidden_size) @ layer["o"].T

    def generate(
        self,
        prompt: str,
        *,
        max_tokens: int = 64,
        temperature: float = 0.0,
        cancelled=None,
        seed: int | None = None,
        top_p: float = 1.0,
        top_k: int = 0,
    ) -> str:
        if type(max_tokens) is not int or max_tokens <= 0:
            raise ValueError("max_tokens must be a positive integer")
        ids = self.encode(prompt)
        generated = self.generate_ids(
            ids,
            max_tokens=max_tokens,
            temperature=temperature,
            cancelled=cancelled,
            seed=seed,
            top_p=top_p,
            top_k=top_k,
        )
        return self.decode(generated)

    def encode(self, text: str) -> list[int]:
        if not isinstance(text, str) or not text:
            raise ValueError("text must be a non-empty string")
        return list(self._get_tokenizer().encode(text).ids)

    def decode(self, token_ids) -> str:
        from .olmoe_batch import _token_vector

        ids = [int(value) for value in _token_vector(token_ids, allow_empty=True)]
        if any(value < 0 or value >= self.config.vocab_size for value in ids):
            raise ValueError("token id is outside the OLMoE vocabulary")
        return self._get_tokenizer().decode(ids)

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
        """Generate token IDs directly for deterministic checks and integrations."""
        if type(max_tokens) is not int or max_tokens <= 0:
            raise ValueError("max_tokens must be a positive integer")
        if (
            isinstance(temperature, bool)
            or not isinstance(temperature, (int, float))
            or not math.isfinite(temperature)
            or temperature < 0
        ):
            raise ValueError("temperature must be a finite nonnegative number")
        validate_u64_seed(seed)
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
        """Yield verified target-model tokens while retaining incremental KV state."""
        if type(max_tokens) is not int or max_tokens <= 0:
            raise ValueError("max_tokens must be a positive integer")
        if (
            isinstance(temperature, bool)
            or not isinstance(temperature, (int, float))
            or not math.isfinite(temperature)
            or temperature < 0
        ):
            raise ValueError("temperature must be a finite nonnegative number")
        validate_u64_seed(seed)
        _validate_sampling_controls(
            temperature=temperature,
            top_p=top_p,
            top_k=top_k,
            vocabulary_size=self.config.vocab_size,
        )
        from .olmoe_batch import _token_vector

        ids = np.asarray(_token_vector(prompt_ids), dtype=np.int64)
        if ids.ndim != 1 or not ids.size:
            raise ValueError("prompt_ids must be a non-empty vector")
        if np.any(ids < 0) or np.any(ids >= self.config.vocab_size):
            raise ValueError("prompt token ID is outside the OLMoE vocabulary")
        if (
            ids.size > self.context_tokens
            or max_tokens > self.context_tokens - ids.size
        ):
            raise ValueError(
                "prompt and requested output exceed the OLMoE context capacity"
            )
        stops = self._validated_stop_token_ids(stop_token_ids)
        self.reset()
        completed = False
        try:
            if cancelled is not None and cancelled():
                raise InterruptedError("OLMoE generation was cancelled")
            yield from self.continue_id_stream(
                ids,
                max_tokens=max_tokens,
                temperature=temperature,
                cancelled=cancelled,
                stop_token_ids=stops,
                seed=seed,
                top_p=top_p,
                top_k=top_k,
            )
            completed = True
        finally:
            # Cancellation, downstream close, or an inference failure must not
            # leave a partial request's KV state available to the next caller.
            if not completed:
                self.reset()

    def continue_id_stream(
        self,
        input_ids,
        *,
        max_tokens: int = 64,
        temperature: float = 0.0,
        cancelled=None,
        stop_token_ids=(),
        seed: int | None = None,
        top_p: float = 1.0,
        top_k: int = 0,
    ):
        """Append input IDs to the current KV state and stream target tokens."""
        if type(max_tokens) is not int or max_tokens <= 0:
            raise ValueError("max_tokens must be a positive integer")
        validate_u64_seed(seed)
        _validate_sampling_controls(
            temperature=temperature,
            top_p=top_p,
            top_k=top_k,
            vocabulary_size=self.config.vocab_size,
        )
        from .olmoe_batch import _token_vector

        ids = np.asarray(_token_vector(input_ids), dtype=np.int64)
        if ids.ndim != 1 or not ids.size:
            raise ValueError("input_ids must be a non-empty vector")
        if np.any(ids < 0) or np.any(ids >= self.config.vocab_size):
            raise ValueError("input token ID is outside the OLMoE vocabulary")
        if (
            ids.size > self.context_tokens - self.position
            or max_tokens > self.context_tokens - self.position - ids.size
        ):
            raise ValueError(
                "continued input and requested output exceed the OLMoE context capacity"
            )
        stops = self._validated_stop_token_ids(stop_token_ids)
        if cancelled is not None and cancelled():
            raise InterruptedError("OLMoE generation was cancelled")
        logits = self._forward_prompt(ids, cancelled=cancelled)
        rng = np.random.default_rng(seed)
        for _ in range(max_tokens):
            if cancelled is not None and cancelled():
                raise InterruptedError("OLMoE generation was cancelled")
            token = _sample_next_token(
                logits,
                temperature=temperature,
                top_p=top_p,
                top_k=top_k,
                rng=rng,
                vocabulary_size=self.config.vocab_size,
            )
            if token in stops:
                break
            yield token
            logits = self.forward([token], cancelled=cancelled)
        if cancelled is not None and cancelled():
            raise InterruptedError("OLMoE generation was cancelled")

    def _validated_stop_token_ids(self, stop_token_ids) -> set[int]:
        return _validated_olmoe_stop_token_ids(
            stop_token_ids,
            vocabulary_size=self.config.vocab_size,
            eos_token_id=self.config.eos_token_id,
        )

    def snapshot_state(self) -> dict[str, Any]:
        """Copy only committed KV positions for a resumable local session."""
        return {
            "format": "openagent.olmoe-state.v2",
            "fingerprint": self.manifest.fingerprint,
            "execution_identity": self._state_identity,
            "position": self.position,
            "keys": [value[:, : self.position].copy() for value in self._k],
            "values": [value[:, : self.position].copy() for value in self._v],
        }

    def restore_state(self, state: dict[str, Any]) -> None:
        if (
            not isinstance(state, dict)
            or state.get("format") != "openagent.olmoe-state.v2"
        ):
            raise ValueError("unsupported OLMoE state format")
        if state.get("fingerprint") != self.manifest.fingerprint:
            raise ValueError("OLMoE state belongs to a different checkpoint")
        if state.get("execution_identity") != self._state_identity:
            raise ValueError(
                "OLMoE state belongs to different model weights or precision/backend"
            )
        position = state.get("position")
        keys = state.get("keys")
        values = state.get("values")
        if (
            not isinstance(position, int)
            or isinstance(position, bool)
            or position < 0
            or position > self.context_tokens
            or not isinstance(keys, list)
            or not isinstance(values, list)
            or len(keys) != len(self._k)
            or len(values) != len(self._v)
        ):
            raise ValueError("OLMoE state metadata is invalid")
        validated_keys = []
        validated_values = []
        for target, source in zip(self._k, keys):
            array = np.asarray(source, dtype=np.float32)
            if (
                array.shape != target[:, :position].shape
                or not np.isfinite(array).all()
            ):
                raise ValueError("OLMoE key state has invalid shape or values")
            validated_keys.append(array.copy())
        for target, source in zip(self._v, values):
            array = np.asarray(source, dtype=np.float32)
            if (
                array.shape != target[:, :position].shape
                or not np.isfinite(array).all()
            ):
                raise ValueError("OLMoE value state has invalid shape or values")
            validated_values.append(array.copy())
        self.reset()
        for target, array in zip(self._k, validated_keys):
            target[:, :position] = array
        for target, array in zip(self._v, validated_values):
            target[:, :position] = array
        self.position = position

    def _get_tokenizer(self):
        if self._tokenizer is None:
            try:
                from tokenizers import Tokenizer
            except ImportError as exc:
                raise RuntimeError(
                    "the tokenizers package is required for OLMoE text generation"
                ) from exc
            self._tokenizer = Tokenizer.from_file(str(self.root / "tokenizer.json"))
        return self._tokenizer

    def status(self) -> dict[str, Any]:
        if self.weight_storage == "file-backed":
            resident_bytes = self.final_norm.nbytes + self._active_layer_bytes
            mapped_bytes = (
                0
                if self._closed
                else self.embed.mapped_bytes + self.lm_head.mapped_bytes
            )
        else:
            resident_bytes = (
                self.embed.nbytes
                + self.lm_head.nbytes
                + self.final_norm.nbytes
                + sum(value.nbytes for layer in self.layers for value in layer.values())
            )
            mapped_bytes = 0
        return {
            "architecture": "olmoe",
            "storage_tier": "nvme",
            "position": self.position,
            "context_tokens": self.context_tokens,
            "dense_dtype": "float32",
            "weight_storage": self.weight_storage,
            "execution_identity": self._state_identity,
            "dense_weight_resident_bytes": resident_bytes,
            "dense_weight_mapped_bytes": mapped_bytes,
            "dense_weight_resident_scope": "owned FP32 arrays; excludes mmap pages and activations",
            "dense_weight_mapped_scope": "read-only virtual tensor ranges; OS residency varies",
            "expert_runtime": self.experts.status(),
        }

    def _close_owners(self) -> list[BaseException]:
        """Close every mapping/runtime this model opened; collect, never stop at, failures."""
        failures: list[BaseException] = []
        for name in ("embed", "lm_head", "experts"):
            close = getattr(getattr(self, name, None), "close", None)
            if callable(close):
                try:
                    close()
                except BaseException as exc:
                    failures.append(exc)
        return failures

    def close(self) -> None:
        if self._closed:
            return
        failures = self._close_owners()
        if failures:
            # Every owner was attempted; a later close() retries the failed ones.
            raise RuntimeError("OLMoE model cleanup remains incomplete") from failures[
                0
            ]
        self._active_layer_bytes = 0
        self._closed = True

    def __enter__(self) -> "OlmoeModel":
        return self

    def __exit__(self, *exc) -> None:
        self.close()


def _rms_norm(values: np.ndarray, weight: np.ndarray, epsilon: float) -> np.ndarray:
    scale = np.reciprocal(
        np.sqrt(np.mean(np.square(values), axis=-1, keepdims=True) + epsilon)
    )
    return values * scale * weight


def _softmax(values: np.ndarray) -> np.ndarray:
    shifted = values - np.max(values, axis=-1, keepdims=True)
    exponent = np.exp(shifted)
    return exponent / np.sum(exponent, axis=-1, keepdims=True)


def _validated_olmoe_stop_token_ids(
    stop_token_ids, *, vocabulary_size: int, eos_token_id: int
) -> set[int]:
    if isinstance(stop_token_ids, (str, bytes)):
        raise ValueError("stop_token_ids must be an iterable of vocabulary token IDs")
    try:
        values = tuple(islice(iter(stop_token_ids), 257))
    except TypeError as exc:
        raise ValueError(
            "stop_token_ids must be an iterable of vocabulary token IDs"
        ) from exc
    if len(values) > 256:
        raise ValueError("stop_token_ids must contain at most 256 token IDs")
    if any(
        type(token_id) is not int or not 0 <= token_id < vocabulary_size
        for token_id in values
    ):
        raise ValueError("stop token ID is outside the OLMoE vocabulary")
    return set(values) | {eos_token_id}


def _validate_sampling_controls(
    *, temperature: float, top_p: float, top_k: int, vocabulary_size: int
) -> None:
    if (
        isinstance(temperature, bool)
        or not isinstance(temperature, (int, float))
        or not math.isfinite(temperature)
        or temperature < 0
    ):
        raise ValueError("temperature must be a finite nonnegative number")
    if (
        isinstance(top_p, bool)
        or not isinstance(top_p, (int, float))
        or not math.isfinite(top_p)
        or not 0 < top_p <= 1
    ):
        raise ValueError("top_p must be finite and in (0, 1]")
    if type(top_k) is not int or not 0 <= top_k <= vocabulary_size:
        raise ValueError("top_k must be zero or within the vocabulary size")


def _sample_next_token(
    logits: np.ndarray,
    *,
    temperature: float,
    top_p: float,
    top_k: int,
    rng: np.random.Generator,
    vocabulary_size: int,
) -> int:
    _validate_sampling_controls(
        temperature=temperature,
        top_p=top_p,
        top_k=top_k,
        vocabulary_size=vocabulary_size,
    )
    scores = np.asarray(logits, dtype=np.float64)
    if (
        scores.ndim != 1
        or scores.size != vocabulary_size
        or not np.all(np.isfinite(scores))
    ):
        raise ValueError("sampling logits do not match the finite vocabulary vector")
    if temperature == 0:
        return int(np.argmax(scores))
    scores = scores - np.max(scores)
    scores = scores / float(temperature)
    if top_k:
        candidates = np.argpartition(scores, -top_k)[-top_k:]
        order = candidates[np.argsort(-scores[candidates], kind="stable")]
    elif top_p < 1:
        order = np.argsort(-scores, kind="stable")
    else:
        order = np.arange(vocabulary_size)
    selected = scores[order]
    probabilities = np.exp(selected)
    total = float(np.sum(probabilities))
    if not math.isfinite(total) or total <= 0:
        raise ValueError(
            "sampling logits do not produce a finite probability distribution"
        )
    probabilities /= total
    if top_p < 1:
        retained = (
            int(np.searchsorted(np.cumsum(probabilities), top_p, side="left")) + 1
        )
        order = order[:retained]
        probabilities = probabilities[:retained]
        probabilities /= np.sum(probabilities)
    return int(rng.choice(order, p=probabilities))


def _rope(values: np.ndarray, positions: np.ndarray, theta: float) -> np.ndarray:
    head_dim = values.shape[-1]
    if head_dim % 2:
        raise ValueError("OLMoE head dimension must be even for RoPE")
    half = head_dim // 2
    inverse = np.power(
        np.float32(theta), -2.0 * np.arange(half, dtype=np.float32) / head_dim
    )
    angle = positions[:, None] * inverse[None, :]
    cosine = np.cos(angle)[:, None, :]
    sine = np.sin(angle)[:, None, :]
    first = values[..., :half]
    second = values[..., half:]
    return np.concatenate(
        (first * cosine - second * sine, second * cosine + first * sine), axis=-1
    )


def _positive_int(payload: dict[str, Any], key: str) -> int:
    value = payload.get(key)
    if not isinstance(value, int) or isinstance(value, bool) or value <= 0:
        raise ValueError(f"OLMoE config field {key} must be a positive integer")
    return value


def _rope_theta(payload: dict[str, Any]) -> float:
    """Older configs name it at the top level; newer ones in default rope_parameters."""
    if "rope_theta" in payload:
        return _positive_float(payload, "rope_theta")
    rope = payload.get("rope_parameters")
    if not isinstance(rope, dict) or rope.get("rope_type", "default") != "default":
        raise ValueError("OLMoE config needs rope_theta or default rope_parameters")
    return _positive_float(rope, "rope_theta")


def _positive_float(payload: dict[str, Any], key: str) -> float:
    value = payload.get(key)
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not math.isfinite(value)
        or value <= 0
    ):
        raise ValueError(f"OLMoE config field {key} must be positive")
    return float(value)


def _nonnegative_int(payload: dict[str, Any], key: str, *, default: int) -> int:
    value = payload.get(key, default)
    if not isinstance(value, int) or isinstance(value, bool) or value < 0:
        raise ValueError(f"OLMoE config field {key} must be a nonnegative integer")
    return value
