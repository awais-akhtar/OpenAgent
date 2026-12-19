"""Qwen3-MoE decoder over a mapped GGUF file with bounded weight residency.

The default file-backed mode maps the checkpoint read-only, dequantizes one
layer's small vectors at a time, and bounds portable matrix decoding by rows.
Routed expert matrices stay quantized and are leased through `DiskExpertStore`,
which keeps a bounded RAM cache. Embeddings/output are sliced from the mapping;
KV state, active tensors, activations and expert cache still use RAM.

The forward pass follows the Qwen3-MoE definition: RMS-normalized attention
with per-head QK-norm and NeoX-style RoPE, grouped-query KV cache, a softmax
router over all experts with top-k renormalization, and SwiGLU experts.
"""

from __future__ import annotations

import contextlib
import math
import os
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import regex

from ...experts.expert_kernels import silu
from ...experts.expert_store import DiskExpertStore, ExpertRegion
from ..qwen3moe import qwen3moe_native as native
from .qwen3moe_gguf import GGUFError, GGUFFile, _ggml_type, dequantize

ARCHITECTURE = "qwen3moe"
EXPERT_PARTS = ("gate", "up", "down")
QWEN2_PRE_TOKENIZE = regex.compile(
    r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+"
)
TOKEN_TYPE_CONTROL = 3


@dataclass(frozen=True)
class Qwen3MoeConfig:
    n_layer: int
    n_embd: int
    n_head: int
    n_head_kv: int
    head_dim: int
    n_expert: int
    n_expert_used: int
    n_ff_expert: int
    rope_base: float
    eps: float
    eos_token_id: int

    @classmethod
    def from_gguf(cls, gguf: GGUFFile) -> "Qwen3MoeConfig":
        meta = gguf.metadata
        if meta.get("general.architecture") != ARCHITECTURE:
            raise GGUFError(
                f"expected architecture {ARCHITECTURE}, found {meta.get('general.architecture')!r}"
            )

        def need(key: str):
            if key not in meta:
                raise GGUFError(f"GGUF metadata lacks {key}")
            return meta[key]

        def need_int(key: str) -> int:
            value = need(key)
            if type(value) is not int:
                raise GGUFError(f"GGUF metadata {key} must be an integer")
            return value

        def need_positive_number(key: str) -> float:
            value = need(key)
            if (
                type(value) not in (int, float)
                or not math.isfinite(value)
                or value <= 0
            ):
                raise GGUFError(f"GGUF metadata {key} must be a finite positive number")
            return float(value)

        config = cls(
            n_layer=need_int(f"{ARCHITECTURE}.block_count"),
            n_embd=need_int(f"{ARCHITECTURE}.embedding_length"),
            n_head=need_int(f"{ARCHITECTURE}.attention.head_count"),
            n_head_kv=need_int(f"{ARCHITECTURE}.attention.head_count_kv"),
            head_dim=need_int(f"{ARCHITECTURE}.attention.key_length"),
            n_expert=need_int(f"{ARCHITECTURE}.expert_count"),
            n_expert_used=need_int(f"{ARCHITECTURE}.expert_used_count"),
            n_ff_expert=need_int(f"{ARCHITECTURE}.expert_feed_forward_length"),
            rope_base=need_positive_number(f"{ARCHITECTURE}.rope.freq_base"),
            eps=need_positive_number(
                f"{ARCHITECTURE}.attention.layer_norm_rms_epsilon"
            ),
            eos_token_id=meta.get("tokenizer.ggml.eos_token_id", 151645),
        )
        if (
            not 1 <= config.n_layer <= 128
            or not 1 <= config.n_embd <= 32768
            or not 1 <= config.n_head <= 1024
            or not 1 <= config.n_head_kv <= 1024
            or not 2 <= config.head_dim <= 512
            or config.head_dim % 2
            or not 1 <= config.n_expert <= 1024
            or not 1 <= config.n_ff_expert <= 65536
            or not math.isfinite(config.rope_base)
            or config.rope_base <= 0
            or not math.isfinite(config.eps)
            or config.eps <= 0
        ):
            raise GGUFError("Qwen3-MoE dimensions exceed bounded CPU admission")
        if type(config.eos_token_id) is not int:
            raise GGUFError("GGUF tokenizer EOS token ID must be an integer")
        if config.n_head % config.n_head_kv:
            raise GGUFError("attention heads must be a multiple of KV heads")
        if config.n_expert_used > config.n_expert or config.n_expert_used <= 0:
            raise GGUFError("expert_used_count is out of range")
        return config


def cfg_workers() -> int:
    return max(1, min(8, os.cpu_count() or 1))


def _native_moe_supported(config: Qwen3MoeConfig) -> bool:
    return (
        config.n_expert_used <= native.MOE_MAX_TASKS
        and config.n_embd <= 4096
        and config.n_ff_expert <= 4096
        and config.n_embd % 256 == 0
        and config.n_ff_expert % 256 == 0
    )


def _rms_norm(x: np.ndarray, weight: np.ndarray, eps: float) -> np.ndarray:
    scale = 1.0 / np.sqrt(np.mean(x * x, axis=-1, keepdims=True) + eps)
    return x * scale * weight


def _softmax(x: np.ndarray) -> np.ndarray:
    shifted = x - np.max(x)
    exp = np.exp(shifted)
    return exp / exp.sum()


@dataclass(frozen=True)
class _Quant:
    """A dense matrix kept in its quantized form inside the GGUF file."""

    ggml_type: int
    rows: int
    cols: int
    raw: object


class _Layer:
    __slots__ = (
        "attn_norm",
        "q_norm",
        "k_norm",
        "wq",
        "wk",
        "wv",
        "wo",
        "ffn_norm",
        "router",
    )

    def __init__(self) -> None:
        self.attn_norm = self.q_norm = self.k_norm = None
        self.wq = self.wk = self.wv = self.wo = None
        self.ffn_norm = self.router = None


class Qwen3MoeDecoder:
    """Qwen3-MoE GGUF decoder with layerwise file-backed weights."""

    def __init__(
        self,
        gguf_path: str | Path,
        *,
        context: int = 2048,
        expert_cache_bytes: int = 4 << 30,
        io_mode: str = "mmap",
        weight_storage: str = "file-backed",
    ) -> None:
        if type(weight_storage) is not str or weight_storage != "file-backed":
            raise ValueError("Qwen3-MoE serving requires file-backed weights")
        if type(context) is not int or not 1 <= context <= 8192:
            raise ValueError("Qwen3-MoE context must be between 1 and 8192 tokens")
        if type(expert_cache_bytes) is not int or not 0 < expert_cache_bytes <= (
            8 << 30
        ):
            raise ValueError("Qwen3-MoE expert cache must be between 1 byte and 8 GiB")
        if type(io_mode) is not str or io_mode not in {
            "buffered",
            "mmap",
            "direct",
            "uring",
        }:
            raise ValueError("unsupported Qwen3-MoE expert I/O mode")
        source_path = Path(gguf_path)
        if source_path.is_symlink() or not source_path.is_file():
            raise ValueError("Qwen3-MoE GGUF must be a regular, non-symlink file")
        source_path = source_path.resolve(strict=True)
        from ...residency.nvme_storage import require_nvme_path

        require_nvme_path(source_path)
        before = source_path.stat()
        if not 0 < before.st_size <= (1 << 40):
            raise ValueError("Qwen3-MoE GGUF exceeds the 1 TiB local file ceiling")
        self.weight_storage = weight_storage
        self.gguf = GGUFFile.open(source_path)
        try:
            self._gguf_identity = self._file_identity()
            if (
                source_path.is_symlink()
                or (
                    before.st_size,
                    before.st_mtime_ns,
                    before.st_ctime_ns,
                    getattr(before, "st_ino", 0),
                    getattr(before, "st_dev", 0),
                )
                != self._gguf_identity
            ):
                self.gguf.close()
                raise GGUFError("Qwen3-MoE GGUF changed during admission")
            self.config = Qwen3MoeConfig.from_gguf(self.gguf)
            self.context = int(context)
            cfg = self.config
            kv_cache_bytes = (
                2
                * cfg.n_layer
                * self.context
                * cfg.n_head_kv
                * cfg.head_dim
                * np.dtype(np.float32).itemsize
            )
            if kv_cache_bytes > (8 << 30):
                self.gguf.close()
                raise MemoryError("Qwen3-MoE KV cache exceeds the 8 GiB CPU admission")
            self._lock = threading.RLock()
            # One stream at a time. A plain Lock is held across generate_iter's yield
            # (and may be released from another thread on close); _lock guards state only.
            self._generation_lock = threading.Lock()
            self._closed = False
            self.timers = {
                "attn_proj": 0.0,
                "attn_core": 0.0,
                "router": 0.0,
                "experts": 0.0,
                "moe": 0.0,
                "output": 0.0,
                "forwards": 0,
            }
            self._expert_pool = ThreadPoolExecutor(
                max_workers=cfg_workers(), thread_name_prefix="qwen-expert"
            )
            self._native_moe = (
                _native_moe_supported(cfg)
                and native.moe_layer_available()
                and native.moe_pool_init(cfg_workers())
            )
            self._last_routing: dict[int, list[int]] = {}
            self._prefetch_pool = ThreadPoolExecutor(
                max_workers=2, thread_name_prefix="qwen-prefetch"
            )
            self._prefetch_lock = threading.Lock()
            self._prefetch_pending: set[tuple[int, tuple[int, ...]]] = set()
            self.prefetch_enabled = (
                os.environ.get("OPENAGENT_QWEN3MOE_PREFETCH", "0") == "1"
            )
            self._moe_scratch = np.zeros(
                (native.MOE_MAX_TASKS, self.config.n_embd), dtype=np.float32
            )
            self._moe_ffn = np.zeros(
                (native.MOE_MAX_TASKS, 2, self.config.n_ff_expert), dtype=np.float32
            )
            self._load_dense()
            self._register_experts(expert_cache_bytes, io_mode)
            self._rope_inv = self.config.rope_base ** (
                -np.arange(0, self.config.head_dim, 2, dtype=np.float64)
                / self.config.head_dim
            )
            kv_shape = (self.context, self.config.n_head_kv, self.config.head_dim)
            self._k_cache = [
                np.zeros(kv_shape, dtype=np.float32) for _ in range(self.config.n_layer)
            ]
            self._v_cache = [
                np.zeros(kv_shape, dtype=np.float32) for _ in range(self.config.n_layer)
            ]
        except BaseException:
            self._abort_init()
            raise

    def _abort_init(self) -> None:
        """Release everything a failed constructor already acquired."""
        if getattr(self, "_native_moe", False):
            try:
                native.moe_pool_shutdown()
                self._native_moe = False
            except Exception:
                pass
        for name in ("_expert_pool", "_prefetch_pool"):
            pool = getattr(self, name, None)
            if pool is not None:
                try:
                    pool.shutdown(wait=True, cancel_futures=True)
                except Exception:
                    pass
        for owner in (getattr(self, "store", None), getattr(self, "gguf", None)):
            if owner is not None:
                try:
                    owner.close()
                except Exception:
                    pass

    # --- loading -----------------------------------------------------------

    def _quant(self, name: str) -> _Quant:
        info = self.gguf.tensors[name]
        if len(info.dims) != 2:
            raise GGUFError(f"{name} is not a matrix")
        return _Quant(
            info.ggml_type, info.dims[1], info.dims[0], self.gguf.bytes_of(name)
        )

    def _mv(self, matrix: _Quant, x: np.ndarray) -> np.ndarray:
        return native.file_backed_matvec(
            matrix.ggml_type, matrix.raw, matrix.rows, matrix.cols, x
        )

    def _dense(self, name: str, dtype=np.float16) -> np.ndarray:
        info = self.gguf.tensors[name]
        values = dequantize(self.gguf.bytes_of(name), info.ggml_type, info.elements)
        if len(info.dims) == 1:
            return values.astype(np.float32)
        out_dim = info.dims[1]
        return values.reshape(out_dim, info.dims[0]).astype(dtype)

    def _load_dense(self) -> None:
        cfg = self.config
        self.token_embd = self.gguf.tensors["token_embd.weight"]
        if (
            len(self.token_embd.dims) != 2
            or self.token_embd.dims[0] != cfg.n_embd
            or not 1 <= self.token_embd.dims[1] <= 2_000_000
        ):
            raise GGUFError(
                "Qwen3-MoE embedding geometry exceeds bounded CPU admission"
            )
        vocab = self.token_embd.dims[1]
        if not 0 <= self.config.eos_token_id < vocab:
            raise GGUFError("Qwen3-MoE EOS token ID is outside the admitted vocabulary")
        if "output.weight" not in self.gguf.tensors:
            raise GGUFError("this decoder needs an untied output.weight")
        self._require_tensor("output_norm.weight", (cfg.n_embd,))
        self._require_tensor("output.weight", (cfg.n_embd, vocab))
        for index in range(cfg.n_layer):
            prefix = f"blk.{index}."
            for suffix in ("attn_norm.weight", "ffn_norm.weight"):
                self._require_tensor(prefix + suffix, (cfg.n_embd,))
            for suffix in ("attn_q_norm.weight", "attn_k_norm.weight"):
                self._require_tensor(prefix + suffix, (cfg.head_dim,))
            self._require_tensor(
                prefix + "attn_q.weight", (cfg.n_embd, cfg.n_head * cfg.head_dim)
            )
            self._require_tensor(
                prefix + "attn_k.weight", (cfg.n_embd, cfg.n_head_kv * cfg.head_dim)
            )
            self._require_tensor(
                prefix + "attn_v.weight", (cfg.n_embd, cfg.n_head_kv * cfg.head_dim)
            )
            self._require_tensor(
                prefix + "attn_output.weight", (cfg.n_head * cfg.head_dim, cfg.n_embd)
            )
            self._require_tensor(
                prefix + "ffn_gate_inp.weight", (cfg.n_embd, cfg.n_expert)
            )
        for index in range(cfg.n_layer):
            for part in EXPERT_PARTS:
                name = f"blk.{index}.ffn_{part}_exps.weight"
                info = self.gguf.tensors[name]
                rows, cols = self._expert_shape(part)
                _, per_block, _ = _ggml_type(info.ggml_type)
                if info.dims != (cols, rows, cfg.n_expert) or cols % per_block:
                    raise GGUFError(f"{name} has an unadmitted expert tensor shape")
        # All tensor names, ranks, dimensions and file ranges have been checked
        # by GGUF admission before decoding even the small resident vectors.
        self.output_norm = self._dense("output_norm.weight", np.float32)
        self.output = self._quant("output.weight")

    def _require_tensor(self, name: str, dims: tuple[int, ...]) -> None:
        info = self.gguf.tensors.get(name)
        if info is None or info.dims != dims:
            raise GGUFError(f"Qwen3-MoE tensor {name} has an unadmitted shape")

    def _file_identity(self) -> tuple[int, int, int, int, int]:
        stat = self.gguf.path.stat()
        return (
            int(stat.st_size),
            int(stat.st_mtime_ns),
            int(stat.st_ctime_ns),
            int(getattr(stat, "st_ino", 0)),
            int(getattr(stat, "st_dev", 0)),
        )

    def _check_file_identity(self) -> None:
        if self._file_identity() != self._gguf_identity:
            raise GGUFError("Qwen3-MoE GGUF changed during file-backed execution")

    def _read_layer(self, index: int) -> _Layer:
        if not 0 <= index < self.config.n_layer:
            raise IndexError("Qwen3-MoE layer index is outside the model")
        self._check_file_identity()
        prefix = f"blk.{index}."
        layer = _Layer()
        layer.attn_norm = self._dense(prefix + "attn_norm.weight", np.float32)
        layer.q_norm = self._dense(prefix + "attn_q_norm.weight", np.float32)
        layer.k_norm = self._dense(prefix + "attn_k_norm.weight", np.float32)
        layer.wq = self._quant(prefix + "attn_q.weight")
        layer.wk = self._quant(prefix + "attn_k.weight")
        layer.wv = self._quant(prefix + "attn_v.weight")
        layer.wo = self._quant(prefix + "attn_output.weight")
        layer.ffn_norm = self._dense(prefix + "ffn_norm.weight", np.float32)
        layer.router = self._dense(prefix + "ffn_gate_inp.weight", np.float32)
        self._check_file_identity()
        return layer

    @contextlib.contextmanager
    def _layer(self, index: int):
        layer = self._read_layer(index)
        try:
            yield layer
        finally:
            # Drop all decoded active-layer arrays and memoryview slices before
            # the next layer is read; mmap pages remain OS-managed file cache.
            for name in _Layer.__slots__:
                setattr(layer, name, None)
            layer = None

    def _expert_shape(self, part: str) -> tuple[int, int]:
        cfg = self.config
        if part == "down":
            return cfg.n_embd, cfg.n_ff_expert
        return cfg.n_ff_expert, cfg.n_embd

    def _register_experts(self, cache_bytes: int, io_mode: str) -> None:
        cfg = self.config
        regions: dict[str, ExpertRegion] = {}
        self._expert_types: dict[str, tuple[int, int]] = {}
        for index in range(cfg.n_layer):
            for part in EXPERT_PARTS:
                name = f"blk.{index}.ffn_{part}_exps.weight"
                info = self.gguf.tensors[name]
                rows, cols = self._expert_shape(part)
                elements = rows * cols
                _, per_block, block_bytes = _ggml_type(info.ggml_type)
                per_expert = elements // per_block * block_bytes
                self._expert_types[f"{index}:{part}"] = (info.ggml_type, elements)
                for expert in range(cfg.n_expert):
                    regions[f"{index}:{expert}:{part}"] = ExpertRegion(
                        path=self.gguf.path.name,
                        offset=info.absolute + expert * per_expert,
                        size=per_expert,
                    )
        largest_region = max(region.size for region in regions.values())
        if largest_region > cache_bytes:
            raise ValueError(
                "Qwen3-MoE expert cache budget must fit one complete expert tensor"
            )
        self.store = DiskExpertStore(
            self.gguf.path.parent,
            regions,
            capacity_bytes=cache_bytes,
            io_mode=io_mode,
            # Routing has already selected the complete current-layer working
            # set. Read its bounded regions concurrently before the native
            # workers begin, so mapped/buffered misses can overlap each other.
            # The store still enforces the configured byte limit.
            prefetch_workers=max(
                1,
                min(8, int(os.environ.get("OPENAGENT_QWEN3MOE_PREFETCH_WORKERS", "4"))),
            ),
            prefetch_depth=max(
                1,
                min(24, int(os.environ.get("OPENAGENT_QWEN3MOE_PREFETCH_DEPTH", "24"))),
            ),
        )

    def close(self) -> None:
        with self._lock:
            self._closed = True
            self._release_resources()

    def _release_resources(self) -> None:
        failures: list[BaseException] = []

        def attempt(action) -> None:
            try:
                action()
            except BaseException as exc:
                failures.append(exc)

        self.output = None
        self.output_norm = None
        attempt(lambda: self._expert_pool.shutdown(wait=True, cancel_futures=True))
        attempt(lambda: self._prefetch_pool.shutdown(wait=True, cancel_futures=True))
        if getattr(self, "_native_moe", False):
            try:
                native.moe_pool_shutdown()
                self._native_moe = False
            except BaseException as error:
                failures.append(error)
        attempt(self.store.close)
        attempt(self.gguf.close)
        if failures:
            raise RuntimeError("Qwen3-MoE decoder cleanup failed") from failures[0]

    # --- kernels -----------------------------------------------------------

    def _embed(self, token: int) -> np.ndarray:
        self._check_file_identity()
        info = self.token_embd
        cfg = self.config
        if not 0 <= token < info.dims[1]:
            raise ValueError(f"token {token} is outside the vocabulary")
        _, per_block, block_bytes = _ggml_type(info.ggml_type)
        row_bytes = cfg.n_embd // per_block * block_bytes
        start = info.absolute + token * row_bytes
        raw = self.gguf.bytes_at(start, row_bytes)
        return dequantize(raw, info.ggml_type, cfg.n_embd)

    def _expert_matvec(
        self, layer: int, expert: int, part: str, x: np.ndarray
    ) -> np.ndarray:
        ggml_type, _ = self._expert_types[f"{layer}:{part}"]
        rows, cols = self._expert_shape(part)
        with self.store.acquire(f"{layer}:{expert}:{part}") as view:
            return native.file_backed_matvec(ggml_type, view, rows, cols, x)

    def _moe_native(
        self, layer_index: int, experts: list[int], weights: np.ndarray, h: np.ndarray
    ) -> np.ndarray:
        from contextlib import ExitStack

        cfg = self.config
        gate_type = self._expert_types[f"{layer_index}:gate"][0]
        up_type = self._expert_types[f"{layer_index}:up"][0]
        down_type = self._expert_types[f"{layer_index}:down"][0]
        with ExitStack() as stack:
            views = {}
            for expert in experts:
                for part in EXPERT_PARTS:
                    views[(expert, part)] = stack.enter_context(
                        self.store.acquire(f"{layer_index}:{expert}:{part}")
                    )
            gate = [
                np.frombuffer(views[(e, "gate")], dtype=np.uint8).ctypes.data
                for e in experts
            ]
            up = [
                np.frombuffer(views[(e, "up")], dtype=np.uint8).ctypes.data
                for e in experts
            ]
            down = [
                np.frombuffer(views[(e, "down")], dtype=np.uint8).ctypes.data
                for e in experts
            ]
            out = np.empty(cfg.n_embd, dtype=np.float32)
            native.moe_layer(
                gate,
                up,
                down,
                gate_type,
                up_type,
                down_type,
                cfg.n_embd,
                cfg.n_ff_expert,
                weights,
                h.astype(np.float32, copy=False),
                self._moe_scratch,
                self._moe_ffn,
                out,
            )
        return out

    def _touch_experts(self, layer_index: int, experts: list[int]) -> None:
        """Speculative read-ahead: fault the predicted experts into the cache in the background.

        The next layer's router is not known yet, so the previous token's routing for
        that layer is used. Each page is touched here so the read happens off the
        compute path. Speculative reads hold no lease and never fail a request.
        """
        for expert in experts:
            for part in EXPERT_PARTS:
                try:
                    with self.store.acquire(f"{layer_index}:{expert}:{part}") as view:
                        np.frombuffer(view, dtype=np.uint8)[::4096].sum()
                except (
                    KeyError,
                    RuntimeError,
                    MemoryError,
                    InterruptedError,
                    ValueError,
                ):
                    return

    def _queue_prefetch(self, layer_index: int, experts: list[int]) -> None:
        """Schedule at most two unique speculative expert reads at once."""
        key = (layer_index, tuple(sorted(experts)))
        with self._prefetch_lock:
            if (
                self._closed
                or key in self._prefetch_pending
                or len(self._prefetch_pending) >= 2
            ):
                return
            self._prefetch_pending.add(key)

        def run() -> None:
            try:
                self._touch_experts(layer_index, list(key[1]))
            finally:
                with self._prefetch_lock:
                    self._prefetch_pending.discard(key)

        try:
            self._prefetch_pool.submit(run)
        except RuntimeError:
            with self._prefetch_lock:
                self._prefetch_pending.discard(key)

    def _one_expert(self, layer_index: int, expert: int, h: np.ndarray) -> np.ndarray:
        gate = self._expert_matvec(layer_index, expert, "gate", h)
        up = self._expert_matvec(layer_index, expert, "up", h)
        hidden = silu(gate) * up
        return self._expert_matvec(layer_index, expert, "down", hidden)

    def _moe(self, layer_index: int, layer: _Layer, h: np.ndarray) -> np.ndarray:
        cfg = self.config
        timers = self.timers
        clock = time.perf_counter()
        probs = _softmax(layer.router @ h)
        top = np.argpartition(-probs, cfg.n_expert_used - 1)[: cfg.n_expert_used]
        weights = probs[top]
        weights = weights / weights.sum()
        timers["router"] += time.perf_counter() - clock
        clock = time.perf_counter()
        experts = top.tolist()
        self._last_routing[layer_index] = experts
        if self._native_moe:
            out = self._moe_native(layer_index, experts, weights.astype(np.float32), h)
            timers["experts"] += time.perf_counter() - clock
            return out
        outputs = list(
            self._expert_pool.map(
                lambda e: self._one_expert(layer_index, e, h), experts
            )
        )
        out = np.zeros(cfg.n_embd, dtype=np.float32)
        for weight, contribution in zip(weights.tolist(), outputs):
            out += weight * contribution
        timers["experts"] += time.perf_counter() - clock
        return out

    def _rope(self, x: np.ndarray, position: int) -> np.ndarray:
        half = self.config.head_dim // 2
        angle = position * self._rope_inv
        cos = np.cos(angle).astype(np.float32)
        sin = np.sin(angle).astype(np.float32)
        first, second = x[:, :half], x[:, half:]
        return np.concatenate(
            [first * cos - second * sin, second * cos + first * sin], axis=1
        )

    # --- forward -----------------------------------------------------------

    def forward(self, token: int, position: int) -> np.ndarray:
        with self._lock:
            if self._closed:
                raise RuntimeError("Qwen3-MoE decoder is closed")
            return self._forward_python(token, position)

    def _forward_python(self, token: int, position: int) -> np.ndarray:
        cfg = self.config
        if not 0 <= position < self.context:
            raise ValueError("position exceeds the context window")
        self._check_file_identity()
        group = cfg.n_head // cfg.n_head_kv
        timers = self.timers
        timers["forwards"] += 1
        x = self._embed(token)
        for index in range(cfg.n_layer):
            with self._layer(index) as layer:
                x = self._forward_layer(index, layer, x, position, group, timers)
        clock = time.perf_counter()
        self._check_file_identity()
        x = _rms_norm(x, self.output_norm, cfg.eps)
        logits = self._mv(self.output, x)
        timers["output"] += time.perf_counter() - clock
        return logits

    def storage_status(self) -> dict[str, object]:
        """Describe file-backed weights separately from bounded RAM owners."""
        expert_cache = self.store.status()
        return {
            "weight_storage": self.weight_storage,
            "storage_tier": "nvme",
            "dense_weight_policy": "one-active-layer",
            "checkpoint_bytes": self.gguf.size,
            "expert_io_mode": self.store.io_mode,
            "expert_cache_capacity_bytes": expert_cache["capacity_bytes"],
            "expert_cache_resident_bytes": expert_cache["resident_bytes"],
            "expert_cache_mapped_files": expert_cache["mapped_files"],
            "kv_cache_bytes": sum(
                cache.nbytes for cache in self._k_cache + self._v_cache
            ),
            "dense_weight_resident_scope": "output norm and one active layer; mmap pages are OS-managed",
        }

    def _forward_layer(
        self,
        index: int,
        layer: _Layer,
        x: np.ndarray,
        position: int,
        group: int,
        timers: dict[str, float],
    ) -> np.ndarray:
        cfg = self.config
        clock = time.perf_counter()
        if self.prefetch_enabled and index + 1 < cfg.n_layer:
            predicted = self._last_routing.get(index + 1)
            if predicted:
                self._queue_prefetch(index + 1, predicted)
        h = _rms_norm(x, layer.attn_norm, cfg.eps)
        q = self._mv(layer.wq, h).reshape(cfg.n_head, cfg.head_dim)
        k = self._mv(layer.wk, h).reshape(cfg.n_head_kv, cfg.head_dim)
        v = self._mv(layer.wv, h).reshape(cfg.n_head_kv, cfg.head_dim)
        timers["attn_proj"] += time.perf_counter() - clock
        clock = time.perf_counter()
        q = _rms_norm(q, layer.q_norm, cfg.eps)
        k = _rms_norm(k, layer.k_norm, cfg.eps)
        q = self._rope(q, position)
        k = self._rope(k, position)
        self._k_cache[index][position] = k
        self._v_cache[index][position] = v
        keys = self._k_cache[index][: position + 1]
        values = self._v_cache[index][: position + 1]
        attended = np.empty((cfg.n_head, cfg.head_dim), dtype=np.float32)
        scale = 1.0 / math.sqrt(cfg.head_dim)
        for kv in range(cfg.n_head_kv):
            heads = q[kv * group : (kv + 1) * group]
            scores = heads @ keys[:, kv, :].T * scale
            scores = scores - scores.max(axis=1, keepdims=True)
            probs = np.exp(scores)
            probs /= probs.sum(axis=1, keepdims=True)
            attended[kv * group : (kv + 1) * group] = probs @ values[:, kv, :]
        timers["attn_core"] += time.perf_counter() - clock
        clock = time.perf_counter()
        x = x + self._mv(layer.wo, attended.reshape(-1))
        timers["attn_proj"] += time.perf_counter() - clock
        clock = time.perf_counter()
        h2 = _rms_norm(x, layer.ffn_norm, cfg.eps)
        x = x + self._moe(index, layer, h2)
        timers["moe"] += time.perf_counter() - clock
        return x

    def generate(self, prompt_ids: list[int], *, max_new_tokens: int) -> list[int]:
        """Greedy decoding. Stops at the end-of-turn token or the context limit."""
        return list(self.generate_iter(prompt_ids, max_new_tokens=max_new_tokens))

    def generate_iter(
        self, prompt_ids: list[int], *, max_new_tokens: int, cancelled=None
    ):
        """Yield greedy tokens one at a time as each forward pass completes.

        `cancelled` is polled before every forward pass; a true value stops the
        stream. Closing the generator (or breaking out of it) releases the
        generation lock; the state lock is only held inside each forward pass.
        """
        if not prompt_ids:
            raise ValueError("prompt is empty")
        if type(max_new_tokens) is not int or max_new_tokens < 0:
            raise ValueError("max_new_tokens must be a nonnegative integer")
        vocab = self.token_embd.dims[1]
        if any(
            type(token) is not int or not 0 <= token < vocab for token in prompt_ids
        ):
            raise ValueError("prompt contains a token ID outside the vocabulary")
        if len(prompt_ids) + max_new_tokens > self.context:
            raise ValueError("prompt and output exceed the context window")
        if cancelled is not None and not callable(cancelled):
            raise TypeError("cancelled must be callable")
        with self._generation_lock:
            logits = None
            for position, token in enumerate(prompt_ids):
                if cancelled is not None and cancelled():
                    return
                logits = self._locked_forward(token, position)
            position = len(prompt_ids)
            for _ in range(max_new_tokens):
                if cancelled is not None and cancelled():
                    return
                token = int(np.argmax(logits))
                if token == self.config.eos_token_id:
                    return
                yield token
                if cancelled is not None and cancelled():
                    return
                logits = self._locked_forward(token, position)
                position += 1

    def _locked_forward(self, token: int, position: int) -> np.ndarray:
        """One forward pass under the state lock; never held across a yield."""
        with self._lock:
            if self._closed:
                raise RuntimeError("Qwen3-MoE decoder is closed")
            return self.forward(token, position)


# --- tokenizer ---------------------------------------------------------------


def _bytes_to_unicode() -> dict[int, str]:
    keep = (
        list(range(ord("!"), ord("~") + 1))
        + list(range(ord("¡"), ord("¬") + 1))
        + list(range(ord("®"), ord("ÿ") + 1))
    )
    chars = keep[:]
    extra = 0
    for byte in range(256):
        if byte not in keep:
            keep.append(byte)
            chars.append(256 + extra)
            extra += 1
    return dict(zip(keep, (chr(c) for c in chars)))


class ByteLevelBPE:
    """GPT-2 style byte-level BPE, built from the GGUF tokenizer metadata."""

    def __init__(self, gguf: GGUFFile) -> None:
        meta = gguf.metadata
        if meta.get("tokenizer.ggml.model") != "gpt2":
            raise GGUFError("only byte-level BPE tokenizers are supported")
        tokens = meta.get("tokenizer.ggml.tokens")
        merges = meta.get("tokenizer.ggml.merges")
        if not isinstance(tokens, list) or not isinstance(merges, list):
            raise GGUFError("GGUF lacks tokenizer vocabulary or merges")
        if (
            not tokens
            or any(not isinstance(token, str) or not token for token in tokens)
            or len(set(tokens)) != len(tokens)
        ):
            raise GGUFError(
                "GGUF tokenizer vocabulary must contain unique nonempty strings"
            )
        if any(not isinstance(merge, str) for merge in merges):
            raise GGUFError("GGUF tokenizer merges must be strings")
        types = meta.get("tokenizer.ggml.token_type")
        if types is None:
            types = []
        elif (
            not isinstance(types, list)
            or len(types) != len(tokens)
            or any(type(kind) is not int for kind in types)
        ):
            raise GGUFError("GGUF tokenizer token types must match the vocabulary")
        self.id_of = {token: index for index, token in enumerate(tokens)}
        self.token_of = tokens
        self.specials = sorted(
            (
                tokens[i]
                for i, kind in enumerate(types)
                if kind == TOKEN_TYPE_CONTROL and i < len(tokens)
            ),
            key=len,
            reverse=True,
        )
        if len(self.specials) > 4096 or sum(len(token) for token in self.specials) > (
            1 << 20
        ):
            raise GGUFError("GGUF tokenizer control tokens exceed bounded admission")
        self.special_pattern = (
            regex.compile("(" + "|".join(regex.escape(s) for s in self.specials) + ")")
            if self.specials
            else None
        )
        self.ranks = {}
        for rank, merge in enumerate(merges):
            left, separator, right = merge.partition(" ")
            if not separator or not left or not right or " " in right:
                raise GGUFError("GGUF tokenizer merge must contain exactly two symbols")
            if (left, right) in self.ranks:
                raise GGUFError("GGUF tokenizer contains a duplicate merge")
            self.ranks[(left, right)] = rank
        self.byte_encoder = _bytes_to_unicode()
        self.byte_decoder = {v: k for k, v in self.byte_encoder.items()}
        self._cache: dict[str, list[int]] = {}

    def _bpe(self, word: str) -> list[str]:
        parts = list(word)
        while len(parts) > 1:
            best = None
            best_rank = None
            for index in range(len(parts) - 1):
                rank = self.ranks.get((parts[index], parts[index + 1]))
                if rank is not None and (best_rank is None or rank < best_rank):
                    best, best_rank = index, rank
            if best is None:
                break
            parts[best : best + 2] = [parts[best] + parts[best + 1]]
        return parts

    def _encode_plain(self, text: str) -> list[int]:
        ids: list[int] = []
        for piece in QWEN2_PRE_TOKENIZE.findall(text):
            cached = self._cache.get(piece)
            if cached is None:
                mapped = "".join(self.byte_encoder[b] for b in piece.encode("utf-8"))
                cached = []
                for symbol in self._bpe(mapped):
                    if symbol not in self.id_of:
                        raise GGUFError(f"tokenizer has no id for symbol {symbol!r}")
                    cached.append(self.id_of[symbol])
                if len(self._cache) < 100000:
                    self._cache[piece] = cached
            ids.extend(cached)
        return ids

    def encode(self, text: str) -> list[int]:
        if not isinstance(text, str):
            raise TypeError("tokenizer input must be text")
        if self.special_pattern is None:
            return self._encode_plain(text)
        ids: list[int] = []
        for part in self.special_pattern.split(text):
            if not part:
                continue
            if part in self.id_of and part in self.specials:
                ids.append(self.id_of[part])
            else:
                ids.extend(self._encode_plain(part))
        return ids

    def decode(self, ids: list[int]) -> str:
        return self.decode_bytes(ids).decode("utf-8", errors="replace")

    def decode_bytes(self, ids: list[int]) -> bytes:
        if not isinstance(ids, (list, tuple)) or any(
            isinstance(i, (bool, np.bool_))
            or not isinstance(i, (int, np.integer))
            or not 0 <= int(i) < len(self.token_of)
            for i in ids
        ):
            raise ValueError("token id outside the vocabulary")
        text = "".join(self.token_of[int(i)] for i in ids)
        return bytes(self.byte_decoder.get(ch, ord("?")) for ch in text)


def chat_prompt(messages: list[dict[str, str]]) -> str:
    """Qwen chat format: each message is a role-tagged block, then the assistant turn opens."""
    parts = []
    for message in messages:
        role = str(message.get("role", "user"))
        if role not in {"system", "user", "assistant"}:
            role = "user"
        parts.append(f"<|im_start|>{role}\n{message.get('content', '')}<|im_end|>\n")
    parts.append("<|im_start|>assistant\n")
    return "".join(parts)
