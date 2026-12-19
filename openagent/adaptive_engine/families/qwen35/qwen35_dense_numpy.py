"""Exact local dense Qwen3.5 text loader for bounded CPU NumPy execution."""

from __future__ import annotations

import os
from pathlib import Path
import json
import math
import stat

import numpy as np

from ....infrastructure.util.numbers import finite_float
from ...engine_checks import unique_pairs_hook

from .independent_qwen35 import IndependentQwen35DenseTextDecoder

MAX_DENSE_SOURCE_BYTES = 8 * 1024**3


_unique_json_object = unique_pairs_hook(
    "dense Qwen3.5 metadata contains a duplicate key"
)


def _reject_nonfinite_json_number(value):
    raise ValueError("dense Qwen3.5 metadata contains a non-finite number")


def _text_parameter_names(text_config, tied):
    names = {
        "model.language_model.embed_tokens.weight",
        "model.language_model.norm.weight",
    }
    if not tied:
        names.add("lm_head.weight")
    layer_types = text_config.get("layer_types")
    if type(layer_types) is not list or len(layer_types) != text_config.get(
        "num_hidden_layers"
    ):
        raise ValueError("dense Qwen3.5 requires an exact layer_types list")
    for index, kind in enumerate(layer_types):
        prefix = f"model.language_model.layers.{index}."
        names.update(
            prefix + name
            for name in (
                "input_layernorm.weight",
                "post_attention_layernorm.weight",
                "mlp.gate_proj.weight",
                "mlp.up_proj.weight",
                "mlp.down_proj.weight",
            )
        )
        if kind == "full_attention":
            names.update(
                prefix + "self_attn." + name + ".weight"
                for name in ("q_proj", "k_proj", "v_proj", "o_proj", "q_norm", "k_norm")
            )
        elif kind == "linear_attention":
            names.update(
                prefix + "linear_attn." + name
                for name in (
                    "dt_bias",
                    "A_log",
                    "conv1d.weight",
                    "norm.weight",
                    "in_proj_qkv.weight",
                    "in_proj_z.weight",
                    "in_proj_a.weight",
                    "in_proj_b.weight",
                    "out_proj.weight",
                )
            )
        else:
            raise ValueError("unsupported dense Qwen3.5 layer type")
    return names


def _validate_dense_text_inventory_config(text_config) -> None:
    limits = {
        "hidden_size": 65_536,
        "vocab_size": 1_000_000,
        "num_hidden_layers": 512,
        "num_attention_heads": 4_096,
        "num_key_value_heads": 4_096,
        "intermediate_size": 524_288,
        "max_position_embeddings": 2**31 - 1,
    }
    for name, maximum in limits.items():
        value = text_config.get(name)
        if type(value) is not int or not 0 < value <= maximum:
            raise ValueError(
                f"dense Qwen3.5 {name} is outside its exact inventory bound"
            )
    heads = text_config["num_attention_heads"]
    kv_heads = text_config["num_key_value_heads"]
    if text_config["hidden_size"] % heads or heads % kv_heads:
        raise ValueError("dense Qwen3.5 attention geometry is inconsistent")
    head_dim = text_config.get("head_dim", text_config["hidden_size"] // heads)
    if type(head_dim) is not int or not 0 < head_dim <= 8192:
        raise ValueError("dense Qwen3.5 head_dim is outside its inventory bound")
    layer_types = text_config.get("layer_types")
    if (
        type(layer_types) is not list
        or len(layer_types) != text_config["num_hidden_layers"]
        or len(layer_types) > 512
    ):
        raise ValueError(
            "dense Qwen3.5 layer schedule exceeds its exact inventory bound"
        )
    if any(kind not in ("full_attention", "linear_attention") for kind in layer_types):
        raise ValueError(
            "dense Qwen3.5 layer schedule contains an unsupported layer type"
        )
    if "linear_attention" in layer_types:
        linear_limits = {
            "linear_num_key_heads": 4096,
            "linear_key_head_dim": 8192,
            "linear_num_value_heads": 4096,
            "linear_value_head_dim": 8192,
            "linear_conv_kernel_dim": 512,
        }
        for name, maximum in linear_limits.items():
            value = text_config.get(name)
            if type(value) is not int or not 0 < value <= maximum:
                raise ValueError(f"dense Qwen3.5 {name} is outside its inventory bound")


def _text_parameter_shapes(text_config):
    """Return source checkpoint shapes without constructing a decoder payload."""
    hidden = text_config["hidden_size"]
    vocab = text_config["vocab_size"]
    shapes = {
        "model.embed_tokens.weight": (vocab, hidden),
        "model.norm.weight": (hidden,),
        # A tied checkpoint may omit this tensor, but if it supplies its
        # optional head alias the loader still needs a header shape and budget
        # before reading it.
        "lm_head.weight": (vocab, hidden),
    }
    heads = text_config["num_attention_heads"]
    kv_heads = text_config["num_key_value_heads"]
    head_dim = text_config.get("head_dim", hidden // heads)
    intermediate = text_config["intermediate_size"]
    for index, kind in enumerate(text_config["layer_types"]):
        prefix = f"model.layers.{index}."
        for name in ("input_layernorm.weight", "post_attention_layernorm.weight"):
            shapes[prefix + name] = (hidden,)
        for name in ("gate_proj", "up_proj"):
            shapes[prefix + f"mlp.{name}.weight"] = (intermediate, hidden)
        shapes[prefix + "mlp.down_proj.weight"] = (hidden, intermediate)
        if kind == "full_attention":
            attention = prefix + "self_attn."
            shapes.update(
                {
                    attention + "q_proj.weight": (2 * heads * head_dim, hidden),
                    attention + "k_proj.weight": (kv_heads * head_dim, hidden),
                    attention + "v_proj.weight": (kv_heads * head_dim, hidden),
                    attention + "o_proj.weight": (hidden, heads * head_dim),
                    attention + "q_norm.weight": (head_dim,),
                    attention + "k_norm.weight": (head_dim,),
                }
            )
        else:
            key_heads = text_config["linear_num_key_heads"]
            value_heads = text_config["linear_num_value_heads"]
            key_dim = text_config["linear_key_head_dim"]
            value_dim = text_config["linear_value_head_dim"]
            width = 2 * key_heads * key_dim + value_heads * value_dim
            attention = prefix + "linear_attn."
            shapes.update(
                {
                    attention + "dt_bias": (value_heads,),
                    attention + "A_log": (value_heads,),
                    attention + "conv1d.weight": (
                        width,
                        1,
                        text_config["linear_conv_kernel_dim"],
                    ),
                    attention + "norm.weight": (value_dim,),
                    attention + "in_proj_qkv.weight": (width, hidden),
                    attention + "in_proj_z.weight": (value_heads * value_dim, hidden),
                    attention + "in_proj_a.weight": (value_heads, hidden),
                    attention + "in_proj_b.weight": (value_heads, hidden),
                    attention + "out_proj.weight": (hidden, value_heads * value_dim),
                }
            )
    return shapes


class _DenseQwen35LayerStore:
    """File-backed checkpoint weights with one decoded layer resident at once.

    The active layer, activations, logits and KV/convolution state still use
    RAM. Embedding rows and the output projection are read in bounded slices.
    This is a bounded-RAM path, not zero-copy inference or an out-of-core KV.
    """

    _PROJECTION_CHUNK_ELEMENTS = 8 * 1024 * 1024

    def __init__(
        self,
        root,
        locations,
        source_names,
        expected_shapes,
        tensor_shapes,
        layer_types,
        hidden_size,
        vocab_size,
        *,
        max_layer_bytes,
        max_context_tokens,
        tied_embeddings,
        cancelled,
    ):
        self.root = root
        self.locations = dict(locations)
        self.source_names = dict(source_names)
        self.expected_shapes = dict(expected_shapes)
        self.tensor_shapes = dict(tensor_shapes)
        self.layer_types = tuple(layer_types)
        self.hidden_size = hidden_size
        self.vocab_size = vocab_size
        self.max_context_tokens = max_context_tokens
        self.tied_embeddings = tied_embeddings
        self.max_layer_bytes = max_layer_bytes
        self.cancelled = cancelled
        self._identities = {}
        for path in set(self.locations.values()):
            info = path.stat()
            if path.is_symlink() or not stat.S_ISREG(info.st_mode):
                raise ValueError("dense Qwen3.5 shard must be a regular local file")
            self._identities[path] = file_identity(info)

        self._source_by_target = {}
        for source, target in self.source_names.items():
            self._source_by_target.setdefault(target, source)
        if "model.embed_tokens.weight" not in self._source_by_target:
            raise ValueError("dense Qwen3.5 embedding tensor is missing")
        if (
            "lm_head.weight" not in self._source_by_target
            and "model.embed_tokens.weight" not in self._source_by_target
        ):
            raise ValueError("dense Qwen3.5 output projection is missing")
        if tied_embeddings and "lm_head.weight" in self._source_by_target:
            embedding_source = self._source_by_target["model.embed_tokens.weight"]
            head_source = self._source_by_target["lm_head.weight"]
            rows_per_chunk = max(1, self._PROJECTION_CHUNK_ELEMENTS // hidden_size)
            for start in range(0, vocab_size, rows_per_chunk):
                end = min(vocab_size, start + rows_per_chunk)
                if not np.array_equal(
                    self._read(embedding_source, (start, end)),
                    self._read(head_source, (start, end)),
                ):
                    raise ValueError(
                        "inconsistent tied dense Qwen3.5 embedding and output weights"
                    )
        for index in range(len(self.layer_types)):
            prefix = f"model.layers.{index}."
            source_bytes = sum(
                math.prod(shape) * 4
                for target, shape in expected_shapes.items()
                if target.startswith(prefix)
            )
            # Conversion temporarily keeps source gate/up matrices and their
            # concatenated execution tensor together, so reserve 3x the layer
            # payload as a conservative bound for that transition.
            if source_bytes * 3 > max_layer_bytes:
                raise MemoryError(
                    "dense Qwen3.5 active layer exceeds its RAM admission"
                )

    def _check_cancelled(self):
        if self.cancelled is not None and self.cancelled():
            raise InterruptedError("dense Qwen3.5 load cancelled")

    def _check_identity(self, path):
        info = path.stat()
        if (
            path.is_symlink()
            or not stat.S_ISREG(info.st_mode)
            or file_identity(info) != self._identities[path]
        ):
            raise ValueError("dense Qwen3.5 shard changed during file-backed execution")

    def _read(self, source_name, row_slice=None):
        import torch
        from safetensors import safe_open

        self._check_cancelled()
        path = self.locations[source_name]
        self._check_identity(path)
        try:
            with safe_open(str(path), framework="pt", device="cpu") as handle:
                view = handle.get_slice(source_name)
                tensor = (
                    view[:]
                    if row_slice is None
                    else view[row_slice[0] : row_slice[1], :]
                )
            if tensor.dtype not in (torch.float16, torch.bfloat16, torch.float32):
                raise ValueError("dense Qwen3.5 weights must use F16, BF16 or F32")
            array = tensor.to(dtype=torch.float32).contiguous().numpy()
            if not np.isfinite(array).all():
                raise ValueError("dense Qwen3.5 contains nonfinite FP32 weights")
        except (OSError, RuntimeError, KeyError) as exc:
            raise ValueError("dense Qwen3.5 indexed tensor could not be read") from exc
        finally:
            self._check_identity(path)
        return array

    def embedding(self, ids):
        source = self._source_by_target["model.embed_tokens.weight"]
        # SafeTensors slices support contiguous row windows. Fetch only the
        # requested rows, avoiding materialization of the embedding matrix.
        result = np.empty((*ids.shape, self.hidden_size), dtype=np.float32)
        flat = ids.reshape(-1)
        path = self.locations[source]
        self._check_identity(path)
        try:
            with safe_tensor_reader(path) as handle:
                for position, token in enumerate(flat):
                    self._check_cancelled()
                    row = handle.get_slice(source)[int(token) : int(token) + 1, :]
                    result.reshape(-1, self.hidden_size)[position] = _float32_row(row)
        finally:
            self._check_identity(path)
        return result

    def global_weight(self, target):
        source = self._source_by_target[target]
        return self._read(source)

    def layer_weights(self, index):
        prefix = f"model.layers.{index}."
        loaded = {}
        for source, target in self.source_names.items():
            if target.startswith(prefix):
                loaded[target] = self._read(source)
        base = prefix + "mlp."
        try:
            gate = loaded.pop(base + "gate_proj.weight")
            up = loaded.pop(base + "up_proj.weight")
            down = loaded.pop(base + "down_proj.weight")
        except KeyError as exc:
            raise ValueError(
                f"dense Qwen3.5 layer {index} MLP inventory is incomplete"
            ) from exc
        if (
            gate.shape
            != (
                self.tensor_shapes[base + "experts.gate_up_proj"][1] // 2,
                self.hidden_size,
            )
            or up.shape != gate.shape
        ):
            raise ValueError(
                f"dense Qwen3.5 layer {index} MLP shapes differ from config"
            )
        loaded[base + "gate.weight"] = np.zeros((1, self.hidden_size), np.float32)
        loaded[base + "experts.gate_up_proj"] = np.concatenate((gate, up), axis=0)[
            None, :, :
        ]
        loaded[base + "experts.down_proj"] = down[None, :, :]
        loaded[base + "shared_expert.gate_proj.weight"] = np.zeros(
            (1, self.hidden_size), np.float32
        )
        loaded[base + "shared_expert.up_proj.weight"] = np.zeros(
            (1, self.hidden_size), np.float32
        )
        loaded[base + "shared_expert.down_proj.weight"] = np.zeros(
            (self.hidden_size, 1), np.float32
        )
        loaded[base + "shared_expert_gate.weight"] = np.zeros(
            (1, self.hidden_size), np.float32
        )
        expected = {name for name in self.tensor_shapes if name.startswith(prefix)}
        if set(loaded) != expected:
            raise ValueError(
                f"dense Qwen3.5 layer {index} adapted tensor inventory differs"
            )
        for name, value in loaded.items():
            if (
                value.shape != tuple(self.tensor_shapes[name])
                or not np.isfinite(value).all()
            ):
                raise ValueError(f"dense Qwen3.5 adapted tensor {name} is invalid")
            value.flags.writeable = False
        return loaded

    def project_logits(self, hidden):
        source = self._source_by_target.get("lm_head.weight")
        if source is None:
            source = self._source_by_target["model.embed_tokens.weight"]
        rows_per_chunk = max(1, self._PROJECTION_CHUNK_ELEMENTS // self.hidden_size)
        output = np.empty((*hidden.shape[:-1], self.vocab_size), dtype=np.float32)
        for start in range(0, self.vocab_size, rows_per_chunk):
            self._check_cancelled()
            end = min(self.vocab_size, start + rows_per_chunk)
            weights = self._read(source, (start, end))
            output[..., start:end] = hidden @ weights.T
            del weights
        return output


def file_identity(info):
    return (info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns)


class safe_tensor_reader:
    def __init__(self, path):
        self.path = path
        self.handle = None

    def __enter__(self):
        from safetensors import safe_open

        self.handle = safe_open(str(self.path), framework="pt", device="cpu")
        self.handle.__enter__()
        return self.handle

    def __exit__(self, exc_type, exc, tb):
        return self.handle.__exit__(exc_type, exc, tb)


def _float32_row(tensor):
    import torch

    if tensor.dtype not in (torch.float16, torch.bfloat16, torch.float32):
        raise ValueError("dense Qwen3.5 weights must use F16, BF16 or F32")
    array = tensor.to(dtype=torch.float32).contiguous().numpy().reshape(-1)
    if not np.isfinite(array).all():
        raise ValueError("dense Qwen3.5 contains nonfinite FP32 weights")
    return array


def load_dense_qwen35_text_decoder(
    directory,
    wrapper_config,
    *,
    max_weight_bytes,
    cancelled=None,
    max_context_tokens=8192,
):
    """Create a bounded-RAM decoder over the exact local text tensor inventory.

    Checkpoint payloads stay file-backed. Each forward reads one layer at a
    time; embeddings and output projection are sliced. Vision/MTP are omitted.
    """
    if (
        type(max_weight_bytes) is not int
        or not 0 < max_weight_bytes <= MAX_DENSE_SOURCE_BYTES
    ):
        raise ValueError("dense Qwen3.5 active-layer RAM limit exceeds its CPU ceiling")
    if cancelled is not None and not callable(cancelled):
        raise ValueError("dense Qwen3.5 cancellation must be callable")
    if type(max_context_tokens) is not int or not 1 <= max_context_tokens <= 8192:
        raise ValueError(
            "dense Qwen3.5 file-backed context limit is outside its RAM bound"
        )
    root_input = Path(directory)
    if root_input.is_symlink() or not root_input.is_dir():
        raise ValueError("dense Qwen3.5 checkpoint root must be a local directory")
    root = root_input.resolve(strict=True)
    from ...residency.nvme_storage import require_nvme_path

    require_nvme_path(root)
    index_path = root / "model.safetensors.index.json"
    if index_path.is_symlink() or not index_path.is_file():
        raise ValueError("dense Qwen3.5 requires a regular local SafeTensors index")
    with index_path.open("rb") as source:
        before = os.fstat(source.fileno())
        if not stat.S_ISREG(before.st_mode) or before.st_size > 64 * 1024**2:
            raise ValueError("dense Qwen3.5 SafeTensors index exceeds its byte limit")
        index_bytes = source.read(64 * 1024**2 + 1)
        after = os.fstat(source.fileno())
    current = index_path.stat()

    def path_identity(info):
        return (
            info.st_dev,
            info.st_ino,
            info.st_size,
            info.st_mtime_ns,
        )

    if (
        index_path.is_symlink()
        or file_identity(before) != file_identity(after)
        or path_identity(before) != path_identity(current)
    ):
        raise ValueError("dense Qwen3.5 SafeTensors index changed during reading")
    if len(index_bytes) > 64 * 1024**2:
        raise ValueError("dense Qwen3.5 SafeTensors index exceeds its byte limit")
    index = json.loads(
        index_bytes.decode("utf-8"),
        object_pairs_hook=_unique_json_object,
        parse_constant=_reject_nonfinite_json_number,
        parse_float=lambda value: finite_float(
            value, "dense Qwen3.5 metadata contains a non-finite number"
        ),
    )
    weight_map = index.get("weight_map") if type(index) is dict else None
    if type(weight_map) is not dict or any(
        type(k) is not str or type(v) is not str for k, v in weight_map.items()
    ):
        raise ValueError("invalid dense Qwen3.5 SafeTensors index")
    if (
        type(wrapper_config) is not dict
        or wrapper_config.get("model_type") != "qwen3_5"
        or wrapper_config.get("architectures") != ["Qwen3_5ForConditionalGeneration"]
    ):
        raise ValueError("exact dense Qwen3.5 wrapper identity required")
    text_config = wrapper_config.get("text_config")
    if type(text_config) is not dict or text_config.get("model_type") != "qwen3_5_text":
        raise ValueError("exact dense Qwen3.5 text identity required")
    tied = wrapper_config.get(
        "tie_word_embeddings", text_config.get("tie_word_embeddings", False)
    )
    if type(tied) is not bool:
        raise ValueError("dense Qwen3.5 tied embedding declaration must be boolean")
    _validate_dense_text_inventory_config(text_config)
    # Validate the complete execution configuration with the model's own
    # inventory-only constructor before planning or allocating checkpoint data.
    IndependentQwen35DenseTextDecoder(wrapper_config, {}, _inventory_only=True)
    required = _text_parameter_names(text_config, tied)
    optional = {"model.language_model.lm_head.weight"} if tied else set()
    head_aliases = {
        "lm_head.weight",
        "model.lm_head.weight",
        "model.language_model.lm_head.weight",
    } & set(weight_map)
    if len(head_aliases) > 1:
        raise ValueError(
            "dense Qwen3.5 checkpoint contains ambiguous output-head aliases"
        )
    missing = required - set(weight_map)
    if missing:
        raise ValueError(
            "dense Qwen3.5 text checkpoint is missing required tensors: "
            + ", ".join(sorted(missing)[:8])
        )
    allowed_extra = optional | {"model.lm_head.weight"}
    if tied:
        allowed_extra.add("lm_head.weight")
    unknown = {
        name
        for name in weight_map
        if name not in required
        and name not in allowed_extra
        and not name.startswith(("model.visual.", "mtp."))
    }
    if unknown:
        raise ValueError(
            "dense Qwen3.5 checkpoint contains unadmitted tensors: "
            + ", ".join(sorted(unknown)[:8])
        )
    selected = (
        set(required) | (optional & set(weight_map)) | (allowed_extra & set(weight_map))
    )
    # Derive the complete admitted FP32 footprint before asking SafeTensors
    # for any payload.  Header-only shapes prevent a corrupt index/shard from
    # causing an oversized tensor allocation before resident admission.
    expected_shapes = _text_parameter_shapes(text_config)
    source_names = {}
    for name in selected:
        if name in (
            "lm_head.weight",
            "model.lm_head.weight",
            "model.language_model.lm_head.weight",
        ):
            target = "lm_head.weight"
        elif name.startswith("model.language_model."):
            target = "model." + name[len("model.language_model.") :]
        else:
            raise ValueError("dense Qwen3.5 tensor name is not canonical")
        if target not in expected_shapes:
            raise ValueError("dense Qwen3.5 tensor is outside the decoder inventory")
        source_names[name] = target
    layer_bytes = {}
    for source, target in source_names.items():
        if target.startswith("model.layers."):
            layer = int(target.split(".", 3)[2])
            layer_bytes[layer] = (
                layer_bytes.get(layer, 0) + math.prod(expected_shapes[target]) * 4
            )
    if any(size * 3 > max_weight_bytes for size in layer_bytes.values()):
        raise MemoryError("dense Qwen3.5 active layer exceeds its RAM admission")
    locations = {}
    for name in selected:
        filename = weight_map[name]
        if Path(filename).name != filename or not filename.endswith(".safetensors"):
            raise ValueError("dense Qwen3.5 tensor shard path is not local")
        locations[name] = root / filename
    shards = tuple(dict.fromkeys(locations.values()))
    source_bytes = 0
    for shard in shards:
        if shard.is_symlink() or not shard.is_file():
            raise ValueError("dense Qwen3.5 shard must be a regular local file")
        info = shard.stat()
        if not stat.S_ISREG(info.st_mode):
            raise ValueError("dense Qwen3.5 shard must be a regular local file")
        source_bytes += info.st_size
        if source_bytes > MAX_DENSE_SOURCE_BYTES:
            raise ValueError(
                "dense Qwen3.5 selected shards exceed their source-byte ceiling"
            )
    from safetensors import safe_open

    for shard in shards:
        before = shard.stat()
        keys = [name for name, path in locations.items() if path == shard]
        with safe_open(str(shard), framework="pt", device="cpu") as handle:
            for name in keys:
                if cancelled is not None and cancelled():
                    raise InterruptedError("dense Qwen3.5 load cancelled")
                try:
                    tensor_slice = handle.get_slice(name)
                except Exception as exc:
                    raise ValueError(
                        "dense Qwen3.5 index points to a missing shard tensor"
                    ) from exc
                if tuple(tensor_slice.get_shape()) != tuple(
                    expected_shapes[source_names[name]]
                ):
                    raise ValueError(
                        "dense Qwen3.5 tensor shape differs from its exact config"
                    )
                if tensor_slice.get_dtype() not in ("F16", "BF16", "F32"):
                    raise ValueError(
                        "dense Qwen3.5 text weights must use F16, BF16 or F32"
                    )
        after = shard.stat()
        if shard.is_symlink() or file_identity(before) != file_identity(after):
            raise ValueError("dense Qwen3.5 shard changed during metadata admission")
    if cancelled is not None and cancelled():
        raise InterruptedError("dense Qwen3.5 load cancelled")

    inventory = IndependentQwen35DenseTextDecoder(
        wrapper_config, {}, _inventory_only=True
    )
    core_shapes = inventory.tensor_shapes
    store = _DenseQwen35LayerStore(
        root,
        locations,
        source_names,
        expected_shapes,
        core_shapes,
        text_config["layer_types"],
        text_config["hidden_size"],
        text_config["vocab_size"],
        max_layer_bytes=max_weight_bytes,
        max_context_tokens=max_context_tokens,
        tied_embeddings=tied,
        cancelled=cancelled,
    )
    return IndependentQwen35DenseTextDecoder(
        wrapper_config, {}, _copy_weights=False, _weight_store=store
    )
