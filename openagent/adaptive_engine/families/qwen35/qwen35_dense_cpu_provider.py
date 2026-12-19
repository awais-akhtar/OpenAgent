"""CPU-only, disk-backed serving for the local dense Qwen3.5 checkpoint.

The exact Transformers implementation uses Accelerate's disk offload when
available; text can fall back to a bounded layerwise NumPy decoder. This is a
separate identity from Qwen3.5 MoE publisher execution. Vision and MTP require
the exact local Transformers implementation and disk-offload support.
"""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import nullcontext
from hashlib import sha256
import importlib.util
import json
from ...engine_checks import canonical_json_bytes
import math
import os
from pathlib import Path
from queue import Empty
import sys
import threading
import time

import numpy as np

from ....infrastructure.util.numbers import finite_float
from ...engine_checks import env_clamped_int

from ....model_gateway import (
    BaseProvider,
    _LocalInferenceAdmission,
    ModelResult,
    ProviderConfigurationError,
    ProviderUnavailableError,
    StreamChunk,
    _StopStringFilter,
    _olmoe_stop_strings,
    _trim_at_stop_string,
    provider_request_options,
)


def _reject_nonfinite_json_number(value):
    raise ValueError("Qwen3.5 metadata contains a non-finite number")


class Qwen35DenseCPUProvider(BaseProvider):
    """Serve only the exact local dense Qwen3.5 conditional-generation model."""

    id = "qwen35-dense-direct"
    label = "Qwen3.5 Dense CPU"
    local = True
    network = False
    default_model = "Qwen3.5-0.8B-local"
    privacy_warning = "Loads the exact local Qwen3.5 dense checkpoint on CPU; no remote model files are used."

    MAX_CONTEXT_TOKENS = 8192
    MAX_OUTPUT_TOKENS = 512
    MAX_CHECKPOINT_BYTES = 3 * 1024**3
    MAX_RESIDENT_ESTIMATE_BYTES = 8 * 1024**3
    MAX_CONFIG_BYTES = 8 * 1024**2
    MAX_INDEX_BYTES = 64 * 1024**2
    MAX_TOKENIZER_METADATA_BYTES = 128 * 1024**2
    MAX_TRANSFORMERS_SOURCE_BYTES = 16 * 1024**2
    MAX_INDEX_TENSORS = 100_000
    MAX_TEXT_LAYERS = 512
    STREAM_TEARDOWN_SECONDS = 60.0

    @staticmethod
    def _unique_json_object(pairs):
        value = {}
        for key, item in pairs:
            if key in value:
                raise ValueError("Qwen3.5 metadata JSON contains a duplicate key")
            value[key] = item
        return value

    @classmethod
    def _read_bounded_json(cls, path: Path, limit: int):
        with path.open("rb") as source:
            payload = source.read(limit + 1)
        if len(payload) > limit:
            raise ValueError("Qwen3.5 metadata exceeds its admitted byte limit")
        return json.loads(
            payload.decode("utf-8"),
            object_pairs_hook=cls._unique_json_object,
            parse_constant=_reject_nonfinite_json_number,
            parse_float=lambda value: finite_float(
                value, "Qwen3.5 metadata contains a non-finite number"
            ),
        )

    @classmethod
    def _require_tokenizer_matches(cls, root: Path, processor) -> None:
        """Every ID the tokenizer can produce must exist in the checkpoint.

        Publisher checkpoints pad the embedding table beyond the tokenizer, and
        the tokenizer's chat end token differs from the checkpoint's base end
        token, so neither pair is required to be equal.
        """
        config = cls._read_bounded_json(root / "config.json", cls.MAX_CONFIG_BYTES)
        text = config.get("text_config") if type(config) is dict else None
        vocab = text.get("vocab_size") if type(text) is dict else None
        tokenizer = getattr(processor, "tokenizer", None)
        try:
            known = len(tokenizer)
        except TypeError:
            known = 0
        if type(vocab) is not int or not 0 < known <= vocab:
            raise ProviderConfigurationError(
                "Qwen3.5 tokenizer vocabulary does not fit the admitted text checkpoint."
            )

        def known_ids(value) -> bool:
            values = value if type(value) in (list, tuple) else (value,)
            return 0 < len(values) <= 16 and all(
                type(item) is int and 0 <= item < known for item in values
            )

        if not (
            known_ids(text.get("eos_token_id"))
            and known_ids(getattr(tokenizer, "eos_token_id", None))
        ):
            raise ProviderConfigurationError(
                "Qwen3.5 end-of-sequence IDs are unknown to the admitted tokenizer."
            )

    def __init__(self) -> None:
        configured = os.environ.get("OPENAGENT_QWEN35_DENSE_MODEL_DIR", "").strip()
        bundled = Path(__file__).resolve().parents[4] / "models" / "qwen3.5-0.8b"
        self.model_path = configured or (str(bundled) if bundled.is_dir() else "")
        self.default_model = Path(self.model_path).name or type(self).default_model
        self.max_context_tokens = env_clamped_int(
            "OPENAGENT_QWEN35_DENSE_CONTEXT", 4096, 256, self.MAX_CONTEXT_TOKENS
        )
        self.max_output_tokens = env_clamped_int(
            "OPENAGENT_QWEN35_DENSE_MAX_OUTPUT", 128, 1, self.MAX_OUTPUT_TOKENS
        )
        backend = (
            os.environ.get("OPENAGENT_QWEN35_DENSE_BACKEND", "file-backed")
            .strip()
            .lower()
        )
        if backend != "file-backed":
            raise ValueError(
                "Qwen3.5 dense serving requires OPENAGENT_QWEN35_DENSE_BACKEND=file-backed; "
                "resident Transformers loading is not admitted"
            )
        # Keep the complete checkpoint on local storage and use the layerwise
        # SafeTensors reader. Never silently switch to from_pretrained(), which
        # materializes the full dense model in process RAM.
        self._file_backed_requested = True
        self._lock = threading.RLock()
        self._admission = _LocalInferenceAdmission(max_waiting=32)
        self._model = None
        self._processor = None
        self._torch = None
        self._numpy_mode = False
        self._mtp_ready = False
        self._mtp_unavailable_reason = "MTP is not configured for this owner"
        self._artifact_signature = None
        self._identity_state = None
        self._quarantined = False

    def _inventory(self) -> tuple[Path, tuple[Path, ...], int] | None:
        if not self.model_path:
            return None
        configured_root = Path(self.model_path).expanduser()
        if configured_root.is_symlink():
            return None
        root = configured_root.resolve(strict=True)
        if not root.is_dir():
            return None
        from ...residency.nvme_storage import require_nvme_path

        require_nvme_path(root)
        required_limits = {
            "config.json": self.MAX_CONFIG_BYTES,
            "model.safetensors.index.json": self.MAX_INDEX_BYTES,
            "tokenizer.json": self.MAX_TOKENIZER_METADATA_BYTES,
            "tokenizer_config.json": self.MAX_TOKENIZER_METADATA_BYTES,
            "preprocessor_config.json": self.MAX_CONFIG_BYTES,
        }
        for name, limit in required_limits.items():
            path = root / name
            if path.is_symlink() or not path.is_file() or path.stat().st_size > limit:
                return None
        config = self._read_bounded_json(root / "config.json", self.MAX_CONFIG_BYTES)
        if (
            type(config) is not dict
            or config.get("model_type") != "qwen3_5"
            or config.get("architectures") != ["Qwen3_5ForConditionalGeneration"]
        ):
            return None
        text = config.get("text_config")
        vision = config.get("vision_config")
        if (
            type(text) is not dict
            or text.get("model_type") != "qwen3_5_text"
            or type(vision) is not dict
            or vision.get("model_type") != "qwen3_5"
        ):
            return None
        hidden = text.get("hidden_size")
        vocab = text.get("vocab_size")
        layers = text.get("num_hidden_layers")
        heads = text.get("num_attention_heads")
        key_value_heads = text.get("num_key_value_heads")
        max_positions = text.get("max_position_embeddings")
        dimension_limits = (
            (hidden, 65_536),
            (vocab, 1_000_000),
            (layers, self.MAX_TEXT_LAYERS),
            (heads, 4_096),
            (key_value_heads, 4_096),
            (max_positions, 2**31 - 1),
        )
        if any(
            type(value) is not int or not 0 < value <= maximum
            for value, maximum in dimension_limits
        ):
            return None
        mtp_layers = text.get("mtp_num_hidden_layers", 0)
        if type(mtp_layers) is not int or not 0 <= mtp_layers <= 4:
            return None
        if (
            hidden % heads
            or heads % key_value_heads
            or (hidden // heads) % 2
            or self.max_context_tokens > max_positions
        ):
            return None
        layer_types = text.get("layer_types")
        intermediate = text.get("intermediate_size")
        head_dim = text.get("head_dim", hidden // heads)
        if (
            type(layer_types) is not list
            or len(layer_types) != layers
            or any(
                kind not in ("full_attention", "linear_attention")
                for kind in layer_types
            )
            or type(intermediate) is not int
            or not 0 < intermediate <= 524_288
            or type(head_dim) is not int
            or not 0 < head_dim <= 8_192
        ):
            return None
        linear_geometry = tuple(
            text.get(name)
            for name in (
                "linear_num_key_heads",
                "linear_key_head_dim",
                "linear_num_value_heads",
                "linear_value_head_dim",
                "linear_conv_kernel_dim",
            )
        )
        if linear_layers := sum(kind == "linear_attention" for kind in layer_types):
            linear_limits = (4_096, 8_192, 4_096, 8_192, 512)
            if any(
                type(value) is not int or not 0 < value <= maximum
                for value, maximum in zip(linear_geometry, linear_limits)
            ):
                return None
        index = self._read_bounded_json(
            root / "model.safetensors.index.json", self.MAX_INDEX_BYTES
        )
        weight_map = index.get("weight_map") if type(index) is dict else None
        if (
            type(weight_map) is not dict
            or not weight_map
            or len(weight_map) > self.MAX_INDEX_TENSORS
            or any(
                type(name) is not str or type(filename) is not str
                for name, filename in weight_map.items()
            )
        ):
            return None
        shard_names = sorted(set(weight_map.values()))
        shards = []
        total = 0
        for name in shard_names:
            if (
                type(name) is not str
                or Path(name).name != name
                or not name.endswith(".safetensors")
            ):
                return None
            path = root / name
            if path.is_symlink() or not path.is_file():
                return None
            total += path.stat().st_size
            shards.append(path)
        if total <= 0 or total > self.MAX_CHECKPOINT_BYTES:
            return None
        # Bound auxiliary vision dimensions before they reach framework model
        # construction. Exact tensor compatibility is checked by the loader.
        for name, maximum in (
            ("hidden_size", 16_384),
            ("intermediate_size", 131_072),
            ("num_hidden_layers", 256),
            ("num_attention_heads", 1_024),
            ("num_heads", 1_024),
            ("depth", 256),
            ("patch_size", 512),
            ("temporal_patch_size", 64),
            ("spatial_merge_size", 64),
            ("out_hidden_size", 65_536),
        ):
            value = vision.get(name)
            if value is not None and (
                type(value) is not int or not 0 < value <= maximum
            ):
                return None
        # File-backed decoders keep one active text or vision layer in RAM;
        # KV, image activations, and bounded attention scratch remain resident.
        full_layers = sum(kind == "full_attention" for kind in layer_types)
        context = self.max_context_tokens
        kv_bytes = (
            context * (full_layers + mtp_layers) * 2 * key_value_heads * head_dim * 4
        )
        if linear_layers:
            key_heads, key_dim, value_heads, value_dim, kernel = linear_geometry
            linear_state_bytes = (
                linear_layers
                * 4
                * (
                    (2 * key_heads * key_dim + value_heads * value_dim) * kernel
                    + value_heads * key_dim * value_dim
                )
            )
        else:
            linear_state_bytes = 0
        attention_scratch = 64 * heads * context * 4 * 3
        activation_scratch = context * (hidden + 3 * intermediate) * 4
        active_layer_fp32 = 0
        full_attention_layer_fp32 = 0
        for kind in layer_types:
            layer_bytes = 4 * (3 * hidden * intermediate + 2 * hidden)
            if kind == "full_attention":
                layer_bytes += 4 * (
                    2 * heads * head_dim * hidden
                    + 2 * key_value_heads * head_dim * hidden
                    + hidden * heads * head_dim
                    + 2 * head_dim
                )
                full_attention_layer_fp32 = max(full_attention_layer_fp32, layer_bytes)
            else:
                key_heads, key_dim, value_heads, value_dim, kernel = linear_geometry
                width = 2 * key_heads * key_dim + value_heads * value_dim
                layer_bytes += 4 * (
                    width * kernel
                    + width * hidden
                    + value_heads * value_dim * hidden
                    + 2 * value_heads * hidden
                    + hidden * value_heads * value_dim
                    + 2 * value_heads
                    + value_dim
                )
            active_layer_fp32 = max(active_layer_fp32, layer_bytes)
        if mtp_layers:
            active_layer_fp32 = max(
                active_layer_fp32,
                full_attention_layer_fp32
                or 4
                * (
                    3 * hidden * intermediate
                    + 2 * hidden
                    + 2 * heads * head_dim * hidden
                    + 2 * key_value_heads * head_dim * hidden
                    + hidden * heads * head_dim
                    + 2 * head_dim
                ),
            )
        if vision.get("depth", 0):
            vision_hidden = vision.get("hidden_size")
            vision_intermediate = vision.get("intermediate_size")
            if type(vision_hidden) is not int or type(vision_intermediate) is not int:
                return None  # a vision tower without its widths is not admitted
            vision_layer_fp32 = 4 * (
                4 * vision_hidden * vision_hidden
                + 2 * vision_hidden * vision_intermediate
                + 2 * vision_hidden
            )
            active_layer_fp32 = max(active_layer_fp32, vision_layer_fp32)
        weights_peak = (
            3 * active_layer_fp32 if self._file_backed_requested else 3 * total
        )
        resident_estimate = (
            weights_peak
            + 1024**3
            + kv_bytes
            + linear_state_bytes
            + attention_scratch
            + activation_scratch
        )
        if resident_estimate > self.MAX_RESIDENT_ESTIMATE_BYTES:
            return None
        return root, tuple(shards), total

    @staticmethod
    def _transformers_dense_model_available() -> bool:
        try:
            transformers = importlib.util.find_spec("transformers")
            locations = getattr(transformers, "submodule_search_locations", None)
            if not locations:
                return False
            return any(
                (
                    module := Path(location)
                    / "models"
                    / "qwen3_5"
                    / "modeling_qwen3_5.py"
                ).is_file()
                and module.stat().st_size
                <= Qwen35DenseCPUProvider.MAX_TRANSFORMERS_SOURCE_BYTES
                and "class Qwen3_5ForConditionalGeneration"
                in module.read_text(encoding="utf-8")
                for location in locations
            )
        except (ImportError, OSError, UnicodeError, ValueError, TypeError):
            return False

    def supports_vision(self) -> bool:
        if not self._transformers_disk_offload_available():
            return False
        try:
            return importlib.util.find_spec("PIL") is not None
        except (ImportError, OSError, ValueError, TypeError):
            return False

    @classmethod
    def _transformers_disk_offload_available(cls) -> bool:
        """Require exact Transformers and Accelerate before enabling lazy CPU loads."""
        if not cls._transformers_dense_model_available():
            return False
        try:
            return importlib.util.find_spec("accelerate") is not None
        except (ImportError, ValueError, TypeError):
            return False

    @staticmethod
    def _disk_offload_folder(root: Path, identity: str) -> Path:
        """Use an identity-bound, NVMe-local Accelerate offload directory."""
        base = root.parent / ".openagent-offload"
        if base.is_symlink():
            raise ProviderConfigurationError(
                "Qwen3.5 offload root cannot be a symbolic link"
            )
        base.mkdir(parents=True, exist_ok=True)
        base = base.resolve(strict=True)
        if base.parent != root.parent:
            raise ProviderConfigurationError(
                "Qwen3.5 offload root escaped checkpoint storage"
            )
        from ...residency.nvme_storage import require_nvme_path

        require_nvme_path(base)
        target = base / ("qwen35-" + identity[:32])
        if target.is_symlink():
            raise ProviderConfigurationError(
                "Qwen3.5 offload directory cannot be a symbolic link"
            )
        target.mkdir(exist_ok=True)
        target = target.resolve(strict=True)
        if target.parent != base or not target.is_dir():
            raise ProviderConfigurationError(
                "Qwen3.5 offload directory escaped its storage root"
            )
        marker = target / ".openagent-offload.json"
        complete = target / ".openagent-offload.complete"
        expected = json.dumps(
            {"format": "qwen35-disk-offload-v1", "identity": identity},
            sort_keys=True,
            separators=(",", ":"),
        )
        if marker.exists():
            if (
                marker.is_symlink()
                or not marker.is_file()
                or marker.read_text(encoding="utf-8") != expected
            ):
                raise ProviderConfigurationError(
                    "Qwen3.5 offload directory identity differs"
                )
            if complete.is_symlink() or (complete.exists() and not complete.is_file()):
                raise ProviderConfigurationError(
                    "Qwen3.5 offload completion marker is invalid"
                )
            if complete.exists() and complete.read_text(encoding="ascii") != identity:
                raise ProviderConfigurationError(
                    "Qwen3.5 offload completion identity differs"
                )
            if not complete.exists():
                # The identity marker owns this app-managed folder. A previous
                # cancelled/crashed load may have left partial flat offload
                # files; remove only regular files in this exact owned folder
                # before allowing Accelerate to rebuild its index and weights.
                for path in target.iterdir():
                    if path == marker:
                        continue
                    if path.is_symlink() or not path.is_file():
                        raise ProviderConfigurationError(
                            "Qwen3.5 incomplete offload directory contains an unsafe entry"
                        )
                    path.unlink()
            if complete.exists():
                for path in target.iterdir():
                    if path.is_symlink() or not (path.is_file() or path.is_dir()):
                        raise ProviderConfigurationError(
                            "Qwen3.5 offload directory contains an unsafe entry"
                        )
        else:
            if any(target.iterdir()):
                raise ProviderConfigurationError(
                    "Qwen3.5 offload directory contains unowned files"
                )
            marker.write_text(expected, encoding="utf-8")
        return target

    @staticmethod
    def _mark_disk_offload_complete(folder: Path, identity: str) -> None:
        """Publish completion only after Accelerate has emitted a valid disk map."""
        marker = folder / ".openagent-offload.json"
        complete = folder / ".openagent-offload.complete"
        expected = json.dumps(
            {"format": "qwen35-disk-offload-v1", "identity": identity},
            sort_keys=True,
            separators=(",", ":"),
        )
        if (
            folder.is_symlink()
            or marker.is_symlink()
            or not folder.is_dir()
            or not marker.is_file()
            or marker.read_text(encoding="utf-8") != expected
        ):
            raise ProviderConfigurationError(
                "Qwen3.5 offload ownership changed during loading"
            )
        for path in folder.iterdir():
            if path.is_symlink() or not (path.is_file() or path.is_dir()):
                raise ProviderConfigurationError(
                    "Qwen3.5 offload output contains an unsafe entry"
                )
        temporary = folder / ".openagent-offload.complete.tmp"
        if temporary.exists() or temporary.is_symlink():
            raise ProviderConfigurationError(
                "Qwen3.5 offload completion publication is already in progress"
            )
        temporary.write_text(identity, encoding="ascii")
        os.replace(temporary, complete)

    @staticmethod
    def _transformers_mtp_generation_available() -> bool:
        try:
            package = importlib.util.find_spec("transformers")
            locations = getattr(package, "submodule_search_locations", None)
            if not locations:
                return False
            for location in locations:
                root = Path(location)
                required = {
                    root / "generation" / "configuration_utils.py": ("use_mtp",),
                    root / "generation" / "utils.py": ("MTPCandidateGenerator",),
                    root / "generation" / "candidate_generator.py": (
                        "class MTPCandidateGenerator",
                    ),
                    root / "modeling_layers.py": ("class MtpModel", "get_mtp_config"),
                }
                if any(
                    not path.is_file() or path.stat().st_size > 8 * 1024**2
                    for path in required
                ):
                    continue
                if all(
                    all(
                        marker in path.read_text(encoding="utf-8") for marker in markers
                    )
                    for path, markers in required.items()
                ):
                    return True
            return False
        except (ImportError, OSError, UnicodeError, ValueError, TypeError):
            return False

    def available(self) -> bool:
        try:
            inventory = self._inventory()
            if not inventory:
                return False
            if not all(
                importlib.util.find_spec(name) is not None
                for name in ("torch", "transformers", "tokenizers")
            ):
                return False
            # Only the file-backed layerwise reader is admitted (__init__ rejects
            # every other backend), so SafeTensors is the sole extra dependency;
            # PIL is a vision-only requirement checked by supports_vision().
            return importlib.util.find_spec("safetensors") is not None
        except (ImportError, OSError, UnicodeError, ValueError, TypeError, KeyError):
            return False

    def generation_vocab_size(self) -> int:
        inventory = self._inventory()
        if inventory is None:
            raise ProviderConfigurationError(
                "The configured Qwen3.5 checkpoint is not admitted."
            )
        root, _, _ = inventory
        config = self._read_bounded_json(root / "config.json", self.MAX_CONFIG_BYTES)
        size = config["text_config"].get("vocab_size")
        if type(size) is not int or size <= 0:
            raise ProviderConfigurationError(
                "The admitted Qwen3.5 checkpoint has no valid vocabulary size."
            )
        return size

    def cache_identity(self) -> str:
        try:
            inventory = self._inventory()
            if inventory is None:
                return "qwen35-dense-unavailable:" + self.model_path
            root, shards, _ = inventory
            required_paths = (
                root / "config.json",
                root / "model.safetensors.index.json",
                root / "tokenizer.json",
                root / "tokenizer_config.json",
                root / "preprocessor_config.json",
                *shards,
            )
            optional_paths = tuple(
                root / name
                for name in (
                    "chat_template.jinja",
                    "video_preprocessor_config.json",
                    "vocab.json",
                    "merges.txt",
                    "generation_config.json",
                    "processor_config.json",
                    "special_tokens_map.json",
                    "added_tokens.json",
                )
            )
            paths = required_paths + tuple(
                path for path in optional_paths if path.exists() or path.is_symlink()
            )

            def signature():
                records = []
                for path in required_paths + optional_paths:
                    if (
                        path in optional_paths
                        and not path.exists()
                        and not path.is_symlink()
                    ):
                        records.append((str(path), None))
                        continue
                    if path.is_symlink():
                        raise ValueError(
                            "Qwen3.5 identity files must not be symbolic links"
                        )
                    resolved = path.resolve(strict=True)
                    resolved.relative_to(root)
                    info = resolved.stat()
                    if not resolved.is_file():
                        raise ValueError(
                            "Qwen3.5 identity entries must be regular files"
                        )
                    records.append(
                        (
                            str(resolved),
                            info.st_size,
                            info.st_mtime_ns,
                            info.st_ctime_ns,
                            info.st_ino,
                        )
                    )
                return tuple(records)

            before = signature()
            settings = (
                self.default_model,
                self.max_context_tokens,
                self.max_output_tokens,
                self._file_backed_requested,
            )
            with self._lock:
                cached = self._identity_state
                if cached is not None and cached[0] == before and cached[1] == settings:
                    return cached[2]
                digests = []
                for path in paths:
                    digest = sha256()
                    with path.open("rb") as stream:
                        for block in iter(lambda: stream.read(1024 * 1024), b""):
                            digest.update(block)
                    digests.append(digest.hexdigest())
                after = signature()
                if after != before:
                    self._identity_state = None
                    return "qwen35-dense-changing:" + str(root)
                identity = sha256(
                    canonical_json_bytes(
                        {
                            "model": settings[0],
                            "context": settings[1],
                            "output": settings[2],
                            "file_backed": settings[3],
                            "files": before,
                            "sha256": digests,
                        },
                        allow_nan=True,
                    )
                ).hexdigest()
                self._identity_state = (before, settings, identity)
                return identity
        except (OSError, UnicodeError, ValueError, TypeError, KeyError):
            return "qwen35-dense-unavailable:" + self.model_path

    def _load(self, cancelled=None) -> None:
        if cancelled is not None and cancelled():
            raise InterruptedError("Qwen3.5 CPU request cancelled before model loading")
        if self._quarantined:
            raise ProviderUnavailableError(
                "The Qwen3.5 CPU owner was quarantined after an unresponsive stream worker."
            )
        if self._model is not None:
            if self.cache_identity() == self._artifact_signature:
                return
            self._model = None
            self._processor = None
            self._torch = None
            self._numpy_mode = False
            self._mtp_ready = False
            self._mtp_unavailable_reason = "MTP owner was retired"
            self._artifact_signature = None
        inventory = self._inventory()
        if inventory is None:
            raise ProviderConfigurationError(
                "The configured Qwen3.5 dense CPU checkpoint failed exact local admission."
            )
        root, shards, _ = inventory
        admitted_identity = self.cache_identity()
        try:
            import torch

            if self._transformers_disk_offload_available():
                from types import SimpleNamespace
                from transformers import AutoTokenizer
                from transformers.models.qwen3_5.modeling_qwen3_5 import (
                    Qwen3_5ForConditionalGeneration,
                )

                if importlib.util.find_spec("PIL") is not None:
                    from transformers import AutoProcessor

                    processor = AutoProcessor.from_pretrained(
                        str(root),
                        local_files_only=True,
                        trust_remote_code=False,
                    )
                else:
                    tokenizer = AutoTokenizer.from_pretrained(
                        str(root),
                        local_files_only=True,
                        trust_remote_code=False,
                    )
                    processor = SimpleNamespace(
                        tokenizer=tokenizer,
                        apply_chat_template=tokenizer.apply_chat_template,
                    )
                self._require_tokenizer_matches(root, processor)
                if cancelled is not None and cancelled():
                    raise InterruptedError(
                        "Qwen3.5 CPU request cancelled after processor loading"
                    )
                offload_folder = self._disk_offload_folder(root, admitted_identity)
                model = Qwen3_5ForConditionalGeneration.from_pretrained(
                    str(root),
                    local_files_only=True,
                    trust_remote_code=False,
                    torch_dtype=torch.float32,
                    low_cpu_mem_usage=True,
                    device_map={"": "disk"},
                    offload_folder=str(offload_folder),
                    offload_state_dict=True,
                )
                if cancelled is not None and cancelled():
                    raise InterruptedError(
                        "Qwen3.5 CPU request cancelled after model loading"
                    )
                model.eval()
                device_map = getattr(model, "hf_device_map", None)
                if (
                    not isinstance(device_map, dict)
                    or not device_map
                    or any(device != "disk" for device in device_map.values())
                    or any(
                        parameter.device.type != "meta"
                        or parameter.dtype != torch.float32
                        for parameter in model.parameters()
                    )
                ):
                    raise ProviderConfigurationError(
                        "Qwen3.5 CPU disk offload did not place every weight on the admitted NVMe-backed tier."
                    )
                self._mark_disk_offload_complete(offload_folder, admitted_identity)
                numpy_mode = False
                mtp_ready, mtp_reason = self._configure_transformers_mtp(model, root)
            else:
                from types import SimpleNamespace
                from transformers import AutoTokenizer
                from .qwen35_dense_numpy import load_dense_qwen35_text_decoder

                processor = SimpleNamespace(
                    tokenizer=AutoTokenizer.from_pretrained(
                        str(root), local_files_only=True, trust_remote_code=False
                    )
                )
                self._require_tokenizer_matches(root, processor)
                if cancelled is not None and cancelled():
                    raise InterruptedError(
                        "Qwen3.5 CPU request cancelled after tokenizer loading"
                    )
                model = load_dense_qwen35_text_decoder(
                    root,
                    self._read_bounded_json(
                        root / "config.json", self.MAX_CONFIG_BYTES
                    ),
                    max_weight_bytes=self.MAX_RESIDENT_ESTIMATE_BYTES - 2 * 1024**3,
                    max_context_tokens=self.max_context_tokens,
                    cancelled=cancelled,
                )
                numpy_mode = True
                mtp_ready, mtp_reason = (
                    False,
                    "MTP is unavailable in the NumPy CPU decoder",
                )
            if cancelled is not None and cancelled():
                raise InterruptedError(
                    "Qwen3.5 CPU request cancelled before residency publication"
                )
        except ProviderConfigurationError:
            raise
        except InterruptedError:
            raise
        except Exception as exc:
            raise ProviderUnavailableError(
                f"The local Qwen3.5 dense CPU model could not load: {exc}"
            ) from exc
        # Refuse to publish the resident owner if the checkpoint changed while
        # its tensors were being materialized.
        current = self._inventory()
        if (
            current is None
            or current[0] != root
            or current[1] != shards
            or self.cache_identity() != admitted_identity
        ):
            del model
            del processor
            raise ProviderConfigurationError(
                "Qwen3.5 checkpoint inventory changed while loading."
            )
        self._torch, self._processor, self._model = torch, processor, model
        self._numpy_mode = numpy_mode
        self._mtp_ready = mtp_ready
        self._mtp_unavailable_reason = mtp_reason
        self._artifact_signature = admitted_identity

    def _configure_transformers_mtp(self, model, root: Path) -> tuple[bool, str]:
        """Bind the exact local full-attention MTP tensors to HF assisted decode."""
        if not self._mtp_present():
            return False, "checkpoint has no MTP tensors"
        if not self._transformers_mtp_generation_available():
            return False, "installed Transformers has no MTP assisted-generation API"
        try:
            wrapper = self._read_bounded_json(
                root / "config.json", self.MAX_CONFIG_BYTES
            )
            text = wrapper["text_config"]
            count = text.get("mtp_num_hidden_layers")
            if type(count) is not int or not 1 <= count <= 4:
                return False, "checkpoint MTP layer count is not admitted"
            index = self._read_bounded_json(
                root / "model.safetensors.index.json", self.MAX_INDEX_BYTES
            )
            weight_map = index.get("weight_map") if type(index) is dict else None
            if type(weight_map) is not dict:
                return False, "checkpoint MTP index is invalid"
            required = {
                "mtp.fc.weight",
                "mtp.norm.weight",
                "mtp.pre_fc_norm_embedding.weight",
                "mtp.pre_fc_norm_hidden.weight",
            }
            layer_types = []
            for layer in range(count):
                prefix = f"mtp.layers.{layer}."
                required.update(
                    prefix + name
                    for name in (
                        "input_layernorm.weight",
                        "post_attention_layernorm.weight",
                        "mlp.gate_proj.weight",
                        "mlp.up_proj.weight",
                        "mlp.down_proj.weight",
                        "self_attn.q_proj.weight",
                        "self_attn.k_proj.weight",
                        "self_attn.v_proj.weight",
                        "self_attn.o_proj.weight",
                        "self_attn.q_norm.weight",
                        "self_attn.k_norm.weight",
                    )
                )
                if prefix + "self_attn.q_proj.weight" not in weight_map:
                    return (
                        False,
                        "checkpoint MTP layer is not the admitted full-attention type",
                    )
                layer_types.append("full_attention")
            mtp_names = {name for name in weight_map if name.startswith("mtp.")}
            declared_types = text.get("mtp_layer_types")
            if mtp_names != required or (
                declared_types is not None
                and (type(declared_types) is not list or declared_types != layer_types)
            ):
                return (
                    False,
                    "checkpoint MTP tensor inventory or layer schedule is not exact",
                )
            text_config = model.config.get_text_config()
            text_config.num_mtp_layers = count
            text_config.mtp_layer_types = layer_types
            mtp_config = model.config.get_mtp_config()
            if (
                getattr(mtp_config, "num_hidden_layers", None) != count
                or list(getattr(mtp_config, "layer_types", ())) != layer_types
            ):
                return (
                    False,
                    "installed Transformers produced a mismatched MTP layer contract",
                )
            return True, ""
        except (AttributeError, KeyError, OSError, TypeError, ValueError):
            return (
                False,
                "installed Transformers cannot bind the checkpoint MTP contract",
            )

    def _request_limit(self, requested: int | None) -> int:
        if requested is None:
            return self.max_output_tokens
        if type(requested) is not int or requested <= 0:
            raise ValueError("max_output_tokens must be a positive integer")
        return min(requested, self.max_output_tokens)

    def _locked_steps(self, steps, model):
        """Yield from *steps*, holding the provider lock only while each step computes."""
        while True:
            with self._lock:
                if self._model is not model:
                    raise ProviderUnavailableError(
                        "Qwen3.5 provider was closed or reloaded during the stream"
                    )
                try:
                    value = next(steps)
                except StopIteration:
                    return
            yield value

    def _require_current_artifact(self, admitted_signature: str | None) -> None:
        if admitted_signature is None or self.cache_identity() != admitted_signature:
            raise ProviderConfigurationError(
                "The local Qwen3.5 checkpoint changed during the active request."
            )

    def _processor_messages(self, messages, image=None):
        prepared = []
        image_inserted = False
        for item in messages:
            if type(item) is not dict or type(item.get("role")) is not str:
                raise ValueError("Qwen3.5 messages require role/content objects")
            role = item["role"]
            content = item.get("content", "")
            if type(content) is not str:
                raise ValueError("Qwen3.5 text messages must contain text")
            if image is not None and role == "user" and not image_inserted:
                prepared.append(
                    {
                        "role": role,
                        "content": [
                            {"type": "image", "image": image},
                            {"type": "text", "text": content},
                        ],
                    }
                )
                image_inserted = True
            else:
                prepared.append({"role": role, "content": content})
        if image is not None and not image_inserted:
            prepared.append(
                {
                    "role": "user",
                    "content": [
                        {"type": "image", "image": image},
                        {"type": "text", "text": "Describe the attached image."},
                    ],
                }
            )
        return prepared

    def _prepare_inputs(self, messages, image=None, *, cancelled=None):
        if cancelled is not None and cancelled():
            raise InterruptedError("Qwen3.5 request cancelled before preprocessing")
        if self._numpy_mode:
            if image is not None:
                raise ProviderUnavailableError(
                    "Qwen3.5 CPU vision requires the compatible local Transformers vision implementation."
                )
            token_ids = self._processor.tokenizer.apply_chat_template(
                self._processor_messages(messages),
                tokenize=True,
                add_generation_prompt=True,
            )
            input_ids = np.asarray(token_ids)
            if input_ids.dtype.kind not in "iu":
                raise ValueError("Qwen3.5 tokenizer returned non-integer prompt IDs")
            input_ids = input_ids.astype(np.int64, copy=False)
            if input_ids.ndim == 2 and input_ids.shape[0] == 1:
                input_ids = input_ids[0]
            if input_ids.ndim != 1 or not input_ids.size:
                raise ValueError(
                    "Qwen3.5 CPU route admits one non-empty prompt at a time"
                )
            prompt_tokens = int(input_ids.size)
            if prompt_tokens > self.max_context_tokens:
                raise ProviderConfigurationError(
                    "Qwen3.5 prompt exceeds the configured CPU context limit"
                )
            if cancelled is not None and cancelled():
                raise InterruptedError(
                    "Qwen3.5 request cancelled after prompt preprocessing"
                )
            return input_ids, prompt_tokens
        if image is None:
            inputs = self._processor.apply_chat_template(
                self._processor_messages(messages),
                tokenize=True,
                add_generation_prompt=True,
                return_dict=True,
                return_tensors="pt",
            )
        else:
            from io import BytesIO
            from PIL import Image

            try:
                with Image.open(BytesIO(image)) as decoded:
                    decoded.verify()
                with Image.open(BytesIO(image)) as decoded:
                    if (
                        decoded.width <= 0
                        or decoded.height <= 0
                        or decoded.width * decoded.height > 16_000_000
                    ):
                        raise ValueError(
                            "Qwen3.5 image dimensions exceed the 16 megapixel CPU admission limit"
                        )
                    decoded.load()
                    rgb = decoded.convert("RGB")
            except ValueError:
                raise
            except Exception as exc:
                raise ValueError(
                    "Qwen3.5 image bytes are not a supported local image"
                ) from exc
            if cancelled is not None and cancelled():
                raise InterruptedError("Qwen3.5 request cancelled after image decoding")
            inputs = self._processor.apply_chat_template(
                self._processor_messages(messages, rgb),
                tokenize=True,
                add_generation_prompt=True,
                return_dict=True,
                return_tensors="pt",
            )
        if cancelled is not None and cancelled():
            raise InterruptedError(
                "Qwen3.5 request cancelled after prompt preprocessing"
            )
        input_ids = inputs.get("input_ids")
        if input_ids is None or input_ids.ndim != 2 or input_ids.shape[0] != 1:
            raise ValueError("Qwen3.5 CPU route admits one non-empty prompt at a time")
        prompt_tokens = int(input_ids.shape[1])
        if prompt_tokens <= 0 or prompt_tokens > self.max_context_tokens:
            raise ProviderConfigurationError(
                "Qwen3.5 prompt exceeds the configured CPU context limit"
            )
        return inputs.to("cpu"), prompt_tokens

    def _generation_options(
        self,
        messages,
        *,
        max_output_tokens,
        temperature,
        seed,
        stop_token_ids,
        top_p=None,
        top_k=None,
    ):
        options = provider_request_options(messages)
        if temperature is not None and (
            isinstance(temperature, bool) or not isinstance(temperature, (int, float))
        ):
            raise ValueError("Qwen3.5 temperature must be numeric")
        raw_temperature = (
            options.get("temperature", 0.0) if temperature is None else temperature
        )
        if isinstance(raw_temperature, bool) or not isinstance(
            raw_temperature, (int, float)
        ):
            raise ValueError("Qwen3.5 temperature must be numeric")
        selected_temperature = float(raw_temperature)
        if (
            not math.isfinite(selected_temperature)
            or selected_temperature < 0
            or selected_temperature > 4
        ):
            raise ValueError("Qwen3.5 temperature must be between zero and four")
        raw_top_p = options.get("top_p", 0.9) if top_p is None else top_p
        raw_top_k = options.get("top_k", 50) if top_k is None else top_k
        if (
            isinstance(raw_top_p, bool)
            or not isinstance(raw_top_p, (int, float))
            or type(raw_top_k) is not int
        ):
            raise ValueError(
                "Qwen3.5 top_p/top_k controls must be numeric and integral"
            )
        top_p = float(raw_top_p)
        top_k = raw_top_k
        vocabulary_size = self._processor.tokenizer.vocab_size
        if type(vocabulary_size) is not int or vocabulary_size <= 0:
            raise ProviderConfigurationError(
                "Qwen3.5 tokenizer has no valid vocabulary size"
            )
        if not 0 < top_p <= 1 or top_k < 0 or top_k > vocabulary_size:
            raise ValueError(
                "Qwen3.5 top_p/top_k controls are outside their admitted ranges"
            )
        eos = self._processor.tokenizer.eos_token_id
        stops = (
            {eos}
            if type(eos) is int
            else {value for value in eos if type(value) is int}
            if type(eos) in (list, tuple)
            else set()
        )
        if stop_token_ids is None:
            stop_token_ids = ()
        if type(stop_token_ids) not in (tuple, list) or len(stop_token_ids) > 256:
            raise ValueError("stop token IDs must be a bounded list or tuple")
        for token in stop_token_ids:
            if type(token) is not int or token < 0:
                raise ValueError("stop token IDs must be nonnegative integers")
            if token >= self._processor.tokenizer.vocab_size:
                raise ValueError(
                    "stop token ID is outside the admitted tokenizer vocabulary"
                )
            stops.add(token)
        result = {
            "max_new_tokens": self._request_limit(max_output_tokens),
            "do_sample": selected_temperature > 0,
            "temperature": max(0.01, selected_temperature),
            "top_p": top_p,
            "top_k": top_k,
            "eos_token_id": sorted(stops) or None,
            "use_cache": True,
        }
        if self._mtp_ready and not self._numpy_mode:
            result["use_mtp"] = True
        if seed is not None and (type(seed) is not int or not 0 <= seed < 2**64):
            raise ValueError("seed must be an unsigned 64-bit integer")
        return result

    def complete(
        self,
        messages,
        *,
        model=None,
        cancelled=None,
        max_output_tokens=None,
        temperature=None,
        seed=None,
        stop_token_ids=None,
        top_p=None,
        top_k=None,
        stop_strings=(),
    ):
        return self._complete_image(
            messages,
            None,
            model=model,
            cancelled=cancelled,
            max_output_tokens=max_output_tokens,
            temperature=temperature,
            seed=seed,
            stop_token_ids=stop_token_ids,
            top_p=top_p,
            top_k=top_k,
            stop_strings=stop_strings,
        )

    def complete_vision(
        self,
        messages,
        image,
        *,
        media_type="image/png",
        model=None,
        max_output_tokens=None,
        cancelled=None,
        temperature=None,
        seed=None,
        stop_token_ids=None,
        top_p=None,
        top_k=None,
    ):
        if type(media_type) is not str or not media_type.startswith("image/"):
            raise ValueError("Qwen3.5 vision accepts image media types only")
        if not self.supports_vision():
            raise ProviderUnavailableError(
                "Qwen3.5 vision requires the compatible local Transformers vision implementation."
            )
        return self._complete_image(
            messages,
            image,
            model=model,
            cancelled=cancelled,
            max_output_tokens=max_output_tokens,
            temperature=temperature,
            seed=seed,
            stop_token_ids=stop_token_ids,
            top_p=top_p,
            top_k=top_k,
        )

    def _complete_image(
        self,
        messages,
        image,
        *,
        model,
        cancelled,
        max_output_tokens,
        temperature,
        seed,
        stop_token_ids,
        top_p=None,
        top_k=None,
        stop_strings=(),
    ):
        if cancelled is not None and not callable(cancelled):
            raise ValueError("Qwen3.5 cancellation must be callable")
        if image is not None and (
            type(image) is not bytes or not image or len(image) > 256 * 1024**2
        ):
            raise ValueError("Qwen3.5 vision requires bounded nonempty image bytes")
        if model not in (None, self.default_model):
            raise ProviderConfigurationError(
                "Requested model differs from the admitted dense Qwen3.5 checkpoint"
            )
        requested_output = self._request_limit(max_output_tokens)
        stop_strings = _olmoe_stop_strings(stop_strings)
        if cancelled is not None and cancelled():
            raise InterruptedError("Qwen3.5 CPU request cancelled before inference")
        started = time.perf_counter()
        with self._admission.acquire(cancelled), self._lock:
            self._load(cancelled)
            if cancelled is not None and cancelled():
                raise InterruptedError(
                    "Qwen3.5 CPU request cancelled after model loading"
                )
            admitted_signature = self._artifact_signature
            inputs, prompt_tokens = self._prepare_inputs(
                messages, image, cancelled=cancelled
            )
            self._require_current_artifact(admitted_signature)
            generation = self._generation_options(
                messages,
                max_output_tokens=requested_output,
                temperature=temperature,
                seed=seed,
                stop_token_ids=stop_token_ids,
                top_p=top_p,
                top_k=top_k,
            )
            if prompt_tokens + generation["max_new_tokens"] > self.max_context_tokens:
                raise ProviderConfigurationError(
                    "Qwen3.5 prompt and output exceed the configured CPU context"
                )
            if cancelled is not None and cancelled():
                raise InterruptedError("Qwen3.5 CPU request cancelled before decoding")
            if self._numpy_mode:
                try:
                    self._require_current_artifact(admitted_signature)
                    output_ids = []
                    iterator = self._model.iter_generate_ids(
                        inputs,
                        max_tokens=generation["max_new_tokens"],
                        temperature=generation["temperature"]
                        if generation["do_sample"]
                        else 0.0,
                        top_p=generation["top_p"],
                        top_k=generation["top_k"],
                        seed=seed,
                        # Includes the tokenizer's chat end token, which
                        # differs from the checkpoint's own end token.
                        stop_token_ids=generation["eos_token_id"] or (),
                        cancelled=lambda: (
                            self._require_current_artifact(admitted_signature)
                            or bool(cancelled is not None and cancelled())
                        ),
                    )
                    for token_id in iterator:
                        output_ids.append(token_id)
                        if stop_strings and any(
                            stop
                            in self._processor.tokenizer.decode(
                                output_ids,
                                skip_special_tokens=True,
                                clean_up_tokenization_spaces=False,
                            )
                            for stop in stop_strings
                        ):
                            break
                    text = self._processor.tokenizer.decode(
                        output_ids,
                        skip_special_tokens=True,
                        clean_up_tokenization_spaces=False,
                    )
                    if stop_strings:
                        text = _trim_at_stop_string(text, stop_strings)
                    output_tokens = len(output_ids)
                finally:
                    self._model.reset()
                self._require_current_artifact(admitted_signature)
            else:
                seed_context = (
                    self._torch.random.fork_rng(devices=[])
                    if seed is not None
                    else nullcontext()
                )
                from transformers import StoppingCriteria, StoppingCriteriaList

                class CancelOnRequest(StoppingCriteria):
                    def __call__(self, input_ids, scores, **kwargs):
                        if int(input_ids.shape[-1]) % 32 == 0:
                            self_provider._require_current_artifact(admitted_signature)
                        return bool(cancelled is not None and cancelled())

                class StopOnString(StoppingCriteria):
                    def __call__(self, input_ids, scores, **kwargs):
                        if not stop_strings:
                            return False
                        generated = input_ids[0, prompt_tokens:].tolist()
                        decoded = self_provider._processor.tokenizer.decode(
                            generated,
                            skip_special_tokens=True,
                            clean_up_tokenization_spaces=False,
                        )
                        return any(stop in decoded for stop in stop_strings)

                self_provider = self
                with seed_context, self._torch.inference_mode():
                    if seed is not None:
                        self._torch.manual_seed(seed)
                    output = self._model.generate(
                        **inputs,
                        **generation,
                        stopping_criteria=StoppingCriteriaList(
                            [CancelOnRequest(), StopOnString()]
                        ),
                    )
                if cancelled is not None and cancelled():
                    raise InterruptedError(
                        "Qwen3.5 CPU request cancelled during decoding"
                    )
                self._require_current_artifact(admitted_signature)
                text = self._processor.tokenizer.decode(
                    output[0, prompt_tokens:],
                    skip_special_tokens=True,
                    clean_up_tokenization_spaces=False,
                )
                if stop_strings:
                    text = _trim_at_stop_string(text, stop_strings)
                output_tokens = int(output.shape[1] - prompt_tokens)
        if cancelled is not None and cancelled():
            raise InterruptedError(
                "Qwen3.5 CPU request cancelled before result publication"
            )
        if not text.strip():
            raise ProviderUnavailableError(
                "Qwen3.5 dense CPU generation returned no text"
            )
        return ModelResult(
            self.id,
            self.default_model,
            text,
            {
                "network": False,
                "offline": True,
                "device": "CPU",
                "architecture": "Qwen3_5ForConditionalGeneration",
                "storage_tier": "nvme",
                "execution_backend": "numpy-cpu"
                if self._numpy_mode
                else "transformers-cpu",
                "weight_storage": (
                    "file-backed-layerwise"
                    if self._numpy_mode
                    else "accelerate-disk-offload"
                ),
                "modality": "vision" if image is not None else "text",
                "prompt_tokens": prompt_tokens,
                "output_tokens": output_tokens,
                "mtp_checkpoint_present": self._mtp_present(),
                "mtp_execution": (
                    "transformers-mtp"
                    if generation.get("use_mtp")
                    else self._mtp_unavailable_reason
                ),
                "latency_ms": round((time.perf_counter() - started) * 1000, 3),
            },
        )

    def _mtp_present(self) -> bool:
        try:
            index = self._read_bounded_json(
                Path(self.model_path) / "model.safetensors.index.json",
                self.MAX_INDEX_BYTES,
            )
            return any(
                str(name).startswith("mtp.") for name in index.get("weight_map", {})
            )
        except (OSError, UnicodeError, ValueError, TypeError):
            return False

    def stream_complete(
        self,
        messages,
        *,
        model=None,
        cancelled=None,
        max_output_tokens=None,
        temperature=None,
        seed=None,
        stop_token_ids=None,
        top_p=None,
        top_k=None,
        stop_strings=(),
    ):
        yield from self._stream_image(
            messages,
            None,
            model=model,
            cancelled=cancelled,
            max_output_tokens=max_output_tokens,
            temperature=temperature,
            seed=seed,
            stop_token_ids=stop_token_ids,
            top_p=top_p,
            top_k=top_k,
            stop_strings=stop_strings,
        )

    def stream_complete_vision(
        self,
        messages,
        image,
        *,
        media_type="image/png",
        model=None,
        cancelled=None,
        max_output_tokens=None,
        temperature=None,
        seed=None,
        stop_token_ids=None,
        top_p=None,
        top_k=None,
    ):
        if type(media_type) is not str or not media_type.startswith("image/"):
            raise ValueError("Qwen3.5 vision accepts image media types only")
        if not self.supports_vision():
            raise ProviderUnavailableError(
                "Qwen3.5 vision requires the compatible local Transformers vision implementation."
            )
        yield from self._stream_image(
            messages,
            image,
            model=model,
            cancelled=cancelled,
            max_output_tokens=max_output_tokens,
            temperature=temperature,
            seed=seed,
            stop_token_ids=stop_token_ids,
            top_p=top_p,
            top_k=top_k,
        )

    def _stream_image(
        self,
        messages,
        image,
        *,
        model,
        cancelled,
        max_output_tokens,
        temperature,
        seed,
        stop_token_ids,
        top_p=None,
        top_k=None,
        stop_strings=(),
    ) -> Iterator[StreamChunk]:
        if cancelled is not None and not callable(cancelled):
            raise ValueError("Qwen3.5 cancellation must be callable")
        if image is not None and (
            type(image) is not bytes or not image or len(image) > 256 * 1024**2
        ):
            raise ValueError("Qwen3.5 vision requires bounded nonempty image bytes")
        if model not in (None, self.default_model):
            raise ProviderConfigurationError(
                "Requested model differs from the admitted dense Qwen3.5 checkpoint"
            )
        requested_output = self._request_limit(max_output_tokens)
        stop_strings = _olmoe_stop_strings(stop_strings)
        if not self._transformers_disk_offload_available():
            # The admission slot serializes requests; the provider lock guards
            # state only for setup and for each decoding step, never across a
            # yield, so status(), cache_identity() and close() are not blocked
            # behind a paused consumer.
            with self._admission.acquire(cancelled):
                with self._lock:
                    self._load(cancelled)
                    admitted_signature = self._artifact_signature
                    inputs, prompt_tokens = self._prepare_inputs(
                        messages, image, cancelled=cancelled
                    )
                    self._require_current_artifact(admitted_signature)
                    generation = self._generation_options(
                        messages,
                        max_output_tokens=requested_output,
                        temperature=temperature,
                        seed=seed,
                        stop_token_ids=stop_token_ids,
                        top_p=top_p,
                        top_k=top_k,
                    )
                    if (
                        prompt_tokens + generation["max_new_tokens"]
                        > self.max_context_tokens
                    ):
                        raise ProviderConfigurationError(
                            "Qwen3.5 prompt and output exceed the configured CPU context"
                        )
                    if cancelled is not None and cancelled():
                        raise InterruptedError(
                            "Qwen3.5 CPU stream cancelled before decoding"
                        )
                    tokenizer = self._processor.tokenizer
                    model = self._model
                emitted = False
                generated_ids = []
                emitted_text = ""
                try:
                    ids = model.iter_generate_ids(
                        inputs,
                        max_tokens=generation["max_new_tokens"],
                        temperature=generation["temperature"]
                        if generation["do_sample"]
                        else 0.0,
                        top_p=generation["top_p"],
                        top_k=generation["top_k"],
                        seed=seed,
                        stop_token_ids=generation["eos_token_id"] or (),
                        cancelled=lambda: (
                            self._require_current_artifact(admitted_signature)
                            or bool(cancelled is not None and cancelled())
                        ),
                    )
                    for token_id in self._locked_steps(ids, model):
                        self._require_current_artifact(admitted_signature)
                        if cancelled is not None and cancelled():
                            raise InterruptedError("Qwen3.5 CPU stream cancelled")
                        generated_ids.append(token_id)
                        decoded = tokenizer.decode(
                            generated_ids,
                            skip_special_tokens=True,
                            clean_up_tokenization_spaces=False,
                        )
                        if stop_strings and any(
                            stop in decoded for stop in stop_strings
                        ):
                            break
                        if stop_strings:
                            continue
                        if decoded.startswith(emitted_text):
                            boundary = (
                                max(
                                    decoded.rfind(" "),
                                    decoded.rfind("\n"),
                                    decoded.rfind("\t"),
                                )
                                + 1
                            )
                            if boundary > len(emitted_text):
                                piece = decoded[len(emitted_text) : boundary]
                                emitted_text = decoded[:boundary]
                                if piece:
                                    emitted = True
                                    yield StreamChunk(
                                        self.id,
                                        self.default_model,
                                        piece,
                                        False,
                                        {
                                            "network": False,
                                            "offline": True,
                                            "device": "CPU",
                                            "modality": "text",
                                            "execution_backend": "numpy-cpu",
                                            "weight_storage": "file-backed-layerwise",
                                        },
                                    )
                    final_text = tokenizer.decode(
                        generated_ids,
                        skip_special_tokens=True,
                        clean_up_tokenization_spaces=False,
                    )
                    if not final_text.startswith(emitted_text):
                        if not stop_strings:
                            raise ProviderUnavailableError(
                                "Qwen3.5 tokenizer changed text already emitted by the CPU stream."
                            )
                        emitted_text = ""
                    if stop_strings:
                        final_text = _trim_at_stop_string(final_text, stop_strings)
                        pending = final_text
                    else:
                        pending = final_text[len(emitted_text) :]
                    if pending:
                        emitted = True
                        yield StreamChunk(
                            self.id,
                            self.default_model,
                            pending,
                            False,
                            {
                                "network": False,
                                "offline": True,
                                "device": "CPU",
                                "modality": "text",
                                "execution_backend": "numpy-cpu",
                                "weight_storage": "file-backed-layerwise",
                            },
                        )
                    self._require_current_artifact(admitted_signature)
                    if cancelled is not None and cancelled():
                        raise InterruptedError(
                            "Qwen3.5 CPU stream cancelled before terminal publication"
                        )
                    if not emitted:
                        raise ProviderUnavailableError(
                            "Qwen3.5 dense CPU stream returned no text"
                        )
                    yield StreamChunk(
                        self.id,
                        self.default_model,
                        "",
                        True,
                        {
                            "network": False,
                            "offline": True,
                            "device": "CPU",
                            "architecture": "Qwen3_5ForConditionalGeneration",
                            "execution_backend": "numpy-cpu",
                            "weight_storage": "file-backed-layerwise",
                            "mtp_checkpoint_present": self._mtp_present(),
                            "mtp_execution": (
                                "transformers-mtp"
                                if generation.get("use_mtp")
                                else self._mtp_unavailable_reason
                            ),
                        },
                    )
                finally:
                    with self._lock:
                        if self._model is model:
                            model.reset()
            return
        from transformers import (
            StoppingCriteria,
            StoppingCriteriaList,
            TextIteratorStreamer,
        )

        stop = threading.Event()

        class CancelOnRequest(StoppingCriteria):
            def __call__(self, input_ids, scores, **kwargs):
                # Runs on the worker thread while the consumer holds
                # provider._lock, so cache_identity() here would deadlock. The
                # consumer loop performs the artifact check and sets ``stop``.
                return stop.is_set()

        class StopOnString(StoppingCriteria):
            def __call__(self, input_ids, scores, **kwargs):
                if not stop_strings:
                    return False
                generated = input_ids[0, prompt_tokens:].tolist()
                decoded = provider._processor.tokenizer.decode(
                    generated,
                    skip_special_tokens=True,
                    clean_up_tokenization_spaces=False,
                )
                return any(value in decoded for value in stop_strings)

        provider = self

        with self._admission.acquire(cancelled), self._lock:
            self._load(cancelled)
            if cancelled is not None and cancelled():
                raise InterruptedError(
                    "Qwen3.5 CPU stream cancelled after model loading"
                )
            admitted_signature = self._artifact_signature
            inputs, prompt_tokens = self._prepare_inputs(
                messages, image, cancelled=cancelled
            )
            self._require_current_artifact(admitted_signature)
            generation = self._generation_options(
                messages,
                max_output_tokens=requested_output,
                temperature=temperature,
                seed=seed,
                stop_token_ids=stop_token_ids,
                top_p=top_p,
                top_k=top_k,
            )
            if prompt_tokens + generation["max_new_tokens"] > self.max_context_tokens:
                raise ProviderConfigurationError(
                    "Qwen3.5 prompt and output exceed the configured CPU context"
                )
            streamer = TextIteratorStreamer(
                self._processor.tokenizer,
                skip_prompt=True,
                skip_special_tokens=True,
                clean_up_tokenization_spaces=False,
                timeout=0.25,
            )
            failure: list[BaseException] = []
            if cancelled is not None and cancelled():
                raise InterruptedError("Qwen3.5 CPU stream cancelled before decoding")
            seed_context = (
                self._torch.random.fork_rng(devices=[])
                if seed is not None
                else nullcontext()
            )

            def generate_worker() -> None:
                try:
                    with seed_context, self._torch.inference_mode():
                        if seed is not None:
                            self._torch.manual_seed(seed)
                        self._model.generate(
                            **inputs,
                            **generation,
                            streamer=streamer,
                            stopping_criteria=StoppingCriteriaList(
                                [CancelOnRequest(), StopOnString()]
                            ),
                        )
                except BaseException as exc:
                    failure.append(exc)
                    streamer.end()

            worker = threading.Thread(
                target=generate_worker, name="qwen35-cpu-generation", daemon=True
            )
            worker.start()
            emitted = False
            stop_filter = _StopStringFilter(stop_strings)
            stop_matched = False
            try:
                while True:
                    self._require_current_artifact(admitted_signature)
                    if cancelled is not None and cancelled():
                        stop.set()
                        raise InterruptedError("Qwen3.5 CPU stream cancelled")
                    try:
                        piece = next(streamer)
                    except Empty:
                        if not worker.is_alive():
                            break
                        continue
                    except StopIteration:
                        break
                    if stop_matched:
                        continue
                    if piece:
                        pieces = (piece,)
                        if stop_strings:
                            safe, stopped = stop_filter.push(piece)
                            pieces = (safe,) if safe else ()
                            if stopped:
                                stop_matched = True
                                stop.set()
                        for safe_piece in pieces:
                            emitted = True
                            yield StreamChunk(
                                self.id,
                                self.default_model,
                                safe_piece,
                                False,
                                {
                                    "network": False,
                                    "offline": True,
                                    "device": "CPU",
                                    "weight_storage": "accelerate-disk-offload",
                                    "modality": "vision"
                                    if image is not None
                                    else "text",
                                },
                            )
                worker.join(timeout=self.STREAM_TEARDOWN_SECONDS)
                if worker.is_alive():
                    stop.set()
                    self._quarantined = True
                    self._admission.close()
                    raise ProviderUnavailableError(
                        "Qwen3.5 CPU stream worker did not finish; the resident provider was quarantined."
                    )
                if cancelled is not None and cancelled():
                    raise InterruptedError(
                        "Qwen3.5 CPU stream cancelled before terminal publication"
                    )
                self._require_current_artifact(admitted_signature)
                if stop_strings and not stop_matched:
                    trailing = stop_filter.finish()
                    if trailing:
                        emitted = True
                        yield StreamChunk(
                            self.id,
                            self.default_model,
                            trailing,
                            False,
                            {
                                "network": False,
                                "offline": True,
                                "device": "CPU",
                                "modality": "vision" if image is not None else "text",
                            },
                        )
                if failure:
                    if isinstance(
                        failure[0], (ProviderConfigurationError, InterruptedError)
                    ):
                        raise failure[0]
                    raise ProviderUnavailableError(
                        f"Qwen3.5 dense CPU generation failed: {failure[0]}"
                    ) from failure[0]
                if not emitted:
                    raise ProviderUnavailableError(
                        "Qwen3.5 dense CPU stream returned no text"
                    )
                yield StreamChunk(
                    self.id,
                    self.default_model,
                    "",
                    True,
                    {
                        "network": False,
                        "offline": True,
                        "device": "CPU",
                        "architecture": "Qwen3_5ForConditionalGeneration",
                        "execution_backend": "transformers-cpu",
                        "weight_storage": "accelerate-disk-offload",
                        "modality": "vision" if image is not None else "text",
                        "mtp_checkpoint_present": self._mtp_present(),
                        "mtp_execution": (
                            "transformers-mtp"
                            if generation.get("use_mtp")
                            else self._mtp_unavailable_reason
                        ),
                    },
                )
            except BaseException:
                stop.set()
                raise
            finally:
                if worker.is_alive() and not self._quarantined:
                    stop.set()
                    worker.join(timeout=self.STREAM_TEARDOWN_SECONDS)
                if worker.is_alive():
                    self._quarantined = True
                    self._admission.close()
                    if sys.exc_info()[0] is None:
                        raise ProviderUnavailableError(
                            "Qwen3.5 CPU stream worker did not stop; the resident provider was quarantined."
                        )

    def close(self) -> None:
        self._admission.close()
        with self._lock:
            self._model = None
            self._processor = None
            self._torch = None
            self._numpy_mode = False
            self._mtp_ready = False
            self._mtp_unavailable_reason = "Qwen3.5 CPU provider is closed"
