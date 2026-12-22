"""Local native Segment/Edge operator for explicitly configured text families."""

import argparse
import hashlib
import json
from ..engine_checks import strict_json_loads
from ..engine_checks import unique_pairs_hook
from pathlib import Path
import threading

from ..execution_service import ExecutionCancelled, _admit_checkpoint_publication
from ..recovery.session_recovery import _path
from .native_library_identity import _stamp
from ..publisher_loading.publisher_media_files import read_regular
from ..closed_set_scoring import ClosedSetScoringMixin
from .publisher_session import (
    PublisherSessionLifecycle,
    _Cancellation,
    _reject_session_reentry,
    cleanup_failed_session,
    hash_stable_file,
    parse_stop_prefixes,
    provisional_token_events,
    require_cache_budget,
    run_publisher_cli,
    sampling_policy,
)

_REGISTRY = {}
_LOCK = threading.RLock()


_pairs = unique_pairs_hook("duplicate native family metadata field: ", with_key=True)


def parser():
    result = argparse.ArgumentParser(description=__doc__)
    result.add_argument(
        "--family",
        required=True,
        choices=(
            "mixtral",
            "qwen3_5_moe_text",
            "qwen4_exp_text",
            "glm5_next_text",
            "inkling_text",
            "glm5_next",
            "glm_moe_dsa",
            "kimi_linear",
        ),
    )
    result.add_argument("--checkpoint", required=True, type=Path)
    result.add_argument("--runtime-library", type=Path)
    result.add_argument("--kernel-library", type=Path)
    result.add_argument(
        "--public-runtime-library",
        type=Path,
        help="public Segment/Edge runtime for the GLM5/Inkling text ABI",
    )
    result.add_argument("--expert-library", type=Path)
    result.add_argument("--publisher-expert-mib", type=int)
    result.add_argument("--conversion-mib", type=int)
    result.add_argument("--device")
    result.add_argument("--attention-mib", type=int, default=64)
    result.add_argument("--head-mib", type=int, default=64)
    result.add_argument("--tokenizer", type=Path)
    result.add_argument("--context", required=True, type=int)
    result.add_argument("--runtime-mib", required=True, type=int)
    result.add_argument(
        "--aggregate-runtime-mib",
        type=int,
        help="aggregate declared budgets across all native range, edge and session owners",
    )
    result.add_argument("--staging-mib", required=True, type=int)
    result.add_argument("--snapshot-mib", required=True, type=int)
    result.add_argument("--transfer-mib", required=True, type=int)
    result.add_argument("--layers-per-range", required=True, type=int)
    result.add_argument("--prefill-chunk", type=int, default=32)
    result.add_argument("--max-tokens", type=int, default=128)
    result.add_argument("--token-ids", required=True)
    result.add_argument("--stop-token-id", type=int, action="append", default=[])
    result.add_argument("--stop-prefix", type=str, action="append", default=[])
    result.add_argument("--expert-manifest", type=Path)
    result.add_argument("--expert-kernel")
    result.add_argument("--expert-cache-mib", type=int)
    result.add_argument("--expert-work-mib", type=int)
    result.add_argument(
        "--ple-manifest",
        type=Path,
        help="version-one explicit ordered Qwen4 PLE shard bindings",
    )
    result.add_argument("--ple-cache-mib", type=int)
    result.add_argument(
        "--stream-ple",
        action="store_true",
        help="derive ordered PLE bindings from the publisher shard naming contract",
    )
    add_sampling_cache_arguments(result)
    return result


def add_sampling_cache_arguments(parser):
    """Register the sampling, continuation and cache options shared by the CLIs."""
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--top-k", type=int, default=0)
    parser.add_argument("--top-p", type=float, default=1.0)
    parser.add_argument("--min-p", type=float, default=0.0)
    parser.add_argument("--repetition-penalty", type=float, default=1.0)
    parser.add_argument("--frequency-penalty", type=float, default=0.0)
    parser.add_argument("--presence-penalty", type=float, default=0.0)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--continue-session", action="store_true")
    parser.add_argument("--restore-cache", type=Path)
    parser.add_argument("--save-cache", type=Path)
    parser.add_argument("--cache-mib", type=int)


def _source_backend(args):
    """Use the selected caller's exact source route for checkpoint preflight."""
    if getattr(args, "public_runtime_library", None) is not None:
        return "public-range"
    if getattr(args, "device", None) is not None:
        return "device"
    return "native"


class _DeviceOwner:
    def __init__(self, root, args, manifest, config):
        self.family = args.family
        self.root, self.device, self.weight_bytes, self.runtime_bytes = (
            root,
            args.device,
            args.staging_mib * 1024**2,
            args.runtime_mib * 1024**2,
        )
        if any(
            type(value) is not int or value <= 0
            for value in (args.attention_mib, args.head_mib)
        ):
            raise ValueError("positive explicit device attention/head scratch required")
        self.attention_bytes, self.head_bytes = (
            args.attention_mib * 1024**2,
            args.head_mib * 1024**2,
        )
        self.total_bytes = (
            getattr(args, "aggregate_runtime_mib", None) or args.runtime_mib
        ) * 1024**2
        self.store, self.provider = None, None
        if manifest is not None:
            if manifest.architecture != self.family:
                raise ValueError(
                    "device expert manifest family differs from exact backend route"
                )
            if self.family not in (
                "glm_moe_dsa",
                "mixtral",
                "qwen3_5_moe_text",
                "qwen4_exp_text",
            ):
                raise ValueError(
                    "packed device experts are not admitted for this exact family/backend tuple"
                )
            # The shared selected-device provider implements more byte
            # formats than every family admits. Resolve each persisted layer
            # before opening the expert store so provider capability cannot
            # silently widen the family/backend policy.
            from ..source_scope import require_format_execution_consumer

            source_family = {
                "mixtral": "mixtral",
                "qwen3_5_moe_text": "qwen35",
                "qwen4_exp_text": "qwen4",
                "glm_moe_dsa": "glm-dsa",
            }[self.family]
            for layer in manifest.layers:
                require_format_execution_consumer(
                    family=source_family, backend="device", persisted_format=layer.dtype
                )
        if self.family == "glm_moe_dsa" and args.publisher_expert_mib is not None:
            import importlib
            from ..publisher_checkpoint.storage import snapshot
            from ..families.glm.device_glm_dsa_experts import DeviceGlmDsaExperts

            torch = importlib.import_module("torch")
            original = snapshot(
                root,
                max_metadata_bytes=self.weight_bytes,
                max_tensors=200000,
                max_shards=4096,
            )
            self.provider = DeviceGlmDsaExperts(
                original,
                config,
                torch=torch,
                device=self.device,
                max_bytes=args.publisher_expert_mib * 1024**2,
                max_host_bytes=args.conversion_mib * 1024**2,
            )
        if manifest is not None:
            from ..experts.expert_store import DiskExpertStore
            from ..families.mixtral.torch_mixtral_experts import TorchMixtralExperts
            from ..families.qwen35.torch_qwen35_experts import TorchQwen35Experts
            from ..families.qwen4.torch_qwen4_experts import TorchQwen4Experts

            regions = {
                layer.id + "/" + expert: region
                for layer in manifest.layers
                for expert, region in layer.regions.items()
            }
            self.store = DiskExpertStore(
                root, regions, capacity_bytes=args.expert_cache_mib * 1024**2
            )
            try:
                lattice = grid = None
                for layer in manifest.layers:
                    if layer.dtype == "iq3-format6-98-v1":
                        from ..experts.iq3_lattice import IQ3Grid

                        grid = IQ3Grid.read(
                            root / "openagent-iq3-grid.bin",
                            expected_sha256=layer.contract["grid_sha256"],
                        )
                    elif layer.dtype == "e8-lattice-caller-v1":
                        from ..experts.e8_lattice_expert import LatticeContract

                        lattice = LatticeContract.read(
                            root / "openagent-e8-contract.bin",
                            expected_identity=layer.contract["contract_sha256"],
                        )
                if self.family == "glm_moe_dsa":
                    if self.provider is not None:
                        raise ValueError(
                            "choose original or packed DSA expert streaming"
                        )
                    from ..families.glm.torch_glm_dsa_experts import TorchGlmDsaExperts

                    self.provider = TorchGlmDsaExperts(
                        manifest,
                        self.store,
                        config,
                        max_work_bytes=args.expert_work_mib * 1024**2,
                        lattice_contract=lattice,
                        iq3_grid=grid,
                    )
                else:
                    provider_type = {
                        "mixtral": TorchMixtralExperts,
                        "qwen3_5_moe_text": TorchQwen35Experts,
                        "qwen4_exp_text": TorchQwen4Experts,
                    }[self.family]
                    self.provider = provider_type(
                        manifest,
                        self.store,
                        max_work_bytes=args.expert_work_mib * 1024**2,
                        lattice_contract=lattice,
                        iq3_grid=grid,
                    )
            except BaseException:
                self.store.close()
                raise

    def create_execution_service(self, config, **options):
        from ..execution_factories import (
            open_device_mixtral_directory_service,
            open_device_qwen35_directory_service,
            open_device_qwen4_directory_service,
        )

        if self.family in ("inkling_text", "glm5_next_text", "glm_moe_dsa"):
            from ..execution_factories import (
                open_device_inkling_directory_service,
                open_device_glm5_directory_service,
                open_device_glm_dsa_directory_service,
            )

            if (
                self.family != "glm5_next_text"
                and options["context_tokens"] != config["max_position_embeddings"]
            ):
                raise ValueError(
                    "device context must match admitted checkpoint capacity"
                )
            factory = {
                "inkling_text": open_device_inkling_directory_service,
                "glm5_next_text": open_device_glm5_directory_service,
                "glm_moe_dsa": open_device_glm_dsa_directory_service,
            }[self.family]
            capacity = (
                {"context_tokens": options["context_tokens"]}
                if self.family == "glm5_next_text"
                else {}
            )
            if self.family == "glm_moe_dsa":
                capacity["expert_provider"] = self.provider
            return factory(
                self.root,
                device=self.device,
                max_weight_bytes=self.weight_bytes,
                runtime_max_bytes=self.runtime_bytes,
                max_total_model_bytes=self.total_bytes,
                max_new_tokens=options["max_new_tokens"],
                max_sessions=options["max_sessions"],
                prefill_chunk_tokens=options["prefill_chunk_tokens"],
                max_snapshots_per_session=options.get("max_snapshots_per_session", 4),
                max_logit_buffer_bytes=options["max_transfer_bytes"],
                max_work_bytes=self.attention_bytes,
                max_head_bytes=self.head_bytes,
                **capacity,
            )
        if options["context_tokens"] != config["max_position_embeddings"]:
            raise ValueError(
                "device service context must match admitted checkpoint capacity"
            )
        factory = {
            "mixtral": open_device_mixtral_directory_service,
            "qwen3_5_moe_text": open_device_qwen35_directory_service,
            "qwen4_exp_text": open_device_qwen4_directory_service,
        }[self.family]
        scratch = (
            {"max_attention_bytes": self.attention_bytes}
            if self.family == "mixtral"
            else {"max_layer_bytes": self.attention_bytes}
        )
        return factory(
            self.root,
            device=self.device,
            max_weight_bytes=self.weight_bytes,
            runtime_max_bytes=self.runtime_bytes,
            max_new_tokens=options["max_new_tokens"],
            max_sessions=options["max_sessions"],
            prefill_chunk_tokens=options["prefill_chunk_tokens"],
            max_logit_buffer_bytes=options["max_transfer_bytes"],
            max_snapshots_per_session=options.get("max_snapshots_per_session", 4),
            max_total_model_bytes=self.total_bytes,
            expert_provider=self.provider,
            max_head_bytes=self.head_bytes,
            **scratch,
        )


class _FlatOwner:
    """Borrow admitted immutable artifacts; services own native model state."""

    def __init__(self, root, args, manifest=None, config=None):
        self.root, self.family, self.library = root, args.family, args.kernel_library
        self.public_runtime_library = getattr(args, "public_runtime_library", None)
        self.runtime_bytes, self.weight_bytes = (
            args.runtime_mib * 1024**2,
            args.staging_mib * 1024**2,
        )
        self.total_bytes = (
            getattr(args, "aggregate_runtime_mib", None) or 2 * args.runtime_mib
        ) * 1024**2
        self.work_bytes = args.attention_mib * 1024**2
        self.snapshot_bytes = args.snapshot_mib * 1024**2
        self.expert_library = getattr(args, "expert_library", None)
        self.expert_bytes = (getattr(args, "publisher_expert_mib", None) or 0) * 1024**2
        self.conversion_bytes = (getattr(args, "conversion_mib", None) or 0) * 1024**2
        self.provider = self.expert_runtime = self.kernel_resource = None
        if manifest is not None:
            if self.family != "glm_moe_dsa":
                raise ValueError("flat packed experts require the exact DSA family")
            from ..cli.olmoe_cli import _kernel_resources
            from ..experts.expert_runtime import SparseExpertRuntime
            from ..families.glm.glm_dsa_streamed_experts import GlmDsaStreamedExperts

            try:
                kernels, self.kernel_resource = _kernel_resources(
                    root, args.expert_kernel, args.expert_cache_mib / 1024
                )
                if kernels is None:
                    raise ValueError("explicit compiled DSA expert kernel required")
                self.expert_runtime = SparseExpertRuntime(
                    root,
                    manifest,
                    capacity_bytes=args.expert_cache_mib * 1024**2,
                    kernels=kernels,
                    preferred_kernel=args.expert_kernel,
                    allow_kernel_fallback=False,
                )
                self.provider = GlmDsaStreamedExperts(
                    self.expert_runtime,
                    config,
                    max_work_bytes=args.expert_work_mib * 1024**2,
                )
            except BaseException:
                if self.expert_runtime is not None:
                    self.expert_runtime.close()
                if self.kernel_resource is not None and callable(
                    getattr(self.kernel_resource, "close", None)
                ):
                    self.kernel_resource.close()
                raise

    def create_execution_service(self, config, **options):
        if self.public_runtime_library is not None:
            from ..execution_factories import (
                open_native_family_public_directory_service,
            )

            return open_native_family_public_directory_service(
                self.root,
                runtime_library=self.public_runtime_library,
                kernel_library=self.library,
                family=self.family,
                max_weight_bytes=self.weight_bytes,
                runtime_max_bytes=self.runtime_bytes,
                max_total_model_bytes=self.total_bytes,
                context_tokens=options["context_tokens"],
                max_work_bytes=self.work_bytes,
                max_new_tokens=options["max_new_tokens"],
                max_sessions=options["max_sessions"],
                prefill_chunk_tokens=options["prefill_chunk_tokens"],
                max_snapshots_per_session=options.get("max_snapshots_per_session", 4),
                max_batch_rows=min(options["prefill_chunk_tokens"], 4096),
                max_transfer_bytes=options["max_transfer_bytes"],
                max_snapshot_bytes=self.snapshot_bytes,
            )
        if self.family == "glm_moe_dsa":
            from ..execution_factories import open_native_glm_dsa_directory_service

            return open_native_glm_dsa_directory_service(
                self.root,
                library=self.library,
                max_weight_bytes=self.weight_bytes,
                runtime_max_bytes=self.runtime_bytes,
                max_total_model_bytes=self.total_bytes,
                context_tokens=options["context_tokens"],
                max_new_tokens=options["max_new_tokens"],
                max_sessions=options["max_sessions"],
                prefill_chunk_tokens=options["prefill_chunk_tokens"],
                max_snapshots_per_session=options.get("max_snapshots_per_session", 4),
                max_logit_buffer_bytes=options["max_transfer_bytes"],
                expert_provider=self.provider,
            )
        if self.family == "glm5_next":
            from ..execution_factories import open_publisher_glm5_text_service

            return open_publisher_glm5_text_service(
                self.root,
                library=self.library,
                expert_library=self.expert_library,
                max_expert_bytes=self.expert_bytes,
                max_conversion_bytes=self.conversion_bytes,
                max_weight_bytes=self.weight_bytes,
                runtime_max_bytes=self.runtime_bytes,
                max_total_model_bytes=self.total_bytes,
                context_tokens=options["context_tokens"],
                max_new_tokens=options["max_new_tokens"],
                max_sessions=options["max_sessions"],
                prefill_chunk_tokens=options["prefill_chunk_tokens"],
                max_snapshots_per_session=options.get("max_snapshots_per_session", 4),
            )
        if self.family == "kimi_linear":
            from ..execution_factories import open_native_kimi_linear_directory_service

            return open_native_kimi_linear_directory_service(
                self.root,
                library=self.library,
                max_weight_bytes=self.weight_bytes,
                runtime_max_bytes=self.runtime_bytes,
                max_total_model_bytes=self.total_bytes,
                context_tokens=options["context_tokens"],
                max_new_tokens=options["max_new_tokens"],
                max_sessions=options["max_sessions"],
                prefill_chunk_tokens=options["prefill_chunk_tokens"],
                max_snapshots_per_session=options.get("max_snapshots_per_session", 4),
                max_logit_buffer_bytes=options["max_transfer_bytes"],
            )
        from ..execution_factories import open_flat_native_directory_service

        return open_flat_native_directory_service(
            self.root,
            family=self.family,
            library=self.library,
            max_weight_bytes=self.weight_bytes,
            runtime_max_bytes=self.runtime_bytes,
            max_total_model_bytes=self.total_bytes,
            context_tokens=options["context_tokens"],
            max_new_tokens=options["max_new_tokens"],
            max_sessions=options["max_sessions"],
            prefill_chunk_tokens=options["prefill_chunk_tokens"],
            max_snapshots_per_session=options.get("max_snapshots_per_session", 4),
        )


class PublisherSession(PublisherSessionLifecycle, ClosedSetScoringMixin):
    _SESSION_NAME = "native family"
    _CLOSED_MESSAGE = "native publisher session is closed"
    _OWNER_MESSAGE = "open matching native continuation owner required"

    """Gateway-compatible owned service; public registry owners stay pinned."""

    def __init__(self, args, *, cancelled=None):
        from ..residency.nvme_storage import require_file_backed_inference

        require_file_backed_inference(args.family)
        self.service, self.session_id, self.tokenizer = None, None, None
        self._bank_owner = None
        self._lock = threading.RLock()
        self._request_active = False
        self._closed = False
        self.family = args.family
        self._key = tuple(
            (name, str(getattr(args, name)))
            for name in (
                "family",
                "checkpoint",
                "tokenizer",
                "runtime_library",
                "kernel_library",
                "context",
                "runtime_mib",
                "staging_mib",
                "snapshot_mib",
                "transfer_mib",
                "layers_per_range",
                "prefill_chunk",
            )
        )
        self._key += (
            (
                "public_runtime_library",
                str(getattr(args, "public_runtime_library", None)),
            ),
        )
        self._key += tuple(
            (name, str(getattr(args, name, None)))
            for name in (
                "expert_manifest",
                "expert_kernel",
                "expert_cache_mib",
                "expert_work_mib",
                "device",
                "attention_mib",
                "head_mib",
                "aggregate_runtime_mib",
                "ple_manifest",
                "ple_cache_mib",
                "stream_ple",
                "expert_library",
                "publisher_expert_mib",
                "conversion_mib",
            )
        )
        if args.device is not None and args.family not in (
            "mixtral",
            "qwen3_5_moe_text",
            "qwen4_exp_text",
            "inkling_text",
            "glm5_next_text",
            "glm_moe_dsa",
        ):
            raise ValueError("unsupported explicit device text family")
        if getattr(args, "public_runtime_library", None) is not None:
            if args.device is not None or args.family not in (
                "glm5_next_text",
                "inkling_text",
            ):
                raise ValueError(
                    "public Segment/Edge text runtime is admitted only for CPU GLM5/Inkling text"
                )
            if args.runtime_library is not None:
                raise ValueError(
                    "choose the public runtime library or the ordinary family runtime, not both"
                )
            if args.prefill_chunk > 4096:
                raise ValueError(
                    "public family Segment/Edge batch rows are capped at 4096"
                )
            if type(args.attention_mib) is not int or args.attention_mib <= 0:
                raise ValueError(
                    "positive public family callback scratch admission required"
                )
        flat_family = args.family in (
            "glm5_next_text",
            "inkling_text",
            "glm5_next",
            "kimi_linear",
        ) or (args.family == "glm_moe_dsa" and args.runtime_library is None)
        if flat_family and args.runtime_library is not None:
            # These routes construct their decoder from the explicitly
            # selected kernel library (or the GLM expert library); they do
            # not load the generic runtime-library argument. Accepting it
            # made the CLI appear to admit a different backend than the
            # factory actually used, and needlessly pinned an unrelated
            # artifact into the checkpoint identity.
            raise ValueError(
                "flat native family route does not consume --runtime-library"
            )
        if args.family == "glm5_next":
            if args.expert_library is None or any(
                type(v) is not int or v <= 0
                for v in (args.publisher_expert_mib, args.conversion_mib)
            ):
                raise ValueError(
                    "original GLM loading requires an explicit expert library and streaming/conversion budgets"
                )
        elif args.family == "glm_moe_dsa" and args.device is not None:
            if args.expert_library is not None:
                raise ValueError(
                    "DSA device expert streaming uses the requested device runtime"
                )
            if any(
                value is not None
                for value in (args.publisher_expert_mib, args.conversion_mib)
            ) and any(
                type(value) is not int or value <= 0
                for value in (args.publisher_expert_mib, args.conversion_mib)
            ):
                raise ValueError(
                    "DSA original expert streaming requires both positive device and conversion budgets"
                )
        elif any(
            getattr(args, name, None) is not None
            for name in ("expert_library", "publisher_expert_mib", "conversion_mib")
        ):
            raise ValueError(
                "original publisher expert options require the GLM wrapper family"
            )
        if args.device is None and (
            args.kernel_library is None
            or (not flat_family and args.runtime_library is None)
        ):
            raise ValueError(
                "native execution requires explicit runtime and kernel libraries"
            )
        cancel = _Cancellation(cancelled)
        if cancel.is_set():
            raise ExecutionCancelled("native family load cancelled")
        for name in (
            "context",
            "runtime_mib",
            "staging_mib",
            "snapshot_mib",
            "transfer_mib",
            "layers_per_range",
            "max_tokens",
        ):
            value = getattr(args, name)
            if type(value) is not int or value <= 0:
                raise ValueError(
                    "positive explicit native family admission required: " + name
                )
        root = _path(args.checkpoint).resolve(strict=True)
        self._artifact_root = root
        aggregate_mib = getattr(args, "aggregate_runtime_mib", None)
        if aggregate_mib is not None and (
            type(aggregate_mib) is not int or aggregate_mib <= 0
        ):
            raise ValueError("positive aggregate runtime MiB required")
        if not root.is_dir():
            raise ValueError("local native family checkpoint directory required")
        raw = read_regular(root / "config.json", max_bytes=1024**2)
        config_digest = hashlib.sha256(raw).hexdigest()
        if len(raw) > 1024 * 1024:
            raise MemoryError("native family config exceeds admission")
        config = strict_json_loads(raw, _pairs)
        if type(config) is not dict or config.get("model_type") != args.family:
            raise ValueError(
                "configured native family differs from checkpoint identity"
            )
        from ..source_scope import (
            require_checkpoint_inventory_admission,
            source_family_for_identity,
        )

        source_family = source_family_for_identity(args.family)
        source_backend = _source_backend(args)
        require_checkpoint_inventory_admission(
            root,
            family=source_family,
            model_type=args.family,
            backend=source_backend,
            max_metadata_bytes=args.staging_mib * 1024**2,
        )
        if args.family == "glm5_next":
            from ..publisher_loading.publisher_family_contracts import (
                component_contract,
            )

            config = component_contract(config, arithmetic="fp32").text_config
        self.vocabulary = (
            (config.get("unpadded_vocab_size") or config["vocab_size"])
            if args.family == "inkling_text"
            else config["vocab_size"]
        )
        eos = config.get("eos_token_id")
        self.stops = [] if eos is None else [eos] if type(eos) is int else list(eos)
        tokenizer_path = _path(args.tokenizer or root / "tokenizer.json").resolve(
            strict=True
        )
        if tokenizer_path.stat().st_size > args.staging_mib * 1024**2:
            raise MemoryError("tokenizer exceeds native metadata admission")
        from tokenizers import Tokenizer

        tokenizer_bytes = read_regular(
            tokenizer_path, max_bytes=args.staging_mib * 1024**2
        )
        tokenizer_digest = hashlib.sha256(tokenizer_bytes).hexdigest()
        self.tokenizer = Tokenizer.from_str(tokenizer_bytes.decode("utf-8"))
        del tokenizer_bytes
        files = {root / "config.json", tokenizer_path}
        parsed_digests = {
            root / "config.json": config_digest,
            tokenizer_path: tokenizer_digest,
        }
        parsed_stamps = {}
        files.update(
            _path(path).resolve(strict=True)
            for path in (
                args.runtime_library,
                args.kernel_library,
                getattr(args, "public_runtime_library", None),
                args.expert_library,
            )
            if path is not None
        )
        manifest = None
        ple_bindings = None
        ple_inventory = None
        ple_manifest = getattr(args, "ple_manifest", None)
        ple_budget = getattr(args, "ple_cache_mib", None)
        if getattr(args, "stream_ple", False):
            if ple_manifest is not None:
                raise ValueError(
                    "choose derived publisher PLE bindings or an explicit manifest"
                )
            if (
                args.family != "qwen4_exp_text"
                or args.device is not None
                or type(ple_budget) is not int
                or ple_budget <= 0
            ):
                raise ValueError(
                    "native CPU Qwen4 PLE streaming requires positive cache admission"
                )
            from ..publisher_checkpoint.storage import snapshot
            from ..publisher_loading.publisher_weight_mapping import qwen4_ple_bindings

            ple_inventory = snapshot(
                root,
                max_metadata_bytes=args.staging_mib * 1024**2,
                max_tensors=200000,
                max_shards=4096,
            )
            ple_bindings = qwen4_ple_bindings(ple_inventory, config)
            if not ple_bindings:
                raise ValueError("checkpoint contains no configured PLE layers")
        if ple_manifest is not None:
            if args.family != "qwen4_exp_text" or args.device is not None:
                raise ValueError(
                    "PLE row streaming requires the native CPU Qwen4 text decoder"
                )
            if type(ple_budget) is not int or ple_budget <= 0:
                raise ValueError("explicit positive PLE cache admission required")
            path = _path(ple_manifest).resolve(strict=True)
            if not path.is_relative_to(root):
                raise ValueError("PLE manifest escapes admitted checkpoint root")
            document = read_regular(path, max_bytes=1024**2)
            parsed_digests[path] = hashlib.sha256(document).hexdigest()
            if len(document) > 1024**2:
                raise MemoryError("PLE bindings exceed metadata admission")
            specification = strict_json_loads(document, _pairs)
            if (
                type(specification) is not dict
                or set(specification) != {"version", "bindings"}
                or specification["version"] != 1
                or type(specification["bindings"]) is not list
            ):
                raise ValueError("version-one explicit PLE binding inventory required")
            ple_bindings = {}
            for binding in specification["bindings"]:
                if type(binding) is not dict or set(binding) != {"layer", "tensors"}:
                    raise ValueError("PLE binding requires layer and ordered tensors")
                layer, names = binding["layer"], binding["tensors"]
                if (
                    type(layer) is not int
                    or layer < 0
                    or layer in ple_bindings
                    or type(names) is not list
                    or not names
                    or any(type(name) is not str or not name for name in names)
                ):
                    raise ValueError("invalid or duplicate PLE layer binding")
                ple_bindings[layer] = names
            files.add(path)
        elif ple_budget is not None and not getattr(args, "stream_ple", False):
            raise ValueError("PLE cache admission requires an explicit manifest")
        if (
            flat_family
            and args.family != "glm_moe_dsa"
            and any(
                getattr(args, name, None) is not None
                for name in (
                    "expert_manifest",
                    "expert_kernel",
                    "expert_cache_mib",
                    "expert_work_mib",
                )
            )
        ):
            raise ValueError(
                "flat native family operator requires its complete resident checkpoint inventory"
            )
        if args.expert_manifest is not None:
            from ..experts.expert_runtime import SparseExpertManifest

            if (args.device is None and not args.expert_kernel) or any(
                type(value) is not int or value <= 0
                for value in (args.expert_cache_mib, args.expert_work_mib)
            ):
                raise ValueError(
                    "packed execution requires explicit kernel/cache/work admission"
                )
            manifest_path = _path(args.expert_manifest).resolve(strict=True)
            if not manifest_path.is_relative_to(root):
                raise ValueError("expert manifest must be inside admitted model root")
            manifest_stamp = _stamp(manifest_path.stat())
            manifest = SparseExpertManifest.read(manifest_path)
            if _stamp(_path(manifest_path).stat()) != manifest_stamp:
                raise ValueError("expert manifest changed during admission")
            parsed_stamps[manifest_path] = manifest_stamp
            if manifest.architecture != args.family:
                raise ValueError(
                    "packed manifest family differs from configured decoder"
                )
            # The v1 packed-expert manifest records the destination payload
            # format, but not the source tensor dtype/arithmetic or the exact
            # family wrapper/backend tuple that produced it.  Those fields
            # are required to bind a concrete P02 matrix row; inferring them
            # from the architecture label would turn candidate rows into an
            # accidental allowlist.  Refuse this CLI route before resolving
            # expert payload paths or constructing a storage/provider owner.
            raise ValueError(
                "packed expert manifest lacks source-dtype and exact P02 tuple "
                "provenance; native-family packed experts are restricted until "
                "the complete source chain is recorded"
            )
        elif any(
            value is not None
            for value in (
                args.expert_kernel,
                args.expert_cache_mib,
                args.expert_work_mib,
            )
        ):
            raise ValueError("expert options require an explicit packed manifest")
        files.update(root.glob("*.safetensors"))
        index = _path(root / "model.safetensors.index.json")
        self._shard_inventory = set(root.glob("*.safetensors"))
        self._index_present = index.exists()
        if index.is_file():
            files.add(index)
            document = read_regular(index, max_bytes=16 * 1024**2)
            parsed_digests[index] = hashlib.sha256(document).hexdigest()
            if len(document) > 16 * 1024**2:
                raise MemoryError("native shard index exceeds admission")
            mapping = json.loads(document, object_pairs_hook=_pairs).get("weight_map")
            if type(mapping) is not dict or any(
                type(value) is not str for value in mapping.values()
            ):
                raise ValueError("exact native checkpoint shard mapping required")
            for name in set(mapping.values()):
                path = _path(root / name).resolve(strict=True)
                if not path.is_relative_to(root):
                    raise ValueError("native checkpoint shard escapes model root")
                files.add(path)
        digest = hashlib.sha256()
        self._artifacts = {}
        for path in sorted(files, key=str):
            path = _path(path).resolve(strict=True)
            before = path.stat()
            if path in parsed_stamps and _stamp(before) != parsed_stamps[path]:
                raise ValueError(
                    "parsed native manifest changed before artifact admission"
                )
            if not path.is_file():
                raise ValueError("regular native artifact required")
            digest.update(str(path).encode())
            stamp, content_sha256 = hash_stable_file(
                path,
                before,
                digest,
                cancel,
                noun="native",
                cancelled_message="native artifact admission cancelled",
            )
            expected = parsed_digests.get(path)
            if expected is not None and content_sha256 != expected:
                raise ValueError("native metadata changed before artifact admission")
            self._artifacts[path] = stamp
        self.checkpoint_identity = digest.hexdigest()
        registry_key = (self._key, self.checkpoint_identity)
        with _LOCK:
            owner = _REGISTRY.get(registry_key)
            if owner is None and flat_family and args.device is None:
                owner = _FlatOwner(root, args, manifest, config)
                _REGISTRY[registry_key] = owner
            if owner is None and args.device is not None:
                owner = _DeviceOwner(root, args, manifest, config)
                _REGISTRY[registry_key] = owner
            if owner is None:
                from ..families.mixtral.mixtral_public_adapters import (
                    NativeMixtralPublicAdapters,
                )
                from ..families.qwen35.qwen35_public_adapters import (
                    NativeQwen35PublicAdapters,
                )
                from ..families.qwen4.qwen4_public_adapters import (
                    NativeQwen4PublicAdapters,
                )
                from ..families.glm.glm_dsa_public_adapters import (
                    NativeGlmDsaPublicAdapters,
                )

                types = {
                    "mixtral": NativeMixtralPublicAdapters,
                    "qwen3_5_moe_text": NativeQwen35PublicAdapters,
                    "qwen4_exp_text": NativeQwen4PublicAdapters,
                    "glm_moe_dsa": NativeGlmDsaPublicAdapters,
                }
                suffix = hashlib.sha256(repr(registry_key).encode()).hexdigest()[:24]
                runtime = resource = ple_store = None
                try:
                    provider = None
                    if ple_bindings is not None:
                        from ..publisher_checkpoint.storage import snapshot
                        from ..families.qwen4.qwen4_ple_store import Qwen4PLEStore

                        inventory = ple_inventory or snapshot(
                            root,
                            max_metadata_bytes=args.staging_mib * 1024**2,
                            max_tensors=200000,
                            max_shards=4096,
                        )
                        ple_store = Qwen4PLEStore(
                            inventory,
                            config,
                            ple_bindings,
                            max_bytes=ple_budget * 1024**2,
                        )
                    if manifest is not None:
                        from ..cli.olmoe_cli import _kernel_resources
                        from ..experts.expert_runtime import SparseExpertRuntime
                        from ..families.mixtral.mixtral_streamed_experts import (
                            MixtralStreamedExperts,
                        )
                        from ..families.qwen35.qwen35_streamed_experts import (
                            Qwen35StreamedExperts,
                        )
                        from ..families.qwen4.qwen4_streamed_experts import (
                            Qwen4StreamedExperts,
                        )

                        kernels, resource = _kernel_resources(
                            root, args.expert_kernel, args.expert_cache_mib / 1024
                        )
                        if kernels is None:
                            raise ValueError(
                                "explicit compiled packed-expert kernel required"
                            )
                        runtime = SparseExpertRuntime(
                            root,
                            manifest,
                            capacity_bytes=args.expert_cache_mib * 1024**2,
                            kernels=kernels,
                            preferred_kernel=args.expert_kernel,
                            allow_kernel_fallback=False,
                        )
                        provider_types = {
                            "mixtral": MixtralStreamedExperts,
                            "qwen3_5_moe_text": Qwen35StreamedExperts,
                            "qwen4_exp_text": Qwen4StreamedExperts,
                        }
                        mixtral = args.family == "mixtral"
                        if args.family == "glm_moe_dsa":
                            from ..families.glm.glm_dsa_streamed_experts import (
                                GlmDsaStreamedExperts,
                            )

                            provider = GlmDsaStreamedExperts(
                                runtime,
                                config,
                                max_work_bytes=args.expert_work_mib * 1024**2,
                            )
                        else:
                            provider = provider_types[args.family](
                                runtime,
                                layer_ids=tuple(
                                    str(index)
                                    for index in range(config["num_hidden_layers"])
                                ),
                                hidden_size=config["hidden_size"],
                                intermediate_size=config[
                                    "intermediate_size"
                                    if mixtral
                                    else "moe_intermediate_size"
                                ],
                                expert_count=config[
                                    "num_local_experts" if mixtral else "num_experts"
                                ],
                                selected_experts=config["num_experts_per_tok"],
                                max_work_bytes=args.expert_work_mib * 1024**2,
                            )
                    ple_options = (
                        {"ple_provider": ple_store} if ple_store is not None else {}
                    )
                    expert_options = {"expert_provider": provider}
                    if args.family == "qwen3_5_moe_text":
                        expert_options["context_tokens"] = args.context
                    owner = types[args.family](
                        args.runtime_library,
                        kernel_library=args.kernel_library,
                        model_directory=root,
                        max_staging_bytes=args.staging_mib * 1024**2,
                        max_snapshot_bytes=args.snapshot_mib * 1024**2,
                        max_batch_rows=args.prefill_chunk,
                        max_resource_bytes=(
                            aggregate_mib
                            if aggregate_mib is not None
                            else args.runtime_mib
                            * 2
                            * (
                                2
                                * (
                                    (
                                        config["num_hidden_layers"]
                                        + args.layers_per_range
                                        - 1
                                    )
                                    // args.layers_per_range
                                )
                                + 1
                            )
                        )
                        * 1024**2,
                        segment_id="oa-native-segment-" + suffix,
                        edge_id="oa-native-edge-" + suffix,
                        **expert_options,
                        **ple_options,
                    )
                    # Registered callbacks borrow these resources for process
                    # lifetime; retain them even if edge registration fails.
                    owner.operator_expert_runtime, owner.operator_kernel_resource = (
                        runtime,
                        resource,
                    )
                    owner.operator_ple_store = ple_store
                    owner.register()
                    _REGISTRY[registry_key] = owner
                except BaseException as primary:
                    if owner is not None and owner.registered_segment:
                        _REGISTRY[registry_key] = owner
                    else:
                        previous = getattr(primary, "cleanup", None)
                        pending = [previous] if callable(previous) else []
                        pending.extend(
                            value.close
                            for value in (ple_store, runtime, resource)
                            if value is not None
                            and callable(getattr(value, "close", None))
                        )

                        def cleanup_construction():
                            while pending:
                                pending[0]()
                                pending.pop(0)

                        try:
                            cleanup_construction()
                        except BaseException as cleanup:
                            from ..failure_reporting import retain_cleanup_failure

                            retain_cleanup_failure(
                                primary,
                                cleanup_construction,
                                cleanup,
                                "native bank construction cleanup retained: ",
                            )
                    raise
            if args.device is None and not flat_family and not owner.registered_edge:
                owner.register()
        try:
            self.service = owner.create_execution_service(
                config,
                checkpoint_identity=self.checkpoint_identity,
                context_tokens=args.context,
                native_memory_bytes=args.runtime_mib * 1024**2,
                layers_per_range=args.layers_per_range,
                max_transfer_bytes=args.transfer_mib * 1024**2,
                max_new_tokens=args.context,
                max_sessions=2,
                prefill_chunk_tokens=args.prefill_chunk,
            )
            self.session_id = self.service.open_session()
            self._bank_owner = owner
            self._artifacts_unchanged()
            if cancel.is_set():
                raise ExecutionCancelled("native family service load cancelled")
        except BaseException as error:
            cleanup_failed_session(
                error, self.close, "native family session cleanup remains pending: "
            )
            raise

    def _artifacts_unchanged(self):
        root = _path(self._artifact_root)
        if (
            set(root.glob("*.safetensors")) != self._shard_inventory
            or _path(root / "model.safetensors.index.json").exists()
            != self._index_present
        ):
            raise ValueError(
                "native checkpoint shard inventory changed after admission"
            )
        for path, stamp in self._artifacts.items():
            if _stamp(_path(path).stat()) != stamp:
                raise ValueError(
                    "native artifact changed after admission: " + str(path)
                )

    @_reject_session_reentry
    def run(
        self,
        args,
        *,
        emit=None,
        cancelled=None,
        checkpoint_sink=None,
        max_checkpoint_bytes=0,
    ):
        with self._lock:
            _admit_checkpoint_publication(checkpoint_sink, max_checkpoint_bytes)
            if self._closed:
                raise RuntimeError("native family session is closed")
            self._artifacts_unchanged()
            key = tuple((name, str(getattr(args, name, None))) for name, _ in self._key)
            if key != self._key:
                raise ValueError("native session options changed after admission")
            tokens = json.loads(args.token_ids)
            if (
                type(tokens) is not list
                or not tokens
                or len(tokens) > args.context
                or any(
                    type(token) is not int or not 0 <= token < self.vocabulary
                    for token in tokens
                )
            ):
                raise ValueError("bounded native prompt token inventory required")
            stops = tuple(self.stops) + tuple(args.stop_token_id)
            if any(
                type(token) is not int or not 0 <= token < self.vocabulary
                for token in stops
            ):
                raise ValueError("invalid native stop token ID")
            prefixes = parse_stop_prefixes(
                getattr(args, "stop_prefix", ()),
                self.vocabulary,
                invalid="invalid native stop prefix",
                unique="bounded unique native stop-prefix inventory required",
            )
            sampling = sampling_policy(args)
            if sampling.top_k > self.vocabulary:
                raise ValueError("sampling top-k exceeds admitted model vocabulary")
            require_cache_budget(
                args, "explicit complete-cache transport budget required"
            )
            self._restore_or_reset(args)
            result = self.service.generate(
                self.session_id,
                tokens,
                max_new_tokens=args.max_tokens,
                stop_ids=stops,
                stop_prefixes=prefixes,
                cancel=_Cancellation(cancelled),
                on_event=provisional_token_events(emit),
                sampling=sampling,
                checkpoint_sink=checkpoint_sink,
                max_checkpoint_bytes=max_checkpoint_bytes,
                application_identity=self.checkpoint_identity,
            )
            generated = list(result.token_ids)
            cache_receipt = self._save_cache(args)
            return dict(
                generated_ids=generated,
                text=self.tokenizer.decode(generated, skip_special_tokens=True),
                family=args.family,
                checkpoint_identity=self.checkpoint_identity,
                finish_reason=result.finish_reason,
                context_tokens=result.context_tokens,
                sampling=dict(vars(sampling)),
                cache=cache_receipt,
                numerical_parity_verified=False,
                platform_certified=False,
            )

    @_reject_session_reentry
    def expert_telemetry_sources(self):
        """Return the exact expert runtimes/stores this session executes through.

        Bank owners are process-lifetime registry entries shared by sessions
        with the same artifact identity, so counters are per checkpoint bank.
        """
        with self._lock:
            owner = self._bank_owner
        if owner is None:
            return ()
        sources = []
        for name in ("expert_runtime", "operator_expert_runtime", "store"):
            value = getattr(owner, name, None)
            if (
                value is not None
                and callable(getattr(value, "status", None))
                and value not in sources
            ):
                sources.append(value)
        return tuple(sources)

    @_reject_session_reentry
    def close(self):
        with self._lock:
            # Do not admit inference against an owner whose shutdown has
            # started. If service cleanup fails, retain it for a close retry.
            self._closed = True
            if self.service is not None:
                self.service.close()
                self.service = None
            self.session_id, self.tokenizer, self._bank_owner = None, None, None


def main(argv=None):
    args = parser().parse_args(argv)
    return run_publisher_cli(args, PublisherSession)


__all__ = ["parser", "PublisherSession", "main"]

if __name__ == "__main__":
    raise SystemExit(main())
