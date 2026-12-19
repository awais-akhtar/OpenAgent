"""Adaptive heterogeneous model compiler and runtime for OpenAgent.

Imports are lazy so the lightweight device probe can run inside an isolated
accelerator environment without importing the full OpenAgent application.
"""

from importlib import import_module
from typing import Any


__version__ = "0.5.0"

_EXPORTS = {
    "Glm5VisionEncoder": ("families.glm.glm5_vision", "Glm5VisionEncoder"),
    "Glm5MultimodalDecoder": ("families.glm.glm5_multimodal", "Glm5MultimodalDecoder"),
    "GroupedContinuation": ("recovery.grouped_continuation", "GroupedContinuation"),
    "InklingPublisherExperts": (
        "families.inkling.inkling_publisher_experts",
        "InklingPublisherExperts",
    ),
    "Qwen4PublisherExperts": (
        "families.qwen4.qwen4_publisher_experts",
        "Qwen4PublisherExperts",
    ),
    "InklingMTP": ("families.inkling.inkling_mtp", "InklingMTP"),
    "Glm5PublisherExperts": (
        "families.glm.glm5_publisher_experts",
        "Glm5PublisherExperts",
    ),
    "load_publisher_glm5_text_decoder": (
        "families.glm.publisher_glm5_loader",
        "load_publisher_glm5_text_decoder",
    ),
    "open_publisher_glm5_text_service": (
        "execution_factories",
        "open_publisher_glm5_text_service",
    ),
    "PublisherMediaProcessor": (
        "publisher_loading.publisher_media_processor",
        "PublisherMediaProcessor",
    ),
    "PublisherTensorReader": (
        "publisher_loading.publisher_tensor_reader",
        "PublisherTensorReader",
    ),
    "TensorSlice": ("publisher_loading.publisher_tensor_reader", "TensorSlice"),
    "IndexedContinuationStore": (
        "recovery.indexed_continuation_store",
        "IndexedContinuationStore",
    ),
    "MultimodalSessionExecutor": (
        "serving.multimodal_session",
        "MultimodalSessionExecutor",
    ),
    "open_native_conditional_directory_service": (
        "execution_factories",
        "open_native_conditional_directory_service",
    ),
    "ResourceLedger": ("residency.resource_ledger", "ResourceLedger"),
    "FlatNativeSession": ("serving.flat_native_session", "FlatNativeSession"),
    "open_flat_native_directory_service": (
        "execution_factories",
        "open_flat_native_directory_service",
    ),
    "PackedFP8TensorParallelProjections": (
        "experts.packed_tensor_parallel",
        "PackedFP8TensorParallelProjections",
    ),
    "BF16TensorParallelProjections": (
        "distributed.bf16_tensor_parallel",
        "BF16TensorParallelProjections",
    ),
    "ProjectionDispatch": ("experts.projection_dispatch", "ProjectionDispatch"),
    "V41DistributedOptions": (
        "families.deepseek.v41_distributed_session",
        "V41DistributedOptions",
    ),
    "OwnedResources": ("residency.owned_resources", "OwnedResources"),
    "NativeOriginalExperts": (
        "experts.native_original_experts",
        "NativeOriginalExperts",
    ),
    "K3VideoInput": ("k3_execution.video_input", "K3VideoInput"),
    "BudgetedExecutorFactory": ("serving.executor_budget", "BudgetedExecutorFactory"),
    "TorchMixtralExperts": (
        "families.mixtral.torch_mixtral_experts",
        "TorchMixtralExperts",
    ),
    "rotate_device_iq3": ("experts.device_iq3_rotation", "rotate_device_iq3"),
    "TorchInklingDecoder": (
        "families.inkling.torch_inkling_decoder",
        "TorchInklingDecoder",
    ),
    "TorchGlm5NextDecoder": ("families.glm.torch_glm5_decoder", "TorchGlm5NextDecoder"),
    "TorchGlmDsaDecoder": ("families.glm.torch_glm_dsa_decoder", "TorchGlmDsaDecoder"),
    "DeviceGlmDsaExperts": (
        "families.glm.device_glm_dsa_experts",
        "DeviceGlmDsaExperts",
    ),
    "PackedMXFP4TensorParallelProjections": (
        "experts.packed_tensor_parallel",
        "PackedMXFP4TensorParallelProjections",
    ),
    "create_device_glm_dsa_execution_service": (
        "execution_factories",
        "create_device_glm_dsa_execution_service",
    ),
    "open_device_glm_dsa_directory_service": (
        "execution_factories",
        "open_device_glm_dsa_directory_service",
    ),
    "open_device_inkling_directory_service": (
        "execution_factories",
        "open_device_inkling_directory_service",
    ),
    "open_device_glm5_directory_service": (
        "execution_factories",
        "open_device_glm5_directory_service",
    ),
    "create_device_inkling_execution_service": (
        "execution_factories",
        "create_device_inkling_execution_service",
    ),
    "create_device_glm5_execution_service": (
        "execution_factories",
        "create_device_glm5_execution_service",
    ),
    "create_device_mixtral_execution_service": (
        "execution_factories",
        "create_device_mixtral_execution_service",
    ),
    "open_device_mixtral_directory_service": (
        "execution_factories",
        "open_device_mixtral_directory_service",
    ),
    "TorchMixtralDecoder": (
        "families.mixtral.torch_mixtral_decoder",
        "TorchMixtralDecoder",
    ),
    "TorchMixtralSnapshot": (
        "families.mixtral.torch_mixtral_decoder",
        "TorchMixtralSnapshot",
    ),
    "NativeServiceBatch": ("serving.service_batch", "NativeServiceBatch"),
    "ServiceBatchResult": ("serving.service_batch", "ServiceBatchResult"),
    "DurableContinuationStore": (
        "recovery.continuation_store",
        "DurableContinuationStore",
    ),
    "Qwen4StreamedExperts": (
        "families.qwen4.qwen4_streamed_experts",
        "Qwen4StreamedExperts",
    ),
    "pack_qwen4_experts": (
        "families.qwen4.qwen4_streamed_experts",
        "pack_qwen4_experts",
    ),
    "Qwen35StreamedExperts": (
        "families.qwen35.qwen35_streamed_experts",
        "Qwen35StreamedExperts",
    ),
    "pack_qwen35_experts": (
        "families.qwen35.qwen35_streamed_experts",
        "pack_qwen35_experts",
    ),
    "NativeQwen35PublicAdapters": (
        "families.qwen35.qwen35_public_adapters",
        "NativeQwen35PublicAdapters",
    ),
    "NativeQwen35Range": ("families.qwen35.native_qwen35_ranges", "NativeQwen35Range"),
    "NativeQwen35Edge": ("families.qwen35.native_qwen35_ranges", "NativeQwen35Edge"),
    "NativeQwen4PublicAdapters": (
        "families.qwen4.qwen4_public_adapters",
        "NativeQwen4PublicAdapters",
    ),
    "NativeQwen4Edge": ("families.qwen4.native_qwen4_edge", "NativeQwen4Edge"),
    "NativeQwen4Range": ("families.qwen4.native_qwen4_ranges", "NativeQwen4Range"),
    "NativeMixtralPublicAdapters": (
        "families.mixtral.mixtral_public_adapters",
        "NativeMixtralPublicAdapters",
    ),
    "NativeMixtralEdge": ("families.mixtral.native_mixtral_edge", "NativeMixtralEdge"),
    "NativeMixtralRange": (
        "families.mixtral.native_mixtral_ranges",
        "NativeMixtralRange",
    ),
    "MixtralRangeSnapshot": (
        "families.mixtral.native_mixtral_ranges",
        "MixtralRangeSnapshot",
    ),
    "IQ3Grid": ("experts.iq3_lattice", "IQ3Grid"),
    "NativeIQ3ExpertBackend": ("experts.iq3_expert", "NativeIQ3ExpertBackend"),
    "decode_iq3": ("experts.iq3_lattice", "decode_iq3"),
    "encode_iq3": ("experts.iq3_lattice", "encode_iq3"),
    "rotate_iq3": ("experts.iq3_lattice", "rotate_iq3"),
    "save_executor_cache": ("recovery.cache_file_recovery", "save_executor_cache"),
    "load_executor_cache": ("recovery.cache_file_recovery", "load_executor_cache"),
    "TensorRangeBinding": ("experts.expert_packing", "TensorRangeBinding"),
    "pack_mixtral_experts": (
        "families.mixtral.mixtral_streamed_experts",
        "pack_mixtral_experts",
    ),
    "mixtral_metadata_fingerprint": (
        "families.mixtral.native_mixtral_decoder",
        "mixtral_metadata_fingerprint",
    ),
    "MIXTRAL_PUBLISHER_VARIANTS": (
        "families.mixtral.mixtral_inventory",
        "MIXTRAL_PUBLISHER_VARIANTS",
    ),
    "mixtral_publisher_contract": (
        "families.mixtral.mixtral_inventory",
        "publisher_contract",
    ),
    "MixtralStreamedExperts": (
        "families.mixtral.mixtral_streamed_experts",
        "MixtralStreamedExperts",
    ),
    "write_mixtral_cache": (
        "families.mixtral.mixtral_cache_recovery",
        "write_mixtral_cache",
    ),
    "restore_mixtral_cache": (
        "families.mixtral.mixtral_cache_recovery",
        "restore_mixtral_cache",
    ),
    "launch_distributed_execution": (
        "distributed.distributed_launcher",
        "launch_distributed_execution",
    ),
    "load_k3_projection_shard": (
        "publisher_checkpoint.k3_adapter",
        "load_k3_projection_shard",
    ),
    "load_v41_projection_shard": (
        "publisher_checkpoint.v41_adapter",
        "load_v41_projection_shard",
    ),
    "write_qwen4_cache": ("families.qwen4.qwen4_cache_recovery", "write_qwen4_cache"),
    "restore_qwen4_cache": (
        "families.qwen4.qwen4_cache_recovery",
        "restore_qwen4_cache",
    ),
    "K3BatchExecution": ("k3_execution.batch", "K3BatchExecution"),
    "K3BatchResult": ("k3_execution.batch", "K3BatchResult"),
    "K3BatchSnapshot": ("k3_execution.batch", "K3BatchSnapshot"),
    "create_k3_batch_execution": ("execution_factories", "create_k3_batch_execution"),
    "DistributedExecutionService": (
        "distributed.distributed_execution",
        "DistributedExecutionService",
    ),
    "ProjectionShard": ("distributed.tensor_parallel", "ProjectionShard"),
    "TensorParallelProjections": (
        "distributed.tensor_parallel",
        "TensorParallelProjections",
    ),
    "load_projection_shard": ("distributed.tensor_parallel", "load_projection_shard"),
    "DiskExpertStore": ("experts.expert_store", "DiskExpertStore"),
    "ExpertRegion": ("experts.expert_store", "ExpertRegion"),
    "routed_swiglu": ("experts.expert_store", "routed_swiglu"),
    "routed_swiglu_batch": ("experts.expert_store", "routed_swiglu_batch"),
    "DEFAULT_EXPERT_KERNELS": ("experts.expert_store", "DEFAULT_EXPERT_KERNELS"),
    "ExpertKernelRegistry": ("experts.expert_kernels", "ExpertKernelRegistry"),
    "KernelBackendInfo": ("experts.expert_kernels", "KernelBackendInfo"),
    "KernelCapabilities": ("experts.expert_kernels", "KernelCapabilities"),
    "KernelEvidence": ("experts.expert_kernels", "KernelEvidence"),
    "NumPyRoutedSwiGLUBackend": ("experts.expert_kernels", "NumPyRoutedSwiGLUBackend"),
    "ExpertTierManager": ("experts.expert_tiers", "ExpertTierManager"),
    "ResidencyTier": ("experts.expert_tiers", "ResidencyTier"),
    "PromotionPhase": ("experts.expert_tiers", "PromotionPhase"),
    "InMemoryAccelerator": ("experts.expert_tiers", "InMemoryAccelerator"),
    "ExpertLayer": ("experts.expert_runtime", "ExpertLayer"),
    "RoutePredictor": ("experts.expert_runtime", "RoutePredictor"),
    "SparseExpertManifest": ("experts.expert_runtime", "SparseExpertManifest"),
    "SparseExpertRuntime": ("experts.expert_runtime", "SparseExpertRuntime"),
    "ExpertLayerBinding": ("experts.expert_packing", "ExpertLayerBinding"),
    "ExpertTensorBinding": ("experts.expert_packing", "ExpertTensorBinding"),
    "pack_safetensors_experts": ("experts.expert_packing", "pack_safetensors_experts"),
    "pack_safetensors_directory_int8": (
        "experts.expert_packing",
        "pack_safetensors_directory_int8",
    ),
    "OlmoeConfig": ("families.olmoe.olmoe", "OlmoeConfig"),
    "OlmoeModel": ("families.olmoe.olmoe", "OlmoeModel"),
    "olmoe_metadata_fingerprint": (
        "families.olmoe.olmoe",
        "olmoe_metadata_fingerprint",
    ),
    "pack_olmoe_experts": ("families.olmoe.olmoe", "pack_olmoe_experts"),
    "OlmoeService": ("families.olmoe.olmoe_service", "OlmoeService"),
    "OlmoeChatDecoder": ("families.olmoe.olmoe_service", "OlmoeChatDecoder"),
    "ChatMessage": ("families.olmoe.olmoe_service", "ChatMessage"),
    "AdaptiveCompiler": ("compiler", "AdaptiveCompiler"),
    "AdaptiveExecutionEngine": ("runtime", "AdaptiveExecutionEngine"),
    "NativeExecutionService": ("execution_service", "NativeExecutionService"),
    "NativeExecutionQueue": ("serving.execution_queue", "NativeExecutionQueue"),
    "SamplingPolicy": ("sampling", "SamplingPolicy"),
    "TokenSampler": ("sampling", "TokenSampler"),
    "ReplayCheckpoint": ("recovery.session_recovery", "ReplayCheckpoint"),
    "save_replay_checkpoint": ("recovery.session_recovery", "save_replay_checkpoint"),
    "load_replay_checkpoint": ("recovery.session_recovery", "load_replay_checkpoint"),
    "GenerationFuture": ("serving.execution_queue", "GenerationFuture"),
    "GenerationDeadlineExceeded": ("serving.execution_queue", "GenerationDeadlineExceeded"),
    "ExecutionQueueClosed": ("serving.execution_queue", "ExecutionQueueClosed"),
    "ExecutionSessionStatus": ("execution_service", "ExecutionSessionStatus"),
    "ExecutionSessionSnapshot": ("execution_service", "ExecutionSessionSnapshot"),
    "ExecutionMeasurement": ("execution_measurement", "ExecutionMeasurement"),
    "measure_generation": ("execution_measurement", "measure_generation"),
    "measure_publisher_generation": (
        "execution_measurement",
        "measure_publisher_generation",
    ),
    "VerificationCommand": ("integration_verification", "VerificationCommand"),
    "VerificationPlan": ("integration_verification", "VerificationPlan"),
    "PlatformEvidence": ("integration_verification", "PlatformEvidence"),
    "verify_integration": ("integration_verification", "verify_integration"),
    "SerializedExpertProvider": (
        "experts.shared_expert_provider",
        "SerializedExpertProvider",
    ),
    "K3Libraries": ("execution_factories", "K3Libraries"),
    "create_k3_execution_service": (
        "execution_factories",
        "create_k3_execution_service",
    ),
    "create_v41_execution_service": (
        "execution_factories",
        "create_v41_execution_service",
    ),
    "create_publisher_v41_execution_service": (
        "execution_factories",
        "create_publisher_v41_execution_service",
    ),
    "PublisherV41Execution": ("v41_execution", "PublisherV41Execution"),
    "publisher_v41_dspark_session": (
        "execution_factories",
        "publisher_v41_dspark_session",
    ),
    "SpeculativeDecoder": ("v41_execution", "SpeculativeDecoder"),
    "AutoregressiveDraftProposer": ("v41_execution", "AutoregressiveDraftProposer"),
    "create_dspark_decoder": ("v41_execution", "create_dspark_decoder"),
    "NativePublisherV41Arithmetic": ("v41_execution", "NativePublisherV41Arithmetic"),
    "DevicePublisherV41Arithmetic": ("v41_execution", "DevicePublisherV41Arithmetic"),
    "DevicePublisherV41Execution": ("v41_execution", "DevicePublisherV41Execution"),
    "GlmDsaStreamedExperts": (
        "families.glm.glm_dsa_streamed_experts",
        "GlmDsaStreamedExperts",
    ),
    "TorchGlmDsaExperts": ("families.glm.torch_glm_dsa_experts", "TorchGlmDsaExperts"),
    "pack_glm_dsa_experts": (
        "families.glm.glm_dsa_streamed_experts",
        "pack_glm_dsa_experts",
    ),
    "MetalK3Policy": ("k3_execution", "MetalK3Policy"),
    "V41GenerationBoundary": (
        "families.deepseek.v41_generation_recovery",
        "V41GenerationBoundary",
    ),
    "RankRecoveryCheckpoint": (
        "recovery.distributed_recovery",
        "RankRecoveryCheckpoint",
    ),
    "RankGenerationRecoveryCheckpoint": (
        "recovery.distributed_recovery",
        "RankGenerationRecoveryCheckpoint",
    ),
    "PublisherVideoInput": (
        "publisher_loading.publisher_media_inputs",
        "PublisherVideoInput",
    ),
    "Qwen35MultimodalDecoder": (
        "families.qwen35.qwen35_multimodal",
        "Qwen35MultimodalDecoder",
    ),
    "assemble_k3_media_evidence": (
        "k3_execution.exact_evidence_files",
        "assemble_media_evidence",
    ),
    "launch_recovered_distributed_execution": (
        "recovery.distributed_recovery",
        "launch_recovered_distributed_execution",
    ),
    "save_publisher_v41_checkpoint": ("v41_execution", "save_publisher_v41_checkpoint"),
    "load_publisher_v41_checkpoint": ("v41_execution", "load_publisher_v41_checkpoint"),
    "NativeTensorOps": ("native_ops.native_tensor_ops", "NativeTensorOps"),
    "V41Execution": ("v41_execution", "V41Execution"),
    "V41Config": ("v41_execution", "V41Config"),
    "K3Execution": ("k3_execution", "K3Execution"),
    "K3Config": ("k3_execution", "K3Config"),
    "save_k3_checkpoint": ("k3_execution", "save_k3_checkpoint"),
    "load_k3_checkpoint": ("k3_execution", "load_k3_checkpoint"),
    "PublisherCheckpoint": ("publisher_checkpoint", "PublisherCheckpoint"),
    "PublisherCheckpointService": (
        "publisher_checkpoint",
        "PublisherCheckpointService",
    ),
    "PublisherManifestBudgets": ("publisher_artifact_manifest", "ManifestBudgets"),
    "create_publisher_artifact_manifest": (
        "publisher_artifact_manifest",
        "create_manifest",
    ),
    "verify_publisher_artifact_manifest": (
        "publisher_artifact_manifest",
        "verify_manifest",
    ),
    "save_publisher_artifact_manifest": (
        "publisher_artifact_manifest",
        "save_manifest",
    ),
    "ScalableSession": ("scalable_execution", "ScalableSession"),
    "ScalableExecutor": ("scalable_execution", "ScalableExecutor"),
    "create_scalable_service": ("scalable_execution", "create_scalable_service"),
    "DurablePagedCache": ("scalable_execution", "DurablePagedCache"),
    "K3CompressedStateCodec": ("scalable_execution", "K3CompressedStateCodec"),
    "bind_compressed_k3_session": ("scalable_execution", "bind_compressed_k3_session"),
    "ExecutionLimits": ("execution_service", "ExecutionLimits"),
    "GenerationResult": ("execution_service", "GenerationResult"),
    "ExecutionCancelled": ("execution_service", "ExecutionCancelled"),
    "DirectHardwareClient": ("accelerators.device_runtime", "DirectHardwareClient"),
    "OpenVINOExpertBackend": ("experts.openvino_expert", "OpenVINOExpertBackend"),
    "NativeExpertBackend": ("experts.native_expert", "NativeExpertBackend"),
    "TorchExpertBackend": ("experts.torch_expert", "TorchExpertBackend"),
    "VulkanRoutedSwiGLUBackend": ("experts.vulkan_expert", "VulkanRoutedSwiGLUBackend"),
    "HFMoeAdapter": ("hf_moe", "HFMoeAdapter"),
    "HFMoeManifest": ("hf_moe", "HFMoeManifest"),
    "OlmoeBatch": ("families.olmoe.olmoe_batch", "OlmoeBatch"),
    "ContinuousOlmoeService": (
        "families.olmoe.olmoe_continuous",
        "ContinuousOlmoeService",
    ),
    "OlmoeSegmentEngine": ("families.olmoe.olmoe_segments", "OlmoeSegmentEngine"),
    "OlmoeEdge": ("families.olmoe.olmoe_segments", "OlmoeEdge"),
    "write_segment_snapshot": ("segments.segment_snapshot", "write_segment_snapshot"),
    "restore_segment_snapshot": (
        "segments.segment_snapshot",
        "restore_segment_snapshot",
    ),
    "write_native_snapshot": (
        "segments.native_segment_snapshot",
        "write_native_snapshot",
    ),
    "restore_native_snapshot": (
        "segments.native_segment_snapshot",
        "restore_native_snapshot",
    ),
    "SegmentBridge": ("segments.segment_abi", "SegmentBridge"),
    "NativeSegmentBridge": ("segments.native_segment_bridge", "NativeSegmentBridge"),
    "SegmentABIError": ("segments.segment_abi", "SegmentABIError"),
    "SegmentABICloseError": ("segments.segment_abi", "SegmentABICloseError"),
    "NativeSegmentMath": ("segments.segment_abi", "NativeSegmentMath"),
    "tune_olmoe_threads": ("families.olmoe.olmoe_autotune", "tune_olmoe_threads"),
    "VectorizedExpertBackend": ("experts.vectorized_expert", "VectorizedExpertBackend"),
    "PackedRoutedSwiGLUBackend": ("experts.packed_expert", "PackedRoutedSwiGLUBackend"),
    "PackedInt4Backend": ("experts.packed_expert", "PackedInt4Backend"),
    "NativePackedExpertBackend": (
        "experts.native_packed_expert",
        "NativePackedExpertBackend",
    ),
    "Q8_0ExpertBackend": ("experts.q8_0_expert", "Q8_0ExpertBackend"),
    "NativeQ8_0ExpertBackend": (
        "experts.native_q8_0_expert",
        "NativeQ8_0ExpertBackend",
    ),
    "Q8_1ExpertBackend": ("experts.q8_1_expert", "Q8_1ExpertBackend"),
    "NativeQ8_1ExpertBackend": (
        "experts.native_q8_1_expert",
        "NativeQ8_1ExpertBackend",
    ),
    "LowBitExpertBackend": ("experts.lowbit_expert", "LowBitExpertBackend"),
    "NativeLowBitExpertBackend": (
        "experts.native_lowbit_expert",
        "NativeLowBitExpertBackend",
    ),
    "LatticeContract": ("experts.e8_lattice_expert", "LatticeContract"),
    "E8LatticeExpertBackend": ("experts.e8_lattice_expert", "E8LatticeExpertBackend"),
    "NativeE8LatticeExpertBackend": (
        "experts.native_e8_lattice_expert",
        "NativeE8LatticeExpertBackend",
    ),
    "convert_q8_0_experts": ("experts.q8_0_conversion", "convert_experts"),
    "Q4_0ExpertBackend": ("experts.q4_0_expert", "Q4_0ExpertBackend"),
    "NativeQ4_0ExpertBackend": (
        "experts.native_q4_0_expert",
        "NativeQ4_0ExpertBackend",
    ),
    "convert_q4_0_experts": ("experts.q4_0_conversion", "convert_experts"),
    "Q4_1ExpertBackend": ("experts.q4_1_expert", "Q4_1ExpertBackend"),
    "NativeQ4_1ExpertBackend": (
        "experts.native_q4_1_expert",
        "NativeQ4_1ExpertBackend",
    ),
    "convert_q4_1_experts": ("experts.q4_1_conversion", "convert_experts"),
    "Q5_0ExpertBackend": ("experts.q5_0_expert", "Q5_0ExpertBackend"),
    "NativeQ5_0ExpertBackend": (
        "experts.native_q5_0_expert",
        "NativeQ5_0ExpertBackend",
    ),
    "convert_q5_0_experts": ("experts.q5_0_conversion", "convert_experts"),
    "Q5_1ExpertBackend": ("experts.q5_1_expert", "Q5_1ExpertBackend"),
    "NativeQ5_1ExpertBackend": (
        "experts.native_q5_1_expert",
        "NativeQ5_1ExpertBackend",
    ),
    "NativeFP8BlockExpertBackend": (
        "experts.native_fp8_block_expert",
        "NativeFP8BlockExpertBackend",
    ),
    "FP8BlockExpertBackend": ("experts.fp8_block_expert", "FP8BlockExpertBackend"),
    "MXFP4ExpertBackend": ("experts.mxfp4_expert", "MXFP4ExpertBackend"),
    "NativeMXFP4ExpertBackend": (
        "experts.native_mxfp4_expert",
        "NativeMXFP4ExpertBackend",
    ),
    "GroupedInt4ExpertBackend": (
        "experts.grouped_int4_expert",
        "GroupedInt4ExpertBackend",
    ),
    "NativeGroupedInt4ExpertBackend": (
        "experts.native_grouped_int4_expert",
        "NativeGroupedInt4ExpertBackend",
    ),
    "convert_q5_1_experts": ("experts.q5_1_conversion", "convert_experts"),
    "NativeSegmentExecutor": (
        "segments.native_segment_executor",
        "NativeSegmentExecutor",
    ),
    "SegmentRange": ("segments.segment_edge_runtime", "SegmentRange"),
    "NativeOlmoePublicAdapters": (
        "segments.segment_edge_adapters",
        "NativeOlmoePublicAdapters",
    ),
    "SegmentEdgeExecution": ("segments.segment_edge_runtime", "SegmentEdgeExecution"),
    "SegmentEdgeSnapshot": ("segments.segment_edge_runtime", "SegmentEdgeSnapshot"),
    "SegmentEdgeError": ("segments.segment_edge_runtime", "SegmentEdgeError"),
    "create_segment_edge_execution_service": (
        "execution_factories",
        "create_segment_edge_execution_service",
    ),
    "NativeOlmoeSegmentEngine": (
        "families.olmoe.native_olmoe_segments",
        "NativeOlmoeSegmentEngine",
    ),
    "NativeOlmoeEdge": ("families.olmoe.native_olmoe_segments", "NativeOlmoeEdge"),
    "NativeLeasedOlmoeSegmentEngine": (
        "families.olmoe.native_leased_olmoe_segments",
        "NativeLeasedOlmoeSegmentEngine",
    ),
    "NativeExecutionError": (
        "segments.native_segment_executor",
        "NativeExecutionError",
    ),
    "IndependentMixtralDecoder": (
        "families.mixtral.native_mixtral",
        "IndependentMixtralDecoder",
    ),
    "NativeMixtralDecoder": (
        "families.mixtral.native_mixtral_decoder",
        "NativeMixtralDecoder",
    ),
    "MixtralSnapshot": ("families.mixtral.native_mixtral_decoder", "MixtralSnapshot"),
    "create_mixtral_execution_service": (
        "execution_factories",
        "create_mixtral_execution_service",
    ),
    "create_qwen4_execution_service": (
        "execution_factories",
        "create_qwen4_execution_service",
    ),
    "create_streamed_mixtral_directory_service": (
        "execution_factories",
        "create_streamed_mixtral_directory_service",
    ),
    "NativeQwen35TextDecoder": (
        "families.qwen35.native_qwen35",
        "NativeQwen35TextDecoder",
    ),
    "IndependentGlmDsaDecoder": (
        "families.glm.independent_glm_dsa",
        "IndependentGlmDsaDecoder",
    ),
    "NativeGlmDsaDecoder": ("families.glm.native_glm_dsa", "NativeGlmDsaDecoder"),
    "NativeGlmDsaRange": ("families.glm.native_glm_dsa_ranges", "NativeGlmDsaRange"),
    "NativeGlmDsaEdge": ("families.glm.native_glm_dsa_ranges", "NativeGlmDsaEdge"),
    "NativeGlmDsaPublicAdapters": (
        "families.glm.glm_dsa_public_adapters",
        "NativeGlmDsaPublicAdapters",
    ),
    "GlmDsaSnapshot": ("families.glm.native_glm_dsa", "GlmDsaSnapshot"),
    "create_glm_dsa_execution_service": (
        "execution_factories",
        "create_glm_dsa_execution_service",
    ),
    "open_native_glm_dsa_directory_service": (
        "execution_factories",
        "open_native_glm_dsa_directory_service",
    ),
    "open_native_kimi_linear_directory_service": (
        "execution_factories",
        "open_native_kimi_linear_directory_service",
    ),
    "IndependentQwen4TextDecoder": (
        "families.qwen4.independent_qwen4",
        "IndependentQwen4TextDecoder",
    ),
    "NativeQwen4TextDecoder": ("families.qwen4.native_qwen4", "NativeQwen4TextDecoder"),
    "NativeGlm5NextTextDecoder": (
        "families.glm.native_glm5_next",
        "NativeGlm5NextTextDecoder",
    ),
    "IndependentDeepseekV4Decoder": (
        "families.deepseek.independent_deepseek_v4",
        "IndependentDeepseekV4Decoder",
    ),
    "NativeDeepseekV4Decoder": (
        "families.deepseek.native_deepseek_v4",
        "NativeDeepseekV4Decoder",
    ),
    "IndependentInklingDecoder": (
        "families.inkling.independent_inkling",
        "IndependentInklingDecoder",
    ),
    "NativeInklingDecoder": ("families.inkling.native_inkling", "NativeInklingDecoder"),
    "NativeKimiKDA": ("families.kimi.native_kimi", "NativeKimiKDA"),
    "IndependentKimiLinearDecoder": (
        "families.kimi.independent_kimi",
        "IndependentKimiLinearDecoder",
    ),
    "NativeKimiLinearDecoder": ("families.kimi.native_kimi", "NativeKimiLinearDecoder"),
    "read_native_text_checkpoint": (
        "native_ops.native_checkpoint",
        "read_native_text_checkpoint",
    ),
    "CheckpointReadLimits": ("native_ops.native_checkpoint", "CheckpointReadLimits"),
    "NativeLibraries": ("native_libraries", "NativeLibraries"),
    "TorchK3Router": ("k3_execution.routing", "TorchK3Router"),
    "FLAK3Mixer": ("k3_execution.fla_mixer", "FLAK3Mixer"),
    "FLAK3Policy": ("k3_execution.fla_mixer", "FLAK3Policy"),
    "K3BF16Arithmetic": ("k3_execution.bf16_arithmetic", "K3BF16Arithmetic"),
    "open_publisher_v41_service": ("execution_factories", "open_publisher_v41_service"),
    "retry_checkpoint_cleanup": (
        "native_ops.native_checkpoint",
        "retry_checkpoint_cleanup",
    ),
    "CheckpointLoadCancelled": (
        "native_ops.native_checkpoint",
        "CheckpointLoadCancelled",
    ),
    "load_native_text_decoder": (
        "native_ops.native_checkpoint",
        "load_native_text_decoder",
    ),
    "read_native_multimodal_checkpoint": (
        "native_ops.native_checkpoint",
        "read_native_multimodal_checkpoint",
    ),
    "load_native_multimodal_decoder": (
        "native_ops.native_checkpoint",
        "load_native_multimodal_decoder",
    ),
    "NativeQwen35Vision": (
        "families.qwen35.native_qwen35_vision",
        "NativeQwen35Vision",
    ),
    "Qwen4VisionEncoder": ("families.qwen4.qwen4_vision", "Qwen4VisionEncoder"),
    "Qwen4MultimodalDecoder": (
        "families.qwen4.qwen4_multimodal",
        "Qwen4MultimodalDecoder",
    ),
    "InklingMultimodalDecoder": (
        "families.inkling.inkling_multimodal",
        "InklingMultimodalDecoder",
    ),
    "InklingMediaEncoder": ("families.inkling.inkling_media", "InklingMediaEncoder"),
    "AdmissionScheduler": ("serving.admission_scheduler", "AdmissionScheduler"),
    "Qwen4PLEStore": ("families.qwen4.qwen4_ple_store", "Qwen4PLEStore"),
    "NativeMediaOps": ("native_ops.native_media_ops", "NativeMediaOps"),
    "PUBLISHER_VARIANTS": (
        "publisher_loading.publisher_family_contracts",
        "PUBLISHER_VARIANTS",
    ),
    "component_contract": (
        "publisher_loading.publisher_family_contracts",
        "component_contract",
    ),
    "KimiK3DenseMLAConfig": (
        "families.kimi.native_kimi_k3_decoder",
        "KimiK3DenseMLAConfig",
    ),
    "NativeKimiK3DenseMLA": (
        "families.kimi.native_kimi_k3_decoder",
        "NativeKimiK3DenseMLA",
    ),
    "KimiK3KDAConfig": ("families.kimi.native_kimi_k3_kda", "KimiK3KDAConfig"),
    "NativeKimiK3KDA": ("families.kimi.native_kimi_k3_kda", "NativeKimiK3KDA"),
    "KimiK3MoEConfig": ("families.kimi.native_kimi_k3_moe", "KimiK3MoEConfig"),
    "NativeKimiK3MoE": ("families.kimi.native_kimi_k3_moe", "NativeKimiK3MoE"),
    "KimiK3HybridConfig": ("families.kimi.native_kimi_k3_hybrid", "KimiK3HybridConfig"),
    "NativeKimiK3Hybrid": ("families.kimi.native_kimi_k3_hybrid", "NativeKimiK3Hybrid"),
    "load_native_kimi_k3_fixture": (
        "families.kimi.native_kimi_k3_checkpoint",
        "load_native_kimi_k3_fixture",
    ),
    "hybrid_fixture_document": (
        "families.kimi.native_kimi_k3_checkpoint",
        "hybrid_fixture_document",
    ),
    "NativeDeepSeekV41Quant": (
        "families.deepseek.native_deepseek_v41_quant",
        "NativeDeepSeekV41Quant",
    ),
    "NativeMXFP4": ("experts.native_mxfp4", "NativeMXFP4"),
    "NativeDeepSeekV41Index": ("families.deepseek.native_deepseek_v41_index", "NativeDeepSeekV41Index"),
    "NativeDeepSeekV41CED": (
        "families.deepseek.native_deepseek_v41_ced",
        "NativeDeepSeekV41CED",
    ),
    "DeepSeekV41CEDConfig": (
        "families.deepseek.native_deepseek_v41_ced",
        "DeepSeekV41CEDConfig",
    ),
    "load_native_ced_fixture": (
        "families.deepseek.native_deepseek_v41_checkpoint",
        "load_native_ced_fixture",
    ),
    "ced_fixture_document": (
        "families.deepseek.native_deepseek_v41_checkpoint",
        "ced_fixture_document",
    ),
    "NativeDeepSeekV41Engram": (
        "families.deepseek.native_deepseek_v41_engram",
        "NativeDeepSeekV41Engram",
    ),
    "NativeDeepSeekV41MHC": ("families.deepseek.native_deepseek_v41_mhc", "NativeDeepSeekV41MHC"),
    "inspect_native_kimi_k3_vendor_checkpoint": (
        "families.kimi.native_kimi_k3_vendor_checkpoint",
        "inspect_native_kimi_k3_vendor_checkpoint",
    ),
    "IndependentQwen35TextDecoder": (
        "families.qwen35.independent_qwen35",
        "IndependentQwen35TextDecoder",
    ),
    "CompiledGatedDeltaKernel": (
        "families.mixtral.native_mixtral_delta",
        "CompiledGatedDeltaKernel",
    ),
    "pack_expert": ("experts.packed_expert", "pack_expert"),
    "decode_expert": ("experts.packed_expert", "decode_expert"),
    "validate_olmoe": ("families.olmoe.olmoe_validation", "validate_olmoe"),
    "DirectHardwareError": ("accelerators.device_runtime", "DirectHardwareError"),
    "HardwareProfiler": ("accelerators.hardware", "HardwareProfiler"),
    "IRLevel": ("ir", "IRLevel"),
    "IRNode": ("ir", "IRNode"),
    "IRValue": ("ir", "IRValue"),
    "ModelFrontend": ("frontends", "ModelFrontend"),
    "ModelFormatError": ("frontends", "ModelFormatError"),
    "ModelIR": ("ir", "ModelIR"),
    "OpCode": ("ir", "OpCode"),
    "TensorSpec": ("ir", "TensorSpec"),
    "UniversalAdapter": ("universal_engine", "UniversalAdapter"),
    "ModelRoute": ("universal_engine", "ModelRoute"),
    "ModelManifest": ("universal_engine", "ModelManifest"),
    "UniversalEngine": ("universal_engine", "UniversalEngine"),
    "UniversalSession": ("universal_engine", "UniversalSession"),
    # Phase 1B
    "Phase1BOptimizedSession": ("serving.session_optimizer", "Phase1BOptimizedSession"),
    "wrap_universal_session_with_phase1b": (
        "serving.session_optimizer",
        "wrap_universal_session_with_phase1b",
    ),
    "phase1b_state_directory": ("serving.session_optimizer", "phase1b_state_directory"),
    "JITWeightPinner": ("serving.memory_pinning", "JITWeightPinner"),
    "JITPinRequest": ("serving.memory_pinning", "JITPinRequest"),
    "SmartPinningStrategy": ("serving.memory_pinning", "SmartPinningStrategy"),
    "AdaptivePinBudget": ("serving.memory_pinning", "AdaptivePinBudget"),
    "AdvancedAsyncIOPool": ("residency.async_io_engine", "AdvancedAsyncIOPool"),
    "IORequest": ("residency.async_io_engine", "IORequest"),
    "IOCoalescer": ("residency.async_io_engine", "IOCoalescer"),
    "AdvancedAsyncExecution": ("residency.async_io_engine", "AdvancedAsyncExecution"),
    # Phase 1C
    "Phase1COptimizedSession": ("prefetch_session_adapter", "Phase1COptimizedSession"),
    "wrap_phase1b_with_phase1c": (
        "prefetch_session_adapter",
        "wrap_phase1b_with_phase1c",
    ),
    "AffinityClusterMap": ("affinity_prefetch", "AffinityClusterMap"),
    "ExtendedPrefetchController": ("affinity_prefetch", "ExtendedPrefetchController"),
    "Phase1CKernelRegistry": (
        "cpu_kernels.model_kernel_registry",
        "Phase1CKernelRegistry",
    ),
    "DirectIOReader": ("residency.direct_io_reader", "DirectIOReader"),
    # Phase 1D
    "Phase1DOptimizedSession": (
        "cpu_kernels.cpu_kernel_adapter",
        "Phase1DOptimizedSession",
    ),
    "wrap_phase1c_with_phase1d": (
        "cpu_kernels.cpu_kernel_adapter",
        "wrap_phase1c_with_phase1d",
    ),
    "Phase1DKernelDispatch": (
        "cpu_kernels.cpu_kernel_dispatch",
        "Phase1DKernelDispatch",
    ),
    "SwiGLUKernel": ("cpu_kernels.cpu_kernel_dispatch", "SwiGLUKernel"),
    "FusedGLMKernel": ("cpu_kernels.cpu_kernel_dispatch", "FusedGLMKernel"),
    "QwenSharedKernel": ("cpu_kernels.cpu_kernel_dispatch", "QwenSharedKernel"),
    "DeepSeekMoEKernel": ("cpu_kernels.cpu_kernel_dispatch", "DeepSeekMoEKernel"),
    "RoutingMarkovChain": ("speculative.speculative_placement", "RoutingMarkovChain"),
    "SpeculativePlacementEngine": (
        "speculative.speculative_placement",
        "SpeculativePlacementEngine",
    ),
    "GrammarSpeculativeDecoder": (
        "speculative.grammar_speculative_decoder",
        "GrammarSpeculativeDecoder",
    ),
    "GrammarMode": ("speculative.grammar_speculative_decoder", "GrammarMode"),
    # Phase 1E
    "Phase1EOptimizedSession": (
        "cpu_kernels.aot_kernel_adapter",
        "Phase1EOptimizedSession",
    ),
    "wrap_phase1d_with_phase1e": (
        "cpu_kernels.aot_kernel_adapter",
        "wrap_phase1d_with_phase1e",
    ),
    "Phase1EKernelDispatch": ("cpu_kernels.aot_kernel_cache", "Phase1EKernelDispatch"),
    "AotKernelCache": ("cpu_kernels.aot_kernel_cache", "AotKernelCache"),
    "AvxSwiGLUDispatch": ("cpu_kernels.aot_kernel_cache", "AvxSwiGLUDispatch"),
    "ArcGPUExpertBackend": ("cpu_kernels.aot_kernel_cache", "ArcGPUExpertBackend"),
    # Phase 1F
    "FamilyHookWirer": ("hook_wiring", "FamilyHookWirer"),
    "NativeRoutingBridge": ("hook_wiring", "NativeRoutingBridge"),
    "HookWiringRegistry": ("hook_wiring", "HookWiringRegistry"),
    "wire_session": ("hook_wiring", "wire_session"),
    "wire_batch_logits": ("hook_wiring", "wire_batch_logits"),
    "detect_family": ("hook_wiring", "detect_family"),
    # Phase 1G
    "Phase1GOptimizedSession": (
        "speculative.draft_model_adapter",
        "Phase1GOptimizedSession",
    ),
    "wrap_phase1e_with_phase1g": (
        "speculative.draft_model_adapter",
        "wrap_phase1e_with_phase1g",
    ),
    "NgramDraftModel": ("speculative.draft_model", "NgramDraftModel"),
    "NgramLanguageModel": ("speculative.draft_model", "NgramLanguageModel"),
    "SmallModelDraftAdapter": ("speculative.draft_model", "SmallModelDraftAdapter"),
    "PrefixCacheDraftModel": ("speculative.draft_model", "PrefixCacheDraftModel"),
    "Phase1GDraftSelector": ("speculative.draft_model", "Phase1GDraftSelector"),
    # Phase 1H
    "Phase1HNPUSession": ("accelerators.npu_routing_offload", "Phase1HNPUSession"),
    "wrap_phase1g_with_phase1h": ("accelerators.npu_routing_offload", "wrap_phase1g_with_phase1h"),
    "NPURoutingDispatch": ("accelerators.npu_routing_offload", "NPURoutingDispatch"),
    "RoutingMLPSpec": ("accelerators.npu_routing_offload", "RoutingMLPSpec"),
    "OpenVINONPUBackend": ("accelerators.npu_routing_offload", "OpenVINONPUBackend"),
    "DirectMLNPUBackend": ("accelerators.npu_routing_offload", "DirectMLNPUBackend"),
    # Phase 2A — shared expert store
    "SharedExpertEntry": ("experts.shared_expert_store", "SharedExpertEntry"),
    "SharedExpertStoreShard": ("experts.shared_expert_store", "SharedExpertStoreShard"),
    "SharedExpertStoreRegistry": (
        "experts.shared_expert_store",
        "SharedExpertStoreRegistry",
    ),
    "SharedExpertLease": ("experts.shared_expert_store", "SharedExpertLease"),
    "open_shared_expert_store": (
        "experts.shared_expert_store",
        "open_shared_expert_store",
    ),
    "expert_registry_metrics": ("experts.shared_expert_store", "registry_metrics"),
    # Phase 2B — shared KV cache
    "KVBlock": ("serving.shared_kv_cache", "KVBlock"),
    "PrefixKVEntry": ("serving.shared_kv_cache", "PrefixKVEntry"),
    "SharedKVCacheShard": ("serving.shared_kv_cache", "SharedKVCacheShard"),
    "SharedKVCacheRegistry": ("serving.shared_kv_cache", "SharedKVCacheRegistry"),
    "SharedKVLease": ("serving.shared_kv_cache", "SharedKVLease"),
    "open_shared_kv_cache": ("serving.shared_kv_cache", "open_shared_kv_cache"),
    "kv_registry_metrics": ("serving.shared_kv_cache", "kv_registry_metrics"),
    # Phase 2C — continuous batching
    "RequestState": ("serving.continuous_batching", "RequestState"),
    "BatchRequest": ("serving.continuous_batching", "BatchRequest"),
    "SchedulerConfig": ("serving.continuous_batching", "SchedulerConfig"),
    "ContinuousBatchScheduler": (
        "serving.continuous_batching",
        "ContinuousBatchScheduler",
    ),
    "BatchWorker": ("serving.continuous_batching", "BatchWorker"),
    "MultiSessionBatchEngine": (
        "serving.continuous_batching",
        "MultiSessionBatchEngine",
    ),
    "wait_for_request": ("serving.continuous_batching", "wait_for_request"),
    # Phase 2 adapter
    "Phase2MultiSessionService": (
        "serving.multi_session_service",
        "Phase2MultiSessionService",
    ),
    "Phase2SessionHandle": ("serving.multi_session_service", "Phase2SessionHandle"),
    "create_multi_session_service": (
        "serving.multi_session_service",
        "create_multi_session_service",
    ),
    # Phase 2 memory manager
    "MemorySnapshot": ("serving.memory_pressure_manager", "MemorySnapshot"),
    "MemoryThresholds": ("serving.memory_pressure_manager", "MemoryThresholds"),
    "SystemMemoryProbe": ("serving.memory_pressure_manager", "SystemMemoryProbe"),
    "Phase2MemoryManager": ("serving.memory_pressure_manager", "Phase2MemoryManager"),
    # Phase 2 forward bridge
    "ForwardSlot": ("serving.forward_bridge", "ForwardSlot"),
    "Phase2ForwardBridge": ("serving.forward_bridge", "Phase2ForwardBridge"),
    # Phase 2 request queue
    "RequestPriority": ("serving.request_queue", "RequestPriority"),
    "TokenBucket": ("serving.request_queue", "TokenBucket"),
    "QueueFullError": ("serving.request_queue", "QueueFullError"),
    "Phase2RequestQueue": ("serving.request_queue", "Phase2RequestQueue"),
    # Phase 2 session pool
    "SessionLease": ("serving.session_pool", "SessionLease"),
    "Phase2SessionPool": ("serving.session_pool", "Phase2SessionPool"),
    "create_session_pool": ("serving.session_pool", "create_session_pool"),
    # Phase 3 — Tensor Parallel
    "TensorParallelBackend": ("distributed.tensor_parallel_executor", "TensorParallelBackend"),
    "TensorParallelConfig": ("distributed.tensor_parallel_executor", "TensorParallelConfig"),
    "TensorParallelCommunicator": (
        "distributed.tensor_parallel_executor",
        "TensorParallelCommunicator",
    ),
    "ColumnParallelLinear": ("distributed.tensor_parallel_executor", "ColumnParallelLinear"),
    "RowParallelLinear": ("distributed.tensor_parallel_executor", "RowParallelLinear"),
    "TensorParallelExpertShard": (
        "distributed.tensor_parallel_executor",
        "TensorParallelExpertShard",
    ),
    "TensorParallelExpertRegistry": (
        "distributed.tensor_parallel_executor",
        "TensorParallelExpertRegistry",
    ),
    "Phase3TensorParallelSession": (
        "distributed.tensor_parallel_executor",
        "Phase3TensorParallelSession",
    ),
    "wrap_session_with_tensor_parallel": (
        "distributed.tensor_parallel_executor",
        "wrap_session_with_tensor_parallel",
    ),
    # Phase 3 — Quantization Engine
    "QuantizationDtype": ("quantization_engine", "QuantizationDtype"),
    "QuantizationConfig": ("quantization_engine", "QuantizationConfig"),
    "QuantizedTensor": ("quantization_engine", "QuantizedTensor"),
    "Int4BlockQuantizer": ("quantization_engine", "Int4BlockQuantizer"),
    "Int8SymmetricQuantizer": ("quantization_engine", "Int8SymmetricQuantizer"),
    "Fp8E4M3Quantizer": ("quantization_engine", "Fp8E4M3Quantizer"),
    "QuantizationCodec": ("quantization_engine", "QuantizationCodec"),
    "QuantizedExpertWeight": ("quantization_engine", "QuantizedExpertWeight"),
    "QuantizedExpertStore": ("quantization_engine", "QuantizedExpertStore"),
    "Phase3QuantizedSession": ("quantization_engine", "Phase3QuantizedSession"),
    "wrap_session_with_quantization": (
        "quantization_engine",
        "wrap_session_with_quantization",
    ),
    # Phase 3 — Load Balancer
    "LoadBalancingStrategy": ("serving.load_balancer", "LoadBalancingStrategy"),
    "ServiceInstanceState": ("serving.load_balancer", "ServiceInstanceState"),
    "HealthCheckResult": ("serving.load_balancer", "HealthCheckResult"),
    "ServiceRegistry": ("serving.load_balancer", "ServiceRegistry"),
    "LoadBalancer": ("serving.load_balancer", "LoadBalancer"),
    "LoadBalancerProxy": ("serving.load_balancer", "LoadBalancerProxy"),
    "Phase3LoadBalancedService": ("serving.load_balancer", "Phase3LoadBalancedService"),
    # Phase 3 — Telemetry Exporter
    "MetricType": ("serving.telemetry_exporter", "MetricType"),
    "LabelSet": ("serving.telemetry_exporter", "LabelSet"),
    "MetricSample": ("serving.telemetry_exporter", "MetricSample"),
    "LatencyHistogram": ("serving.telemetry_exporter", "LatencyHistogram"),
    "MetricFamily": ("serving.telemetry_exporter", "MetricFamily"),
    "TelemetryRegistry": ("serving.telemetry_exporter", "TelemetryRegistry"),
    "PrometheusTextFormatter": (
        "serving.telemetry_exporter",
        "PrometheusTextFormatter",
    ),
    "Phase3TelemetryCollector": (
        "serving.telemetry_exporter",
        "Phase3TelemetryCollector",
    ),
    # Phase 3 — Serving Engine
    "Role": ("serving.serving_engine", "Role"),
    "OpenAIChatMessage": ("serving.serving_engine", "ChatMessage"),
    "CompletionRequest": ("serving.serving_engine", "CompletionRequest"),
    "ChatCompletionRequest": ("serving.serving_engine", "ChatCompletionRequest"),
    "CompletionChoice": ("serving.serving_engine", "CompletionChoice"),
    "ChatCompletionChoice": ("serving.serving_engine", "ChatCompletionChoice"),
    "CompletionResponse": ("serving.serving_engine", "CompletionResponse"),
    "ChatCompletionResponse": ("serving.serving_engine", "ChatCompletionResponse"),
    "StreamChunk": ("serving.serving_engine", "StreamChunk"),
    "UsageStats": ("serving.serving_engine", "UsageStats"),
    "TokenizerAdapter": ("serving.serving_engine", "TokenizerAdapter"),
    "PromptFormatter": ("serving.serving_engine", "PromptFormatter"),
    "ServingEngine": ("serving.serving_engine", "ServingEngine"),
    # Phase 3 — Inference Service (top-level adapter)
    "InferenceServiceConfig": ("serving.inference_service", "InferenceServiceConfig"),
    "InferenceService": ("serving.inference_service", "InferenceService"),
    # Stage 6 — Local AI infrastructure
    # Model download manager
    "ModelDownloadManager": ("model_download_manager", "ModelDownloadManager"),
    "ModelRegistryEntry": ("model_download_manager", "ModelRegistryEntry"),
    "ModelSource": ("model_download_manager", "ModelSource"),
    "SourceKind": ("model_download_manager", "SourceKind"),
    "DownloadJob": ("model_download_manager", "DownloadJob"),
    "DownloadStatus": ("model_download_manager", "DownloadStatus"),
    "huggingface_source": ("model_download_manager", "huggingface_source"),
    "resolve_huggingface_url": ("model_download_manager", "resolve_huggingface_url"),
    "default_registry_entries": ("model_download_manager", "default_registry_entries"),
    # Hardware detection
    "HardwareCapabilities": ("accelerators.hardware_detection", "HardwareCapabilities"),
    "CudaDeviceInfo": ("accelerators.hardware_detection", "CudaDeviceInfo"),
    "IntelGpuInfo": ("accelerators.hardware_detection", "IntelGpuInfo"),
    "NpuInfo": ("accelerators.hardware_detection", "NpuInfo"),
    "CpuInfo": ("accelerators.hardware_detection", "CpuInfo"),
    "detect_hardware": ("accelerators.hardware_detection", "detect_hardware"),
    "get_hardware_capabilities": (
        "accelerators.hardware_detection",
        "get_hardware_capabilities",
    ),
    # GPU adapters
    "GpuAdapter": ("accelerators.gpu_adapters", "GpuAdapter"),
    "CudaAdapter": ("accelerators.gpu_adapters", "CudaAdapter"),
    "IntelArcAdapter": ("accelerators.gpu_adapters", "IntelArcAdapter"),
    "CpuFallbackAdapter": ("accelerators.gpu_adapters", "CpuFallbackAdapter"),
    "AdapterRegistry": ("accelerators.gpu_adapters", "AdapterRegistry"),
    "AdapterBenchmark": ("accelerators.gpu_adapters", "AdapterBenchmark"),
    "build_adapter_registry": ("accelerators.gpu_adapters", "build_adapter_registry"),
    # Phase 1 adaptive engine sub-components (A04–A07)
    "FamilyMediaLifecycle": (
        "evidence.media_lifecycle_evidence",
        "FamilyMediaLifecycle",
    ),
    "FamilyMediaLifecycleRegistry": (
        "evidence.media_lifecycle_evidence",
        "FamilyMediaLifecycleRegistry",
    ),
    "MediaFrame": ("evidence.media_lifecycle_evidence", "MediaFrame"),
    "RNGState": ("evidence.speculative_state_evidence", "RNGState"),
    "SpeculativeStateManager": (
        "evidence.speculative_state_evidence",
        "SpeculativeStateManager",
    ),
    "ExpertShardRange": ("evidence.distributed_shard_evidence", "ExpertShardRange"),
    "DistributedCoordinator": (
        "evidence.distributed_shard_evidence",
        "DistributedCoordinator",
    ),
    "DistributedConsensus": (
        "evidence.distributed_shard_evidence",
        "DistributedConsensus",
    ),
    "DistributedFailureRecovery": (
        "evidence.distributed_shard_evidence",
        "DistributedFailureRecovery",
    ),
    "compute_shard_layout": (
        "evidence.distributed_shard_evidence",
        "compute_shard_layout",
    ),
    "FormatLoaderSpec": (
        "evidence.format_loader_placement_evidence",
        "FormatLoaderSpec",
    ),
    "get_format_spec": ("evidence.format_loader_placement_evidence", "get_format_spec"),
    "require_format_placement": (
        "evidence.format_loader_placement_evidence",
        "require_format_placement",
    ),
    "admitted_formats_for_placement": (
        "evidence.format_loader_placement_evidence",
        "admitted_formats_for_placement",
    ),
    "RouteBinding": ("evidence.route_binding_evidence", "RouteBinding"),
    "all_bindings": ("evidence.route_binding_evidence", "all_bindings"),
    "get_route_binding": ("evidence.route_binding_evidence", "get_route_binding"),
    "require_route_binding": (
        "evidence.route_binding_evidence",
        "require_route_binding",
    ),
    "validate_all_bindings": (
        "evidence.route_binding_evidence",
        "validate_all_bindings",
    ),
}

__all__ = list(_EXPORTS)


def __getattr__(name: str) -> Any:
    target = _EXPORTS.get(name)
    if target is None:
        raise AttributeError(name)
    module_name, attribute = target
    value = getattr(import_module(f"{__name__}.{module_name}"), attribute)
    globals()[name] = value
    return value
