# K3 Hybrid Continuation View

This opt-in mapping enables the whole-model harness to compare a hybrid (KDA plus MLA) Kimi K3 candidate with the unchanged publisher implementation. It maps cache coordinates between the two physical layouts. The mapping alone does not demonstrate numerical parity or establish equality of the full physical cache. The harness is described in [engine-wholemodel-validation.md](../../../docs/engine/engine-wholemodel-validation.md).

## Enabling

Set `hybrid_cache_alignment: true` on both concrete factories: `k3_projection:create_k3_projected_candidate_adapter` and `k3_vendor:create_k3_expanded_authoritative_adapter`. Both then use the full `vendor_cache_schema`, the layout `kimi-k3-expanded-kv-kfirst-continuation-history-v1`, and an explicit `execution_config`. The kernel-one convolution comparison leaves need the empty shapes returned by `empty_comparison_shapes`. The candidate's projection tolerance must still equal the manifest's cache tolerance.

## Pinned sources

The publisher text source was read at revision `f831ab66814297da540d832a5235f8e904f29d06`; its UTF-8 bytes have SHA-256 `9e3564c70ac21854ce5a090cc946c5dc76b70d1050ef50840449181a20fff44a`. Both KDA paths request transposed state, which the inspected FLA revision `3e52d5abb6ad85312846f39c3e946c2e9881a823` defines as V-first. `k3_alignment.FLA_SOURCES` (imported from `k3_execution.fla_contract`) lists the six FLA files that define the state layout and the convolution; these must be source artifacts of the oracle manifest and must match the modules actually loaded. This FLA revision is a supported dependency contract and not a statement about which FLA the publisher originally installed. Only Triton `ShortConvolution` instances are accepted; other dependency bytes, module paths, convolution backends or geometries fail closed.

## Coordinate mapping

- Recurrent state is canonicalised as `[1, heads, key, value]`.
- Publisher convolution buffers are `[1, heads*dim, kernel]` and hold pre-convolution inputs oldest first. The next append shifts out element zero. The comparison view reshapes the head-major channels and keeps `[1:]`, which matches the native oldest-first `kernel-1` history. No discarded tap is invented on the native side.
- Every full publisher buffer and raw recurrent matrix is kept as separate `Observation` evidence. The candidate likewise keeps all raw snapshot leaves, local positions, compressed latent and rotary rows and MLA projection weights. Same-role comparisons include the raw evidence; unlike raw layouts are never compared across roles.
- MLA uses the normalised-latent forward projection described in the main page. Only those MLA leaves are marked numerically uncertified.

## Limits

The KDA mapping does not certify the native recurrence or any continuation output. Open items are a compatible pinned FLA installation, review of dependencies beyond the six files, loading of the publisher wrapper on an accelerator, full-buffer physical equality (the native side has no counterpart of the oldest convolution tap), numerical parity of MLA and KDA, and the vision scope.
