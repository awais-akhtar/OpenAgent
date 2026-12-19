# Caller-Configured E8 Experts

This is an OpenAgent vector-quantisation format with dtype `e8-lattice-caller-v1`. The implementation is not the reference IQ3 codec or an upstream checkpoint format. The caller supplies the codebook and the activation transform. The backend name includes the SHA-256 identity of those tables, so a registry cannot substitute another configuration silently.

## Contract

The E8 lattice is the union of even-sum integer points and the half-integer shift of that lattice (see [Baez, Week 193](https://math.ucr.edu/home/baez/week193.html)). `LatticeContract` checks that every eight-coordinate codebook point has all-integer or all-half-integer coordinates with an even sum. Duplicate, non-finite and off-lattice points are rejected. The codebook holds 1 to 65,536 points.

`root_codebook()` builds zero plus the 240 roots of squared norm two: 112 signed coordinate-pair roots and 128 half-integer sign patterns of even parity. It is a small demonstration codebook, not a reconstruction of an upstream IQ3 index table. `hadamard_transform()` builds a normalised order-eight Sylvester matrix. A caller may supply any 8x8 transform that is orthogonal within an absolute tolerance of 1e-6 after conversion to FP32.

`LatticeContract` stores immutable byte-backed FP32 arrays. Its hash covers the format version, codebook length, ordered codebook bytes and transform bytes, so changing point order or the transform changes the identity. `metadata()` returns the dtype, the hash, the record description and the transform kind.

## Layout and execution

Each eight-weight group of a row is one six-byte record:

| Offset | Field |
| --- | --- |
| 0 | little-endian uint16 codebook index |
| 2 | little-endian FP32 scale |

Gate and up have shape `[intermediate, hidden]`; down has shape `[hidden, intermediate]`. Their row-major records are concatenated with no headers or padding. Both row widths must be multiples of eight, and the payload length is `3*hidden*intermediate/8*6`. The codebook and transform are external metadata and are not embedded in the payload.

Packing rotates each group as `weights @ transform.T`, picks the codebook point with the least squared error after fitting a nonnegative scale, and stores the scale as FP32. Execution rotates the activation as `transform @ input`. With an exactly orthogonal transform the two rotations cancel in the dot product. FP32 rounding and quantisation still change the result, and no model-quality guarantee is made.

Before computing, execution validates every index, scale and reconstructed weight, including zero-weight routes. It borrows one expert at a time and reuses one FP32 intermediate vector. Rotated activations are accumulated in scalar temporaries. The contract tables are resident and are not counted as activation scratch. Packing allocates caller-sized output and codebook-sized fitting arrays.

```python
from openagent.adaptive_engine.experts.e8_lattice_expert import (
    E8LatticeExpertBackend, LatticeContract, root_codebook,
    hadamard_transform, pack_expert,
)
from openagent.adaptive_engine.experts.expert_kernels import MappingPayloadSource

configuration = LatticeContract(root_codebook(), hadamard_transform())
payload = pack_expert(gate, up, down, configuration)
backend = E8LatticeExpertBackend(configuration)
result = backend.execute(
    MappingPayloadSource({"expert": payload}), hidden, [("expert", 1.0)],
    hidden_size=hidden_size, intermediate_size=intermediate_size,
)
```

`NativeE8LatticeExpertBackend` (`native_e8_lattice_expert.py`) runs the same bytes through a Numba nopython CPU kernel. If Numba is missing or disabled it refuses to execute rather than using the scalar kernel. The registry requires the exact contract-bound backend name and disables fallback for this dtype.

## Tests and limits

`tests/engine/test_e8_lattice_expert.py` compares hand-built records with a separate struct decoder. It covers signed scales, non-square projections, transform application, root geometry, immutable identities, malformed indices, invalid scales, overflow, scratch limits, real nopython execution, disabled JIT, and chained exceptions over mmap leases. An inspection of the compiled loop checks that it allocates no Numba-managed numeric arrays.

Persisted `ExpertLayer` manifests, the SafeTensors model packer, OLMoE snapshots and the model gateway do not accept this codec. Doing so would require serialising the exact codebook and transform with each model.

The published [Colibri format notes](https://github.com/JustVugg/colibri/blob/ce370e87d7b623d7759b52ec2007d75fc5b0e87e/docs/FORMATS.md) describe an E8/IQ3 format with 98-byte, 256-weight super-blocks, parity signs, binary16 super-scales and a block-diagonal FWHT activation rotation. Compatibility would need the ordered index table, bit offsets, sign and parity rules, the scale equations and the exact rotation order. The six-byte records here implement none of that, so no IQ3 compression ratio, reference compatibility or GPU speed follows from this API.
