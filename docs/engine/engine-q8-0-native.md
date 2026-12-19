# Compiled Q8_0 Kernel

`NativeQ8_0ExpertBackend` in `openagent.adaptive_engine.experts.native_q8_0_expert` is an optional Numba kernel for the [Q8_0 expert format](engine-q8-0.md). It compiles in nopython mode with `nogil=True`, `fastmath=False` and no disk cache. It downloads nothing and builds no C library. If Numba is missing or `NUMBA_DISABLE_JIT=1`, the backend is unavailable and `execute` raises `RuntimeError`; there is no Python-loop fallback. Specialisations compile on first use, so a compile error can surface after the runtime has reported available. The implementation is not replaced by another implementation.

## Selection

```python
from openagent.adaptive_engine.experts.expert_kernels import ExpertKernelRegistry
from openagent.adaptive_engine.experts.native_q8_0_expert import NativeQ8_0ExpertBackend

registry = ExpertKernelRegistry()
registry.register(NativeQ8_0ExpertBackend(max_scratch_bytes=1024 * 1024))
backend = registry.resolve(
    dtype="q8_0", preferred="q8_0-numba", allow_fallback=False,
)
output = backend.execute(
    source, inputs, routes, hidden_size=hidden, intermediate_size=intermediate,
)
```

The backend is named `q8_0-numba` with priority 100. Once registered, ordinary Q8_0 resolution can select it without a preferred name. The default registry is unchanged and resolves Q8_0 to `q8_0-numpy`. The OLMoE CLI registers it when `--kernel q8_0-numba` is given to `generate` or `verify`.

## Arithmetic and memory

The kernel borrows a uint8 view of the leased payload and decodes each binary16 scale from its sign, exponent and fraction bits, so it needs no Numba float16 support. Codes are signed INT8, including -128. Products and serial reductions are FP32. SiLU uses a sign-dependent sigmoid branch to avoid exponential overflow. Results can differ in the last bits from NumPy/BLAS because the reduction order differs.

Explicit scratch is `4 * intermediate_size` bytes, one FP32 activation vector reused for all tokens and experts (`scratch_bytes(h, i)`). `max_scratch_bytes` is checked before a lease is acquired. Inputs, outputs, contiguity copies, routes, compiler resources, payload storage and the page cache are outside that budget. One lease is active at a time and no borrowed array outlives a call.

Payload length and dimensions are checked before native access. Every scale is checked in the kernel before arithmetic, including for zero-weight routes. A non-finite scale becomes `ValueError`; a non-finite projection, activation or accumulation becomes `ArithmeticError`. Either is raised only after the borrowed array has been dropped, and no output is returned. Unexpected dispatcher exceptions are re-raised outside the lease with traceback frames and cause chains cleared, so a retained exception cannot keep an mmap open. This discards compiler tracebacks on purpose.

## Tests

```text
.venv\Scripts\python.exe -W error -m unittest tests.engine.test_native_q8_0_expert -v
```

The tests run real nopython code. They check all 65,536 binary16 patterns against Python's `struct` decoder, compare hand-built payloads with the scalar byte oracle, exercise extreme scales, corruption, overflow, scratch preflight and mmap cleanup, and run disabled JIT in a separate process. The generated LLVM is inspected for array-allocation calls in the numerical function; that check is specific to the tested Numba version (0.68.0).

## Limits

No benchmark of the kernel is provided, and no accelerator kernel, upstream parity test, model-quality evaluation or cross-platform compiler certification. The OLMoE smoke measurement is in [engine-q8-0.md](engine-q8-0.md).
