# Metal Validation

`tests/engine/test_metal_certification.py` checks `TorchExpertBackend(device="mps")` against the NumPy backend on Apple GPUs. It can only run on macOS with PyTorch MPS. Skipped tests, CPU differential tests, mocked device discovery and CUDA runs are not Metal results.

## Running on a Mac

Use macOS with an MPS-capable GPU and Python 3.11 or later, in a fresh virtual environment, from the repository root:

```sh
python3 -m venv .venv-metal
. .venv-metal/bin/activate
python -m pip install -e '.[engine-torch]'
python -m pip freeze
sw_vers
system_profiler SPHardwareDataType SPDisplaysDataType
OPENAGENT_CERTIFY_METAL=1 PYTORCH_ENABLE_MPS_FALLBACK=0 python -m tests.engine.test_metal_certification
```

Keep the command, exit status, full output, hardware and OS details, dependency versions and source revision. No model downloads or external data are needed.

## Pass criteria

Both tests must run with exit status zero and no skips, errors or failures. With opt-in set, Windows, missing torch or MPS, allocation failures, or an enabled or unset CPU fallback all fail rather than skip. Without `OPENAGENT_CERTIFY_METAL=1` the tests skip, which means "not verified" even though unittest reports OK. The module entry point exits 1 on any skip or empty suite; use it, as CI does.

The suite requires macOS, an MPS-enabled torch build, and a working MPS allocation, matmul, synchronisation and host transfer. It selects the MPS device explicitly. `PYTORCH_ENABLE_MPS_FALLBACK` must be `0` before Python starts. Scalar and batch matmul and SiLU must be observed with FP32 inputs and outputs on MPS.

Seeded scalar and grouped-batch SwiGLU runs for float32, float16 and int8-row payloads are compared with the NumPy backend. Outputs must be finite FP32 of matching shape and satisfy `abs(actual - reference) <= 2e-5 + 2e-4 * abs(reference)`. These are tolerances for the fixtures, not a model accuracy bound. The tests (`test_scalar_and_grouped_batch_all_payloads`, `test_cleanup_errors_and_weight_refresh`) also cover weighted and reordered routes, a zero-weight row, unused experts, lease release, rejection of malformed, non-finite and overflowing payloads, weight refresh without caching, and execution after close being rejected. Each test closes its backend, synchronises and clears the MPS allocator cache.

A pass covers this backend and these fixtures on the recorded Mac and software versions. It says nothing about full-model generation, speed, other Apple GPUs or other backends.

## Status

No run on a real Mac is recorded in this repository. On Windows the opt-in run exits 1 with `cannot verify Metal on Windows` before any hardware test, and the unopted run reports two intentional skips.
