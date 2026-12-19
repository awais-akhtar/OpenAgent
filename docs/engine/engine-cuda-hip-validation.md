# CUDA/HIP Backend Validation

`tests/engine/test_cuda_hip_certification.py` is an opt-in differential suite for `TorchExpertBackend`. It constructs the backend directly, so a registry cannot substitute a reference fallback. HIP builds of PyTorch use the same `cuda:N` device API. Each run covers only the device it is told to use.

## What the backend does

The backend decodes payload bytes on the host, moves owned tensors to the device, runs FP32 matmul and SiLU there, and returns host NumPy FP32 arrays. Float16 and row-wise INT8 are storage formats; arithmetic is FP32. The suite does not test fused or native kernels, throughput, memory bounds, full-model accuracy or bitwise determinism.

## Running the suite

Use an environment with NumPy and a PyTorch build that matches the hardware. From the repository root, in PowerShell:

```powershell
$env:OPENAGENT_CUDA_HIP_CERTIFY = '1'
$env:OPENAGENT_CUDA_HIP_DEVICE = 'cuda:0'
python -m tests.engine.test_cuda_hip_certification
```

Without `OPENAGENT_CUDA_HIP_CERTIFY=1` the five tests skip. With it, missing PyTorch, an unusable accelerator, an invalid device string or a failed probe is a setup error with a nonzero exit, not a skip. CPU and Metal devices are rejected. The module entry point also exits 1 on any skip or empty suite; ordinary unittest discovery is not that strict. Repeat with other device indices to cover other devices. CUDA results do not certify HIP and the reverse.

The run prints `CUDA_HIP_RUNTIME` and `CUDA_HIP_DEVICE` as JSON (Python, platform, PyTorch version, CUDA/HIP build versions, device count, name, memory, capability). These are build and runtime facts from PyTorch, not a separately queried driver version. Setup failures print `CUDA_HIP_BLOCKED` with a reason. `CUDA_HIP_PASS` lines describe individual checks. A result counts only if the whole unittest run succeeds with no failures or skips.

## Cases covered

- Dispatch inspection confirms that FP32 matmul and SiLU inputs and outputs sit on the selected device. TF32 matmul is disabled for the run and restored afterwards.
- Float32, float16 and INT8-row payloads use deterministic fixtures. INT8 includes -128 and 127 and distinct positive gate, up and down row scales.
- Scalar, batch and NumPy reference results agree within `rtol=5e-5`, `atol=5e-6` for shapes 1x1, 3x4, 17x33 and 64x65. These are bounded fixtures, not a proof over all dimensions.
- Noncontiguous inputs, shared experts across rows, reversed route order, unnormalised and zero weights, and unused experts.
- Truncated or oversized payloads, non-finite weights and invalid INT8 scales are rejected, missing experts raise, and payload leases are released after failures.
- Invalid shapes, route counts, keys, weights, dtypes and dimensions are rejected before any payload is acquired. Empty batches are accepted.
- Each grouped call leases each routed expert once, with at most one active lease. Changed payloads are reloaded, non-finite output is rejected, and a closed backend raises rather than falling back.
- An injected allocation failure propagates without CPU fallback. This is a negative-path test, not numerical evidence.

## Status

No CUDA or HIP numerical pass is recorded in this repository. In the one environment tried (PyTorch 2.14.1+cpu, no CUDA or HIP runtime) the strict run stopped at setup with `no usable CUDA/HIP device` and executed no hardware test. That shows only that this environment could not run CUDA or HIP, not that the hardware is absent. `tests/engine/test_torch_expert.py` covers the same backend on CPU; those results are not accelerator evidence.
