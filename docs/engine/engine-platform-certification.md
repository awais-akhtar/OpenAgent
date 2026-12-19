# Engine Platform Certification

`openagent.adaptive_engine.platform_certification` is an opt-in runner that checks the engine on a real Linux/liburing, Linux/CUDA, Linux/HIP or macOS/Metal host. Nothing runs on import. Each run writes a JSON report that records what was executed and what was not. The runner has to be executed on hardware to mean anything: a host without the device, a missing compiler or a skipped test is a failure or an "unavailable" result, never a pass. This documentation was written from the source; the runner has not been run on Linux, CUDA, HIP or Metal hardware.

## Running

```text
python -m openagent.adaptive_engine.platform_certification --backend cuda --device 0 --report certification/cuda.json
```

Backends: `linux`, `cuda`, `hip`, `metal`. CUDA and HIP have separate runtime identity checks although PyTorch names both `cuda:N`. The runner sets the suite opt-ins, disables MPS CPU fallback and starts fresh Python processes.

| Option | Meaning |
| --- | --- |
| `--backend` | one of the four backends (required unless `--source-only`) |
| `--scope` | `engine` (default), `probe` or `full-model` |
| `--decoder`, `--decoder-manifest` | decoder name and a local JSON manifest for `full-model` scope |
| `--report PATH` | output JSON (required) |
| `--matrix PATH` | trusted extension file, see below |
| `--device N` | device index (default 0; Metal uses the system device) |
| `--device-name TEXT` | required substring of the reported CUDA/HIP device name |
| `--min-memory-bytes N` | minimum reported GPU memory; a nonzero value fails on backends without that property |
| `--timeout S` | per-subprocess timeout in seconds (default 900) |
| `--source-only` | hash the engine source only, with `--engine-root`; imports no decoders and runs no commands, builds or probes |

Exit status: 0 for `passed`, 1 for `failed`, 2 for `unavailable`. An unavailable host, compiler, Python dependency, CUDA/HIP identity, device index, MPS device, io_uring kernel or direct-I/O target is never a pass. Compilation errors, native executable errors, timeouts, suite import errors and numerical mismatches stay failures and are not relabelled as missing hardware. Reports include a `stage` and a structured `failure`.

## What runs

Native commands compile the liburing C bridge with `cc`, `gcc` or `clang` and `-luring`, a device kernel with `nvcc` or `hipcc`, or a Metal compute command with `xcrun swiftc -framework Metal`. GPU programs must dispatch, synchronise, read back and compare their result. On Linux the runner also performs real `O_DIRECT` io_uring reads through the engine's reader. The existing suites run through the package's strict `platform_certification.suite` runner, and the accelerator suites check the actual placement of engine operations and accuracy against a reference. An installed SDK or a successful compile is not evidence of execution. The Linux probe binds the freshly compiled bridge in an isolated process through the reader's ctypes ABI; the integration suite is a separate process using the engine's normal lazy loader, which may compile its own cache copy within the suite timeout.

The mandatory suites are:

| Backend | Suite | Covers |
| --- | --- | --- |
| `linux` | `test_linux_engine_certification.LinuxEngineCertification` | direct and io_uring byte ranges, EOF, store checksum integrity |
| `cuda`, `hip` | `test_cuda_hip_certification.CudaHipCertificationTests` | Torch scalar and grouped-batch routed SwiGLU: dispatch placement, dimensions, leases, error handling, cleanup |
| `metal` | `test_metal_certification.MetalCertificationTests` | Torch scalar and grouped-batch placement, accuracy, leases, cleanup |

Accelerator payloads are float32, float16 and int8-row, computed in FP32 against the NumPy routed-expert contract. Vulkan/wgpu and OpenVINO backends exist but have no mandatory certification mapping. CUDA/HIP probes show that a runtime kernel executes; engine execution here goes through the existing Torch backend, not a native CUDA/HIP engine backend.

## Scopes and report schema

The report is JSON with `schema_version` 4. It separates `device_probe_evidence` from `engine_backend_evidence` and carries `scope`, `engine_certified`, `full_model_certified`, `routed_expert_certified`, a `decoder_backend_matrix`, `full_model_evidence`, the host, Python version, timestamp, the `GITHUB_SHA` revision if set, the requirements, and for each command its argv, return code, duration, stdout and stderr.

- `engine` (default): full engine success requires the backend's mandatory integration test to be recorded as successful, not just loaded or counted: CUDA/HIP payload, scalar, batch and placement; Metal scalar and grouped-batch placement; or Linux real reads and store integrity. CPU-only tests and standalone device probes cannot satisfy it, and expected failures are rejected. `routed_expert_certified` is true only for a passing engine run on a GPU backend.
- `probe`: runs the native and runtime probes and any added commands but no engine suites. It can pass only as a probe certificate, with `engine_certified: false` and `engine_backend_evidence.executed: false`.
- `full-model`: requires a decoder from `decoder_matrix.py` and a manifest with a whole-model comparison input; the matrix lists each decoder as unavailable until real backend comparison evidence exists.

Consumers must check `scope` and `engine_certified`, not just `status`. Engine evidence covers the named implementation and tested operations, not every backend or family. Packed or native expert variants, decoder composition, publisher checkpoint admission, full-model logits and cache parity, performance and deployment-scale behaviour are outside the engine certificate. Reports are local execution records, not signed attestations, and stdout and stderr may contain host-specific details.

## Trusted extensions

`--matrix path.json` loads operator-trusted configuration:

```json
{
  "cuda": {
    "suites": ["tests.engine.test_platform_certification_runner.CertificationRunnerContractTests"],
    "build_commands": [["cmake", "--build", "build/cuda"]],
    "commands": [["build/cuda/engine-certify", "--device", "0"]]
  }
}
```

Entries are appended to the mandatory stages and cannot replace device evidence or core suites. Commands are argv arrays run from the repository root with `shell=False`. This implementation is not a sandbox: do not accept untrusted matrices, executables, suite imports or pull-request code on a privileged machine. Extension commands must reject skips themselves, because their exit status does not prove hardware execution, and returning exit code 0 cannot widen the mandatory engine implementation.

## CI

The repository's `.github/workflows/expert-engine.yml` runs on manual dispatch and on pull requests that touch the engine paths. It runs hosted CPU jobs (source tests and exact-family oracles on `ubuntu-24.04` and `windows-latest`), and the only certification-related call it makes is a test-module import of the runner contract. Jobs on self-hosted GPU runners are not defined there, so no hardware certification is produced by CI. Running the certification needs a provisioned host with Python, NumPy and the matching CUDA/ROCm/MPS PyTorch build, the toolchain, liburing headers, kernel access and a direct-I/O-capable temporary directory; the runner installs none of these.

## Limits

Indexed GPUs are not supported on Metal. Machine identity signing, performance gates and per-deployment minimum device policies are not implemented. Native compilation compatibility, device evidence and CI behaviour have to be established by running the runner on the target hardware.
