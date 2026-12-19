# Linux Engine Validation

`tests/engine/test_linux_engine_certification.py` runs the engine's native I/O and OLMoE tests on real Linux with strict skip handling. It does not install anything or download weights; CI provisions dependencies first and sets Hugging Face offline mode.

## Requirements and command

Python 3.12, a system C compiler, liburing headers and library, and the `engine-native` and `engine-hf-moe` extras (defined in `pyproject.toml`). From the repository root:

```sh
export OPENAGENT_REQUIRE_URING=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
# Choose a directory on the filesystem that you intend to certify.
export TMPDIR=/path/to/linux-filesystem/scratch
python -m tests.engine.test_linux_engine_certification \
  tests.engine.test_linux_engine_certification.CertificationRunnerTests \
  tests.engine.test_uring_io tests.engine.test_expert_io tests.engine.test_expert_store \
  tests.engine.test_native_expert tests.engine.test_expert_kernels tests.engine.test_sparse_expert_runtime \
  tests.engine.test_olmoe_batch tests.engine.test_olmoe_continuous tests.engine.test_olmoe_serve \
  tests.engine.test_hf_moe tests.engine.test_olmoe_validation tests.engine.test_olmoe_transformers_reference \
  tests.engine.test_cpu_threads tests.engine.test_olmoe_autotune tests.engine.test_vectorized_expert \
  tests.engine.test_olmoe_segments tests.engine.test_segment_snapshot tests.engine.test_expert_cli_kernels \
  tests.engine.test_checkpoint_recovery
```

The runner fails on non-Linux hosts (`certification requires real Linux`), unavailable io_uring, rejected O_DIRECT, missing dependencies, import errors and skipped tests. Only the two Windows-only tests in `test_uring_io` and `test_expert_io` may skip on Linux. Plain `python -m unittest` does not apply this policy.

## What the native test checks

It uses both real I/O backends, with no mocks and no buffered fallback. It compares aligned and unaligned ranges, a multi-chunk read, a partial read at EOF, a read beyond EOF, zero-length reads and an empty file against known bytes. It also checks missing-file errors, `DiskExpertStore` payloads and checksum rejection in both `direct` and `uring` modes, and that files and stores are closed and cleaned up.

`capability_report()` only shows that a ring can be created; its `direct_io` field is a declaration by the backend and does not show that the filesystem accepts O_DIRECT. Successful non-empty reads are required as well. The C bridge opens files with O_DIRECT and submits liburing reads. The synchronous direct path opens with O_DIRECT and uses aligned `preadv`. Neither falls back to buffered reads.

The suite does not measure throughput or parallel submission, does not cover every filesystem or device, and does not cover GPU execution or full-size model accuracy.

## Environment notes

WSL needs an installed distribution already; Docker needs a working Linux daemon and an image that already has the dependencies. Container seccomp or kernel policy can reject io_uring even when liburing is installed. Treat that as a blocked run, not a pass. Use a native Linux scratch filesystem rather than a Windows bind mount. The suite changes no kernel, sysctl or security settings.

The Ubuntu 24.04 CI workflow fails if its runner cannot create an io_uring ring or perform the real reads.

## Status

No successful Linux run is recorded in this repository. On the Windows workspace used for development WSL was not installed and Docker was absent, so the strict entry point exited 1 with `certification requires real Linux` before any native read. Windows results (the runner self-tests and the combined I/O suite, with its one Linux-only skip) cover the runner logic only.
