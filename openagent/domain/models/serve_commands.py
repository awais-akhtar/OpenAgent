"""Local model server command admission."""

from __future__ import annotations

from pathlib import Path
import re
from openagent.infrastructure.util.network import is_loopback_host

DENIED_SHELL_RE = re.compile(r"[;&|\x60$<>]")
ALLOWED_PYTHON_MODULES = {"vllm", "vllm.entrypoints.openai.api_server", "llama_cpp.server"}
ALLOWED_RUNNERS = {"ollama", "llama-server", "llama.cpp", "python", "python.exe", "vllm", "vllm.exe"}

def validate_serve_command(runner: str, args: list[str]) -> list[str]:
    runner = Path(runner).name if runner else ""
    if runner not in ALLOWED_RUNNERS:
        raise ValueError(f"Runner '{runner}' is not allow-listed.")
    command = [runner, *[str(arg) for arg in args]]
    for part in command:
        if DENIED_SHELL_RE.search(part):
            raise ValueError("Shell metacharacters are not allowed in model serve commands.")
    if runner in {"python", "python.exe"}:
        # "python -c ..." and "python script.py" would run arbitrary code.
        rest = command[1:]
        if rest not in (["--version"], ["-V"]) and not (
            len(rest) >= 2 and rest[0] == "-m" and rest[1] in ALLOWED_PYTHON_MODULES
        ):
            raise ValueError("python may only print its version or start an allow-listed model server module.")
    if runner == "ollama" and command[1:] not in ([], ["serve"]):
        raise ValueError("The serve operation only admits 'ollama serve'.")
    if runner in {"llama-server", "llama.cpp"} or command[1:3] == ["-m", "llama_cpp.server"]:
        command = admit_llama_command(command)
    if runner in {"vllm", "vllm.exe"} or command[1:3] in (
        ["-m", "vllm"], ["-m", "vllm.entrypoints.openai.api_server"]
    ):
        command = admit_vllm_command(command)
    return command

def admit_vllm_command(command: list[str]) -> list[str]:
    """Require a local NVMe checkpoint and loopback CPU serving."""
    python_module = command[1:2] == ["-m"]
    prefix = command[:3] if python_module else command[:1]
    rest = command[len(prefix):]
    serve_subcommand = not python_module or command[2] == "vllm"
    if serve_subcommand and rest[:1] == ["serve"]:
        rest = rest[1:]
    options: dict[str, str] = {}
    index = 0
    while index < len(rest):
        flag, separator, inline = rest[index].partition("=")
        if flag not in {"--model", "--host", "--port", "--device", "--max-model-len"}:
            raise ValueError(f"Unsupported vLLM option: {flag}")
        if flag in options:
            raise ValueError(f"Duplicate vLLM option: {flag}")
        if separator:
            value = inline
        else:
            index += 1
            value = rest[index] if index < len(rest) else ""
        if not value:
            raise ValueError(f"{flag} requires a value.")
        options[flag] = value
        index += 1
    if not options.get("--model"):
        raise ValueError("A local vLLM checkpoint directory is required.")
    try:
        path = Path(options["--model"]).expanduser().resolve(strict=True)
    except (OSError, RuntimeError, ValueError) as exc:
        raise ValueError("The vLLM checkpoint directory was not found.") from exc
    if not path.is_dir():
        raise ValueError("The vLLM checkpoint must be a local directory.")
    from openagent.adaptive_engine.residency.nvme_storage import require_nvme_path
    require_nvme_path(path)
    host = options.get("--host", "127.0.0.1")
    if not is_loopback_host(host) or options.get("--device", "cpu") != "cpu":
        raise ValueError("vLLM serving requires loopback and CPU execution.")
    port = options.get("--port", "8000")
    if not port.isdigit() or not 1024 <= int(port) <= 65535:
        raise ValueError("Invalid vLLM port.")
    result = [*prefix]
    if serve_subcommand:
        result.append("serve")
    result.extend(["--model", str(path), "--host", host, "--port", port, "--device", "cpu"])
    if "--max-model-len" in options:
        length = options["--max-model-len"]
        if not length.isdigit() or int(length) < 1:
            raise ValueError("Invalid vLLM context length.")
        result.extend(["--max-model-len", length])
    return result

def admit_llama_command(command: list[str]) -> list[str]:
    """Admit only local, CPU-backed llama server options."""
    python_server = command[1:3] == ["-m", "llama_cpp.server"]
    prefix = command[:3] if python_server else command[:1]
    rest = command[len(prefix):]
    aliases = {
        "-m": "model", "--model": "model", "--host": "host", "--port": "port",
        "-ngl": "gpu", "--gpu-layers": "gpu", "--n-gpu-layers": "gpu",
        "--n_gpu_layers": "gpu", "-c": "context", "--ctx-size": "context",
        "-t": "threads", "--threads": "threads", "-b": "batch", "--batch-size": "batch",
    }
    if python_server:
        aliases.update({"--n_gpu_layers": "gpu", "--n_ctx": "context",
                        "--n_threads": "threads", "--n_batch": "batch"})
    values: dict[str, str] = {}
    index = 0
    mmap = False
    while index < len(rest):
        flag, sep, inline = rest[index].partition("=")
        if flag == "--mmap" and not python_server and not sep:
            mmap = True
            index += 1
            continue
        key = aliases.get(flag)
        if key is None:
            raise ValueError(f"Unsupported llama server option: {flag}")
        if key in values:
            raise ValueError(f"Duplicate llama server option: {flag}")
        if sep:
            value = inline
        else:
            index += 1
            value = rest[index] if index < len(rest) else ""
        if not value:
            raise ValueError(f"{flag} requires a value.")
        values[key] = value
        index += 1
    if not values.get("model"):
        raise ValueError("A local GGUF model path is required.")
    from openagent.domain.models.model_serve_manager import ModelServeManager

    try:
        path = ModelServeManager._require_nvme_model(values["model"])
    except OSError as exc:
        raise ValueError("The local GGUF model was not found or cannot be read.") from exc
    if values.get("gpu", "0") != "0":
        raise ValueError("Model serving is CPU-only; GPU layer offload is not allowed.")
    host = values.get("host", "127.0.0.1")
    if not is_loopback_host(host):
        raise ValueError("Model servers bind to a loopback address only.")
    port = values.get("port", "8000")
    if not port.isdigit() or not 1024 <= int(port) <= 65535:
        raise ValueError("Model server port must be between 1024 and 65535.")
    for key in ("context", "threads", "batch"):
        if key in values and (not values[key].isdigit() or int(values[key]) < 1):
            raise ValueError(f"Invalid {key} value.")
    result = [*prefix, "--model", str(path), "--host", host, "--port", port]
    if python_server:
        result.extend(["--n_gpu_layers", "0", "--use_mmap", "true"])
        options = {"context": "--n_ctx", "threads": "--n_threads", "batch": "--n_batch"}
    else:
        result.extend(["--mmap", "-ngl", "0"])
        options = {"context": "--ctx-size", "threads": "--threads", "batch": "--batch-size"}
    for key, flag in options.items():
        if key in values:
            result.extend([flag, values[key]])
    return result
