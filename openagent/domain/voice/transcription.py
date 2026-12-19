"""Voice transcription through the admitted NVMe-backed CPU whisper.cpp path."""

from __future__ import annotations

import logging
import os
from pathlib import Path
import re
import subprocess
from typing import Any

from ..security.process_policy import ProcessPolicy, run_process

logger = logging.getLogger(__name__)
_AUDIO_SUFFIX = re.compile(r"^\.[a-z0-9]{1,8}$", re.IGNORECASE)
_MAX_TRANSCRIPT_BYTES = 256_000
_LANGUAGE = re.compile(r"^(?:auto|[A-Za-z]{2,3}(?:[-_][A-Za-z]{2,4})?)$")


def validate_language(language: str | None) -> str:
    """The one language check for voice speech input: 2-3 letters, optional region, or ``auto``.

    Returns the stripped value ("" when none was given); raises ValueError otherwise,
    so nothing outside this shape reaches the whisper.cpp command line.
    """
    value = str(language or "").strip()
    if value and not _LANGUAGE.fullmatch(value):
        raise ValueError(
            "language must be 2-3 letters with an optional region, or 'auto'"
        )
    return value


def whisper_cpp_configuration() -> dict[str, Any]:
    """Describe configured executable/model after fail-closed source admission."""
    executable = os.environ.get("OPENAGENT_WHISPER_CPP_EXE", "").strip()
    configured_model = os.environ.get("OPENAGENT_WHISPER_CPP_MODEL", "").strip()
    if not executable or not configured_model:
        return {
            "admitted": False,
            "reason": "Set OPENAGENT_WHISPER_CPP_EXE and OPENAGENT_WHISPER_CPP_MODEL.",
        }
    try:
        from ...adaptive_engine.residency.nvme_storage import require_nvme_path

        executable_path = Path(executable).expanduser().resolve(strict=True)
        model_admission = require_nvme_path(Path(configured_model).expanduser())
        model_path = Path(model_admission["path"])
        if not executable_path.is_file() or not model_path.is_file():
            raise ValueError("whisper.cpp executable and model must be local files")
    except (OSError, RuntimeError, TypeError, ValueError) as exc:
        return {"admitted": False, "reason": f"NVMe model admission failed: {exc}"}
    return {
        "admitted": True,
        "executable": str(executable_path),
        "model": str(model_path),
        "storage": model_admission,
    }


def transcribe_whisper_cpp_file(
    audio_path: Path, *, language: str = "en"
) -> dict[str, Any]:
    """Run a short-lived CPU whisper.cpp process against an NVMe model file.

    Model weights are mapped by whisper.cpp for the lifetime of this child
    process and released when it exits. Input audio and transcript scratch files
    are temporary; this does not promise zero RAM use.
    """
    try:
        language = validate_language(language)
    except ValueError as exc:
        return {
            "status": "invalid_language",
            "engine": "whisper-cpp",
            "message": str(exc),
        }
    configuration = whisper_cpp_configuration()
    if not configuration.get("admitted"):
        return {
            "status": "unavailable",
            "engine": "whisper-cpp",
            "message": f"whisper.cpp transcription is blocked: {configuration.get('reason', 'model admission failed')}",
        }
    executable_path = Path(configuration["executable"])
    model_path = Path(configuration["model"])

    suffix = audio_path.suffix.lower()
    if not _AUDIO_SUFFIX.fullmatch(suffix):
        return {
            "status": "unsupported_format",
            "engine": "whisper-cpp",
            "message": "Audio file suffix is invalid.",
        }
    output_base = audio_path.with_suffix("")
    command = [
        str(executable_path),
        "-m",
        str(model_path),
        "--mmap",
        "-ng",
        "-f",
        str(audio_path),
        "-otxt",
        "-of",
        str(output_base),
    ]
    if language:
        command.extend(["-l", language])
    try:
        completed = run_process(
            command,
            cwd=audio_path.parent,
            policy=ProcessPolicy(
                timeout_seconds=180,
                max_output_bytes=_MAX_TRANSCRIPT_BYTES,
                allowed_cwd_roots=(audio_path.parent,),
                allowed_executables=(str(executable_path),),
            ),
        )
    except (OSError, RuntimeError, subprocess.SubprocessError, ValueError) as exc:
        logger.info("Local whisper.cpp transcription failed: %s", exc)
        return {"status": "error", "engine": "whisper-cpp", "message": str(exc)[:1000]}

    output_file = output_base.with_suffix(".txt")
    try:
        if not output_file.is_file():
            return {
                "status": "error",
                "engine": "whisper-cpp",
                "message": "whisper.cpp did not create a transcript file.",
            }
        if output_file.stat().st_size > _MAX_TRANSCRIPT_BYTES:
            return {
                "status": "error",
                "engine": "whisper-cpp",
                "message": "Transcript output exceeded its size limit.",
            }
        text = output_file.read_text(encoding="utf-8", errors="replace").strip()
    except OSError as exc:
        return {
            "status": "error",
            "engine": "whisper-cpp",
            "message": f"Could not read transcription output: {exc}",
        }
    if completed.returncode != 0:
        return {
            "status": "error",
            "engine": "whisper-cpp",
            "message": (
                completed.stderr.strip()
                or f"whisper.cpp exited with status {completed.returncode}"
            )[:1000],
        }
    return {
        "status": "transcribed" if text else "no_speech",
        "engine": "whisper-cpp",
        "transcript": text,
    }


class VoiceTranscriptionService:
    """Conversation STT using only the NVMe-admitted CPU whisper.cpp owner."""

    def __init__(self):
        self.model = "whisper.cpp"
        self.language = "en"

    def transcribe_audio(
        self, audio_data: bytes, audio_format: str = "wav"
    ) -> dict[str, Any]:
        if not audio_data:
            return self._unavailable("Audio data is empty.")
        suffix = "." + str(audio_format or "wav").lstrip(".").lower()
        if not _AUDIO_SUFFIX.fullmatch(suffix):
            return self._unavailable("Audio format is unsupported.")
        import tempfile

        try:
            with tempfile.TemporaryDirectory(
                prefix="openagent-voice-conversation-stt-"
            ) as temporary:
                audio_path = Path(temporary) / f"input{suffix}"
                audio_path.write_bytes(audio_data)
                result = transcribe_whisper_cpp_file(audio_path, language=self.language)
        except OSError as exc:
            return self._unavailable(
                f"Could not prepare local transcription input: {exc}"
            )
        text = str(result.get("transcript", "")).strip()
        if result.get("status") != "transcribed" or not text:
            return self._unavailable(
                str(result.get("message", "No transcript was produced."))
            )
        return {
            "transcription": text,
            "confidence": None,
            "model": self.model,
            "engine": "whisper-cpp",
            "status": "transcribed",
        }

    @staticmethod
    def _unavailable(reason: str) -> dict[str, Any]:
        return {
            "error": reason,
            "transcription": "",
            "confidence": 0.0,
            "status": "unavailable",
        }

    def get_available_models(self) -> dict[str, Any]:
        configuration = whisper_cpp_configuration()
        return {
            "whisper.cpp": {
                "description": "Short-lived CPU process with NVMe model admission and mmap.",
                "available": bool(configuration.get("admitted")),
                "reason": configuration.get("reason", ""),
            }
        }

    def set_model(self, model: str) -> bool:
        if model != "whisper.cpp" or not whisper_cpp_configuration().get("admitted"):
            return False
        self.model = model
        return True
