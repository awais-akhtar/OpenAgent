"""Local speech synthesis adapters shared by Voice and voice conversations."""

from __future__ import annotations

import io
import json
import logging
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import wave
from typing import Any

logger = logging.getLogger(__name__)
MAX_SYNTHESIS_CHARS = 5_000
_WINDOWS_SAPI_SCRIPT = r"""
$ErrorActionPreference = 'Stop'
Add-Type -AssemblyName System.Speech
$request = [Console]::In.ReadToEnd() | ConvertFrom-Json
$synth = New-Object System.Speech.Synthesis.SpeechSynthesizer
try {
  $requested = [string]$request.voice
  $voices = @($synth.GetInstalledVoices() | ForEach-Object { $_.VoiceInfo.Name })
  $selected = $null
  if ($requested -eq 'male') { $selected = $voices | Where-Object { $_ -match 'George|David|Mark' } | Select-Object -First 1 }
  elseif ($requested -eq 'female') { $selected = $voices | Where-Object { $_ -match 'Zira|Hazel|Susan' } | Select-Object -First 1 }
  elseif ($requested -and $requested -notin @('default', 'local-script')) { $selected = $voices | Where-Object { $_ -eq $requested } | Select-Object -First 1 }
  if (-not $voices.Count) { throw 'No installed System.Speech voices are available.' }
  if ($requested -and $requested -notin @('default', 'local-script') -and -not $selected) {
    throw "The requested local speech voice '$requested' is unavailable."
  }
  if ($selected) { $synth.SelectVoice([string]$selected) }
  $synth.SetOutputToWaveFile($env:OPENAGENT_TTS_OUTPUT)
  $synth.Speak([string]$request.text)
} finally { $synth.Dispose() }
"""
_WINDOWS_COM_SAPI_SCRIPT = r"""
$ErrorActionPreference = 'Stop'
$request = [Console]::In.ReadToEnd() | ConvertFrom-Json
$voice = New-Object -ComObject SAPI.SpVoice
$stream = New-Object -ComObject SAPI.SpFileStream
try {
  $requested = [string]$request.voice
  if ($requested -and $requested -notin @('default', 'local-script')) {
    $tokens = $voice.GetVoices()
    $selected = $null
    for ($i = 0; $i -lt $tokens.Count; $i++) {
      $token = $tokens.Item($i)
      $name = $token.GetDescription()
      if (($requested -eq 'male' -and $name -match 'George|David|Mark') -or
          ($requested -eq 'female' -and $name -match 'Zira|Hazel|Susan') -or
          ($requested -notin @('male', 'female') -and $name -eq $requested)) {
        $selected = $token
        break
      }
    }
    if (-not $selected) { throw "The requested local speech voice '$requested' is unavailable." }
    $voice.Voice = $selected
  }
  $stream.Open($env:OPENAGENT_TTS_OUTPUT, 3, $false)
  try {
    $voice.AudioOutputStream = $stream
    [void]$voice.Speak([string]$request.text)
  } finally { $stream.Close() }
} finally {
  [void][Runtime.InteropServices.Marshal]::ReleaseComObject($stream)
  [void][Runtime.InteropServices.Marshal]::ReleaseComObject($voice)
}
"""


def _validate_audio(audio: bytes) -> tuple[bytes, float]:
    try:
        with wave.open(io.BytesIO(audio), "rb") as reader:
            if (
                reader.getnframes() <= 0
                or reader.getnchannels() <= 0
                or reader.getframerate() <= 0
            ):
                raise RuntimeError(
                    "The local speech engine returned an empty WAV file."
                )
            duration = reader.getnframes() / float(reader.getframerate())
            frames = reader.readframes(reader.getnframes())
    except (wave.Error, EOFError) as exc:
        # A corrupt file is a speech-engine failure the callers already handle, not a crash.
        raise RuntimeError(
            f"The local speech engine returned an invalid WAV file: {exc}"
        ) from exc
    if not any(frames):
        raise RuntimeError("The local speech engine returned silent audio.")
    return audio, duration


def _powershell_executable() -> str | None:
    if os.name != "nt":
        return None
    executable = shutil.which("powershell.exe")
    if executable:
        return executable
    candidate = (
        Path(os.environ.get("WINDIR", r"C:\Windows"))
        / "System32"
        / "WindowsPowerShell"
        / "v1.0"
        / "powershell.exe"
    )
    return str(candidate) if candidate.is_file() else None


def _installed_windows_voices() -> list[str]:
    executable = _powershell_executable()
    if not executable:
        return []
    script = (
        "$ErrorActionPreference = 'Stop'; "
        "[Console]::OutputEncoding = [System.Text.UTF8Encoding]::new($false); "
        "Add-Type -AssemblyName System.Speech; "
        "$synth = New-Object System.Speech.Synthesis.SpeechSynthesizer; "
        "try { @($synth.GetInstalledVoices() | ForEach-Object { $_.VoiceInfo.Name }) "
        "| ConvertTo-Json -Compress } finally { $synth.Dispose() }"
    )
    try:
        completed = subprocess.run(
            [
                executable,
                "-NoLogo",
                "-NoProfile",
                "-NonInteractive",
                "-Command",
                script,
            ],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=15,
            check=False,
        )
        if completed.returncode != 0:
            logger.warning(
                "Cannot enumerate Windows speech voices: %s",
                completed.stderr.strip()[-500:],
            )
            return []
        parsed = json.loads(completed.stdout.strip() or "null")
    except (OSError, subprocess.TimeoutExpired, ValueError) as exc:
        logger.warning("Cannot enumerate Windows speech voices: %s", exc)
        return []
    if isinstance(parsed, str):
        parsed = [parsed]
    return (
        [name for name in parsed if isinstance(name, str) and name.strip()]
        if isinstance(parsed, list)
        else []
    )


def _synthesize_with_windows_sapi(text: str, voice: str) -> dict[str, Any] | None:
    executable = _powershell_executable()
    if not executable:
        return None

    with tempfile.TemporaryDirectory(prefix="openagent-tts-") as temporary_directory:
        output_path = Path(temporary_directory) / "speech.wav"
        environment = os.environ.copy()
        environment["OPENAGENT_TTS_OUTPUT"] = str(output_path)
        request = json.dumps({"text": text, "voice": voice}, ensure_ascii=True)
        try:
            completed = subprocess.run(
                [
                    executable,
                    "-NoLogo",
                    "-NoProfile",
                    "-NonInteractive",
                    "-Command",
                    _WINDOWS_SAPI_SCRIPT,
                ],
                input=request,
                text=True,
                encoding="utf-8",
                errors="replace",
                capture_output=True,
                timeout=60,
                cwd=temporary_directory,
                env=environment,
                check=False,
            )
            # System.Speech and SAPI expose different installed voice catalogs.
            # Try the native SAPI interface when System.Speech cannot initialize.
            if completed.returncode != 0:
                output_path.unlink(missing_ok=True)
                completed = subprocess.run(
                    [
                        executable,
                        "-NoLogo",
                        "-NoProfile",
                        "-NonInteractive",
                        "-Command",
                        _WINDOWS_COM_SAPI_SCRIPT,
                    ],
                    input=request,
                    text=True,
                    encoding="utf-8",
                    errors="replace",
                    capture_output=True,
                    timeout=60,
                    cwd=temporary_directory,
                    env=environment,
                    check=False,
                )
        except (OSError, subprocess.TimeoutExpired) as exc:
            raise RuntimeError(f"Windows local speech synthesis failed: {exc}") from exc
        if completed.returncode != 0:
            detail = (
                completed.stderr.strip()[-1000:] or completed.stdout.strip()[-1000:]
            )
            raise RuntimeError(
                f"Windows local speech synthesis failed: {detail or 'PowerShell returned an error.'}"
            )
        if not output_path.is_file():
            raise RuntimeError(
                "Windows local speech synthesis did not create a WAV file."
            )
        audio_bytes, duration = _validate_audio(output_path.read_bytes())

    return {
        "audio_bytes": audio_bytes,
        "duration_seconds": duration,
        "voice": voice,
        "engine": "windows-sapi",
        "format": "wav",
    }


def synthesize_local_speech(text: str, voice: str = "default") -> dict[str, Any]:
    """Use the installed Windows speech service; no model is cached by OpenAgent."""
    cleaned = str(text or "").strip()
    if not cleaned:
        raise ValueError("Text is required for speech synthesis.")
    if len(cleaned) > MAX_SYNTHESIS_CHARS:
        raise ValueError(
            f"Speech text exceeds the {MAX_SYNTHESIS_CHARS}-character limit."
        )

    result = _synthesize_with_windows_sapi(cleaned, voice)
    if result is None:
        raise RuntimeError(
            "No supported local Windows speech engine is available; install or enable a System.Speech voice."
        )
    return result


class VoiceSynthesisService:
    """Convert text to real audio using an installed local speech engine."""

    def __init__(self):
        self.voice = "default"
        self.rate = 1.0
        self.language = "en"

    def synthesize_text(self, text: str, voice: str | None = None) -> dict[str, Any]:
        try:
            return synthesize_local_speech(text, voice or self.voice)
        except (RuntimeError, ValueError) as exc:
            logger.warning("Local TTS unavailable: %s", exc)
            return {
                "error": str(exc),
                "audio_bytes": b"",
                "duration_seconds": 0,
                "engine": "unavailable",
            }

    def get_available_voices(self) -> dict[str, Any]:
        installed = _installed_windows_voices()
        voices = ["default", *installed] if installed else []
        if any(
            name in voice.casefold()
            for voice in installed
            for name in ("george", "david", "mark")
        ):
            voices.append("male")
        if any(
            name in voice.casefold()
            for voice in installed
            for name in ("zira", "hazel", "susan")
        ):
            voices.append("female")
        return {"voices": voices, "current": self.voice}

    def set_voice(self, voice: str) -> bool:
        if voice not in self.get_available_voices()["voices"]:
            return False
        self.voice = voice
        logger.info("Local synthesis voice set to: %s", voice)
        return True
