"""WebSocket streaming for continuous voice capture and real-time STT."""

from __future__ import annotations

import logging
from threading import RLock
from typing import Any
from uuid import uuid4

from ...infrastructure.persistence.models import AuditEvent, utc_now
from .runtime import VoiceNotFoundError, VoiceRuntime
from openagent.infrastructure.util.hashing import sha256_hex
from openagent.infrastructure.util.limits import VOICE_STREAM_MAX_BYTES
from openagent.infrastructure.util.text import public_error_text
from openagent.domain.security.redaction import redact_text

logger = logging.getLogger(__name__)
MAX_ACTIVE_VOICE_STREAMS = 4
MAX_VOICE_CHUNK_BYTES = 1024 * 1024
MAX_VOICE_STREAM_BYTES = VOICE_STREAM_MAX_BYTES


class VoiceWebSocketSession:
    """Manages a continuous voice WebSocket session with real-time STT."""

    def __init__(
        self,
        voice_runtime: VoiceRuntime,
        session_id: str,
        *,
        project: str = "default",
        owner: str = "",
        language: str = "en",
        stt_engine: str = "",
        allow_fallback_stt: bool = False,
    ):
        self.voice_runtime = voice_runtime
        self.session_id = session_id
        self.project = project
        self.owner = owner or "local"
        self.language = language
        self.stt_engine = stt_engine
        self.allow_fallback_stt = allow_fallback_stt
        self.stream_id = uuid4().hex
        self.chunks: list[bytes] = []
        self.total_bytes = 0
        self.last_chunk_at = utc_now()
        self.status = "open"
        self.transcription = ""
        self.is_final = False
        self._lock = RLock()

    def add_audio_chunk(self, audio_data: bytes) -> dict[str, Any]:
        """Add an audio chunk to the stream buffer."""
        if not audio_data:
            return {"error": "audio_data is empty"}
        if len(audio_data) > MAX_VOICE_CHUNK_BYTES:
            raise ValueError(
                f"Audio chunk exceeds the {MAX_VOICE_CHUNK_BYTES}-byte limit."
            )
        with self._lock:
            if self.status == "closed":
                raise ValueError("Stream session is closed.")
            if self.status not in {"open", "buffering"}:
                raise ValueError("Stream session is not accepting audio.")
            if self.total_bytes + len(audio_data) > MAX_VOICE_STREAM_BYTES:
                raise ValueError(
                    f"Audio stream exceeds the {MAX_VOICE_STREAM_BYTES}-byte limit."
                )
            self.chunks.append(audio_data)
            self.total_bytes += len(audio_data)
            self.last_chunk_at = utc_now()
            self.status = "buffering"
            chunk_count = len(self.chunks)
            total_bytes = self.total_bytes

        self.voice_runtime.store.add_audit_event(
            AuditEvent(
                actor=self.owner,
                action="voice.websocket.chunk",
                resource=f"stream:{self.stream_id}",
                project=self.project,
                metadata={"chunk_size": len(audio_data), "total_bytes": total_bytes},
            )
        )

        return {
            "stream_id": self.stream_id,
            "chunk_received": True,
            "total_bytes": total_bytes,
            "chunk_count": chunk_count,
            "status": "buffering",
        }

    def snapshot(self) -> dict[str, Any]:
        """A consistent copy of the state status reads need, taken under the session lock."""
        with self._lock:
            return {
                "status": self.status,
                "chunk_count": len(self.chunks),
                "total_bytes": self.total_bytes,
                "transcription": self.transcription if self.is_final else "",
                "is_final": self.is_final,
                "last_chunk_at": self.last_chunk_at,
            }

    def finish_and_transcribe(self) -> dict[str, Any]:
        """Assemble all chunks and run STT to get final transcription."""
        with self._lock:
            if self.status == "closed":
                return {
                    "stream_id": self.stream_id,
                    "status": "closed",
                    "transcription": self.transcription,
                    "is_final": self.is_final,
                }
            if self.status == "finishing":
                return {
                    "stream_id": self.stream_id,
                    "status": "finishing",
                    "transcription": "",
                    "is_final": False,
                }
            if self.status == "cancelled":
                return {
                    "stream_id": self.stream_id,
                    "status": "cancelled",
                    "transcription": "",
                    "is_final": False,
                }
            if not self.chunks:
                self.status = "closed"
                return {
                    "stream_id": self.stream_id,
                    "status": "closed",
                    "transcription": "",
                    "is_final": False,
                    "message": "No audio chunks were received.",
                }
            self.status = "finishing"
            chunks = self.chunks
            self.chunks = []
            total_bytes = self.total_bytes
            self.total_bytes = 0

        assembled = b"".join(chunks)
        result = {
            "stream_id": self.stream_id,
            "total_bytes": total_bytes,
            "chunk_count": len(chunks),
            "assembly_hash": sha256_hex(assembled)[:16],
        }

        try:
            transcription_result = self.voice_runtime.transcribe_audio(
                self.session_id,
                audio_data=assembled,
                filename=f"websocket-stream-{self.stream_id}.webm",
                speaker="user",
                transcript_hint="",
                language=self.language,
                stt_engine=self.stt_engine,
                allow_fallback_stt=self.allow_fallback_stt,
                owner=self.owner,
            )

            transcript = str(transcription_result.get("transcript", ""))
            transcript_status = str(
                transcription_result.get("transcript_status", "unavailable")
            )
            transcribed = transcript_status == "transcribed" and bool(
                transcript.strip()
            )
            with self._lock:
                self.transcription = transcript
                self.is_final = transcribed
                self.status = "closed"

            result.update(
                {
                    "transcription": self.transcription,
                    "is_final": transcribed,
                    "status": "transcribed" if transcribed else "closed",
                    "stt_engine": transcription_result.get("stt_engine", ""),
                    "confidence": transcription_result.get("confidence", "unknown"),
                    "transcript_status": transcript_status,
                    "stt_message": transcription_result.get("stt_message", ""),
                    "audio_profile": transcription_result.get("audio_profile", {}),
                    "turn_id": transcription_result.get("turn", {}).get("id", ""),
                }
            )

            try:
                self.voice_runtime.store.add_audit_event(
                    AuditEvent(
                        actor=self.owner,
                        action="voice.websocket.transcribed",
                        resource=f"stream:{self.stream_id}",
                        project=self.project,
                        metadata={
                            "total_bytes": total_bytes,
                            "stt_engine": result.get("stt_engine", ""),
                            "confidence": result.get("confidence", ""),
                            "transcript_length": len(self.transcription),
                        },
                    )
                )
            except Exception:
                logger.exception(
                    "Could not record voice transcription audit for %s", self.stream_id
                )

        except Exception as exc:
            with self._lock:
                self.status = "error"
                self.is_final = False
            error_text = redact_text(public_error_text(exc, "voice stream failed"))
            result.update(
                {
                    "status": "error",
                    "transcription": "",
                    "is_final": False,
                    "error": error_text,
                }
            )
            self.voice_runtime.store.add_audit_event(
                AuditEvent(
                    actor=self.owner,
                    action="voice.websocket.error",
                    resource=f"stream:{self.stream_id}",
                    project=self.project,
                    metadata={"error": error_text},
                )
            )

        return result


class VoiceWebSocketStreamManager:
    """Manages active WebSocket streaming sessions."""

    def __init__(self, voice_runtime: VoiceRuntime):
        self.voice_runtime = voice_runtime
        self.sessions: dict[str, VoiceWebSocketSession] = {}
        self._lock = RLock()

    def create_session(
        self,
        voice_session_id: str,
        *,
        project: str = "default",
        owner: str = "",
        language: str = "en",
        stt_engine: str = "",
        allow_fallback_stt: bool = False,
    ) -> dict[str, Any]:
        """Create a new WebSocket streaming session."""
        voice_session = self.voice_runtime.get_session(voice_session_id, owner=owner)
        if voice_session is None or str(voice_session.get("project", "default")) != (
            project or "default"
        ):
            raise VoiceNotFoundError(
                "Voice session not found in the requested project."
            )

        self.cleanup_stale_sessions(timeout_seconds=600)
        stream_session = VoiceWebSocketSession(
            self.voice_runtime,
            voice_session_id,
            project=project or "default",
            owner=owner or "local",
            language=language or "en",
            stt_engine=stt_engine,
            allow_fallback_stt=allow_fallback_stt,
        )

        with self._lock:
            if len(self.sessions) >= MAX_ACTIVE_VOICE_STREAMS:
                raise ValueError(
                    f"At most {MAX_ACTIVE_VOICE_STREAMS} microphone streams may be active at once."
                )
            self.sessions[stream_session.stream_id] = stream_session

        self.voice_runtime.store.add_audit_event(
            AuditEvent(
                actor=stream_session.owner,
                action="voice.websocket.session.create",
                resource=f"stream:{stream_session.stream_id}",
                project=project,
                metadata={
                    "voice_session_id": voice_session_id,
                    "language": language,
                    "stt_engine": stt_engine,
                },
            )
        )

        return {
            "stream_id": stream_session.stream_id,
            "voice_session_id": voice_session_id,
            "project": project,
            "language": language,
            "stt_engine": stt_engine,
            "status": "open",
            "created_at": utc_now(),
            "stt_engines": self.voice_runtime.local_stt_engines()
            if hasattr(self.voice_runtime, "local_stt_engines")
            else [],
        }

    def _get_owned_session(
        self, stream_id: str, *, owner: str | None = None, project: str | None = None
    ) -> VoiceWebSocketSession:
        with self._lock:
            session = self.sessions.get(str(stream_id or "").strip())
        if (
            session is None
            or (owner is not None and session.owner != owner)
            or (project is not None and session.project != project)
        ):
            raise VoiceNotFoundError("Stream session not found.")
        return session

    def push_chunk(
        self,
        stream_id: str,
        audio_data: bytes,
        *,
        owner: str | None = None,
        project: str | None = None,
    ) -> dict[str, Any]:
        """Push an audio chunk to a stream session."""
        stream_id = str(stream_id or "").strip()
        if not stream_id:
            raise ValueError("stream_id is required.")

        session = self._get_owned_session(stream_id, owner=owner, project=project)

        return session.add_audio_chunk(audio_data)

    def finish(
        self, stream_id: str, *, owner: str | None = None, project: str | None = None
    ) -> dict[str, Any]:
        """Finish streaming, assemble chunks, and run STT."""
        stream_id = str(stream_id or "").strip()
        if not stream_id:
            raise ValueError("stream_id is required.")

        session = self._get_owned_session(stream_id, owner=owner, project=project)

        result = session.finish_and_transcribe()

        if session.snapshot()["status"] in {"closed", "error"}:
            with self._lock:
                self.sessions.pop(stream_id, None)

        return result

    def cancel(
        self, stream_id: str, *, owner: str | None = None, project: str | None = None
    ) -> dict[str, Any]:
        """Interrupt a stream: discard its buffered audio and refuse further chunks."""
        stream_id = str(stream_id or "").strip()
        if not stream_id:
            raise ValueError("stream_id is required.")

        session = self._get_owned_session(stream_id, owner=owner, project=project)
        with session._lock:
            if session.status == "finishing":
                raise ValueError(
                    "Stream transcription has already started and cannot be cancelled."
                )
            session.status = "cancelled"
            session.chunks = []
            session.total_bytes = 0
        with self._lock:
            self.sessions.pop(stream_id, None)
        return {"stream_id": stream_id, "status": "cancelled", "transcription": ""}

    def get_session_status(
        self, stream_id: str, *, owner: str | None = None, project: str | None = None
    ) -> dict[str, Any]:
        """Get current status of a streaming session."""
        stream_id = str(stream_id or "").strip()
        if not stream_id:
            raise ValueError("stream_id is required.")

        session = self._get_owned_session(stream_id, owner=owner, project=project)

        return {
            "stream_id": stream_id,
            "voice_session_id": session.session_id,
            **session.snapshot(),
        }

    def cleanup_stale_sessions(self, timeout_seconds: int = 3600) -> int:
        """Remove sessions older than timeout_seconds."""
        from datetime import datetime

        now_time = datetime.fromisoformat(utc_now())
        stale = []
        with self._lock:
            sessions = tuple(self.sessions.items())
        for stream_id, session in sessions:
            last_chunk_at = session.snapshot()["last_chunk_at"]
            last_chunk_time = (
                last_chunk_at
                if isinstance(last_chunk_at, str)
                else (
                    last_chunk_at.isoformat()
                    if hasattr(last_chunk_at, "isoformat")
                    else str(last_chunk_at)
                )
            )
            try:
                if isinstance(last_chunk_time, str):
                    last_chunk_dt = datetime.fromisoformat(last_chunk_time)
                else:
                    last_chunk_dt = last_chunk_time
                age_seconds = (now_time - last_chunk_dt).total_seconds()
                if age_seconds > timeout_seconds:
                    stale.append(stream_id)
            except (ValueError, TypeError):
                # If we can't parse the timestamp, skip it
                continue

        removed = 0
        with self._lock:
            for stream_id in stale:
                session = self.sessions.get(stream_id)
                if session is None:
                    continue
                with session._lock:
                    if session.status == "finishing":
                        continue
                    try:
                        last = datetime.fromisoformat(str(session.last_chunk_at))
                        if (now_time - last).total_seconds() <= timeout_seconds:
                            continue
                    except (ValueError, TypeError):
                        continue
                    self.sessions.pop(stream_id, None)
                    removed += 1
        return removed
