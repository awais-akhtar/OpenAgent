"""Stage 11 local voice session runtime."""

from __future__ import annotations

import base64
import io
import json
import math
import os
from pathlib import Path
import shutil
import stat
import struct
import tempfile
import threading
from typing import Any
from uuid import uuid4
import wave
import zipfile

from ..media.media import MediaManager
from ..security.egress import EgressClient
from ...infrastructure.persistence.models import (
    AuditEvent,
    ContextEvent,
    stable_id,
    utc_now,
)
from ..security.process_policy import ProcessPolicy, run_process
from ...infrastructure.persistence.storage import OpenAgentStore
from openagent.infrastructure.util.files import is_within
from openagent.infrastructure.util.limits import MIB, VOICE_STREAM_MAX_BYTES
from openagent.infrastructure.util.text import public_error_text


VOSK_SMALL_EN_MODEL = "vosk-model-small-en-us-0.15"
VOSK_SMALL_EN_URL = f"https://alphacephei.com/vosk/models/{VOSK_SMALL_EN_MODEL}.zip"
VOSK_SMALL_EN_URLS = [VOSK_SMALL_EN_URL]


class VoiceNotFoundError(ValueError):
    """An unknown or foreign voice stream or voice session; a ValueError so older callers still treat it as a refusal, a 404 for routes."""


class VoiceRuntime:
    """Local voice session records, transcripts, personas, and TTS scripts."""

    def __init__(self, store: OpenAgentStore):
        self.store = store
        self._partial_vosk_lock = threading.RLock()
        self._partial_vosk_model: Any = None
        self._partial_vosk_model_path = ""
        self._partial_vosk_sessions: dict[str, dict[str, Any]] = {}
        self.initialize()
        self.auto_configure_vosk_model()
        self.seed_personas()

    def initialize(self) -> None:
        self.store.initialize()

    def seed_personas(self) -> None:
        self.upsert_persona(
            name="Default Local Voice",
            project="default",
            language="en",
            style="clear, concise, privacy-first",
            metadata={"seeded": True, "voice_cloning": "local-voiceprint-record"},
        )

    def upsert_persona(
        self,
        *,
        name: str,
        project: str = "default",
        language: str = "en",
        style: str = "clear",
        voiceprint_asset_id: str = "",
        metadata: dict[str, Any] | None = None,
        owner: str = "",
    ) -> dict[str, Any]:
        name = name.strip() or "Local Voice"
        project = project.strip() or "default"
        stored_owner = (owner or "").strip() or "local"
        # Local-owner ids stay unchanged so existing rows keep resolving.
        if stored_owner == "local":
            persona_id = stable_id("voice-persona", project, name)
        else:
            persona_id = stable_id("voice-persona", project, name, stored_owner)
        now = utc_now()
        with self.store.session() as connection:
            existing = connection.execute(
                "SELECT owner FROM voice_personas WHERE id = ?", (persona_id,)
            ).fetchone()
            if (
                existing is not None
                and owner
                and str(existing["owner"] or "local") != stored_owner
            ):
                raise PermissionError("Voice persona belongs to another account.")
            connection.execute(
                """
                INSERT OR REPLACE INTO voice_personas (
                    id, project, name, language, style, voiceprint_asset_id,
                    metadata_json, created_at, updated_at, owner
                ) VALUES (?, ?, ?, ?, ?, ?, ?, COALESCE((SELECT created_at FROM voice_personas WHERE id = ?), ?), ?, ?)
                """,
                (
                    persona_id,
                    project,
                    name,
                    language.strip() or "en",
                    style.strip() or "clear",
                    voiceprint_asset_id.strip(),
                    json.dumps(metadata or {}, sort_keys=True),
                    persona_id,
                    now,
                    now,
                    existing["owner"]
                    if existing is not None and not owner
                    else stored_owner,
                ),
            )
        self.store.add_audit_event(
            AuditEvent(
                actor="voice",
                action="voice.persona.upsert",
                resource=f"persona:{persona_id}",
                project=project,
                metadata={
                    "language": language,
                    "voiceprint_asset_id": bool(voiceprint_asset_id),
                },
            )
        )
        return self.get_persona(persona_id, owner=owner) or {}

    def clone_voice_from_audio(
        self,
        *,
        name: str,
        audio_data: bytes,
        filename: str = "voiceprint.wav",
        project: str = "default",
        owner: str = "",
        language: str = "en",
        style: str = "cloned-local",
        consent: str = "",
        metadata: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        if not audio_data:
            raise ValueError("Voice clone audio data is required.")
        if not consent.strip():
            raise ValueError("Voice cloning requires an explicit local consent note.")
        media = MediaManager(self.store)
        audio_profile = analyze_wav_audio(audio_data)
        asset = media.ingest_bytes(
            audio_data,
            filename=filename,
            project=project,
            owner=owner,
            title=f"Voiceprint: {name}",
            source="voice:clone",
            metadata={
                "consent": consent,
                "audio_profile": audio_profile,
                "voice_clone": True,
                **(metadata or {}),
            },
        )
        persona = self.upsert_persona(
            name=name,
            project=project,
            language=language,
            style=style,
            voiceprint_asset_id=asset["id"],
            owner=owner,
            metadata={
                "voice_cloning": "local-voiceprint-record",
                "consent": consent,
                "audio_profile": audio_profile,
                **(metadata or {}),
            },
        )
        self.store.add_audit_event(
            AuditEvent(
                actor="voice",
                action="voice.clone.create",
                resource=f"persona:{persona['id']}",
                project=project,
                metadata={"voiceprint_asset_id": asset["id"], "language": language},
            )
        )
        return {
            "persona": persona,
            "voiceprint_asset": asset,
            "audio_profile": audio_profile,
            "privacy_boundary": "Voice clone records store submitted voiceprint audio locally and require explicit consent metadata.",
        }

    def get_persona(self, persona_id: str, *, owner: str = "") -> dict[str, Any] | None:
        """Return a persona. A non-empty ``owner`` must match; seeded built-ins are shared.

        An empty ``owner`` means auth is not enforced (single-user desktop).
        """
        with self.store.session() as connection:
            row = connection.execute(
                "SELECT * FROM voice_personas WHERE id = ?", (persona_id,)
            ).fetchone()
        if row is None:
            return None
        persona = persona_row(row)
        if (
            owner
            and persona["owner"] != owner
            and not persona["metadata"].get("seeded")
        ):
            return None
        return persona

    def personas(
        self, *, project: str = "default", owner: str = ""
    ) -> list[dict[str, Any]]:
        with self.store.session() as connection:
            rows = connection.execute(
                "SELECT * FROM voice_personas WHERE project IN (?, 'default') ORDER BY project, name",
                (project,),
            ).fetchall()
        personas = [persona_row(row) for row in rows]
        if owner:
            personas = [
                p
                for p in personas
                if p["owner"] == owner or p["metadata"].get("seeded")
            ]
        return personas

    def update_persona(
        self,
        persona_id: str,
        *,
        owner: str = "",
        name: str | None = None,
        language: str | None = None,
        style: str | None = None,
        voiceprint_asset_id: str | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> dict[str, Any] | None:
        """Update a persona in place (the id never changes). None when not visible to ``owner``.

        Seeded built-ins are refused with PermissionError. The row owner is never changed.
        """
        current = self.get_persona(persona_id, owner=owner)
        if current is None:
            return None
        if current["metadata"].get("seeded"):
            raise PermissionError("The built-in voice persona cannot be modified.")
        if voiceprint_asset_id:
            asset = MediaManager(self.store).get_asset(
                voiceprint_asset_id.strip(),
                project=current["project"],
                owner=owner,
            )
            if asset is None:
                raise ValueError(
                    "voiceprint_asset_id does not refer to a media asset in this project."
                )
        new_name = (
            current["name"] if name is None else (name.strip() or current["name"])
        )
        with self.store.session() as connection:
            connection.execute(
                "UPDATE voice_personas SET name = ?, language = ?, style = ?, voiceprint_asset_id = ?, "
                "metadata_json = ?, updated_at = ? WHERE id = ?",
                (
                    new_name,
                    (
                        current["language"]
                        if language is None
                        else language.strip() or current["language"]
                    ),
                    (
                        current["style"]
                        if style is None
                        else style.strip() or current["style"]
                    ),
                    current["voiceprint_asset_id"]
                    if voiceprint_asset_id is None
                    else voiceprint_asset_id.strip(),
                    json.dumps(
                        current["metadata"] if metadata is None else metadata,
                        sort_keys=True,
                    ),
                    utc_now(),
                    persona_id,
                ),
            )
        self.store.add_audit_event(
            AuditEvent(
                actor="voice",
                action="voice.persona.update",
                resource=f"persona:{persona_id}",
                project=current["project"],
                metadata={},
            )
        )
        return self.get_persona(persona_id, owner=owner)

    def delete_persona(self, persona_id: str, *, owner: str = "") -> bool:
        """Delete a persona the caller owns; seeded built-ins cannot be deleted by an authed owner."""
        with self.store.session() as connection:
            row = connection.execute(
                "SELECT * FROM voice_personas WHERE id = ?", (persona_id,)
            ).fetchone()
            if row is None:
                return False
            persona = persona_row(row)
            if owner and persona["owner"] != owner:
                return False
            connection.execute("DELETE FROM voice_personas WHERE id = ?", (persona_id,))
        self.store.add_audit_event(
            AuditEvent(
                actor="voice",
                action="voice.persona.delete",
                resource=f"persona:{persona_id}",
                project=persona["project"],
                metadata={},
            )
        )
        return True

    def create_session(
        self,
        *,
        project: str = "default",
        mode: str = "push_to_talk",
        persona_id: str = "",
        language: str = "en",
        wake_word: str = "",
        always_listening: bool = False,
        metadata: dict[str, Any] | None = None,
        owner: str = "",
    ) -> dict[str, Any]:
        if always_listening and mode != "always_listening":
            mode = "always_listening"
        if mode not in {
            "push_to_talk",
            "wake_word",
            "always_listening",
            "transcription",
        }:
            raise ValueError("Unsupported voice session mode.")
        project = project.strip() or "default"
        if (
            persona_id
            and owner
            and self.get_persona(persona_id) is not None
            and self.get_persona(persona_id, owner=owner) is None
        ):
            raise ValueError("Voice persona not found.")
        now = utc_now()
        session_id = stable_id(
            "voice-session", project, mode, language, now, uuid4().hex
        )
        boundary = {
            "privacy_boundary": "Voice runtime stores transcripts and submitted audio locally. Microphone capture enters only through explicit client audio upload.",
            "explicit_client_audio_input": True,
        }
        with self.store.session() as connection:
            connection.execute(
                """
                INSERT INTO voice_sessions (
                    id, project, mode, persona_id, language, wake_word, always_listening,
                    status, metadata_json, created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    session_id,
                    project,
                    mode,
                    persona_id,
                    language.strip() or "en",
                    wake_word.strip(),
                    1 if always_listening else 0,
                    "active",
                    json.dumps(
                        {
                            **boundary,
                            **(metadata or {}),
                            "owner": (owner or "").strip() or "local",
                        },
                        sort_keys=True,
                    ),
                    now,
                    now,
                ),
            )
        self.store.add_audit_event(
            AuditEvent(
                actor="voice",
                action="voice.session.create",
                resource=f"voice-session:{session_id}",
                project=project,
                metadata={"mode": mode, "always_listening": always_listening},
            )
        )
        return self.get_session(session_id) or {}

    def close_session(
        self, session_id: str, *, owner: str = "", project: str = ""
    ) -> dict[str, Any]:
        if self.get_session(session_id, owner=owner, project=project) is None:
            raise ValueError(f"Unknown voice session '{session_id}'.")
        now = utc_now()
        with self.store.session() as connection:
            connection.execute(
                "UPDATE voice_sessions SET status = ?, updated_at = ? WHERE id = ?",
                ("closed", now, session_id),
            )
        session = self.get_session(session_id)
        if session is None:
            raise ValueError(f"Unknown voice session '{session_id}'.")
        self.store.add_audit_event(
            AuditEvent(
                actor="voice",
                action="voice.session.close",
                resource=f"voice-session:{session_id}",
                project=session["project"],
            )
        )
        return session

    def get_session(
        self, session_id: str, *, owner: str = "", project: str = ""
    ) -> dict[str, Any] | None:
        """Return a session, or None when it is missing or not the caller's.

        An empty ``owner`` means auth is not enforced (single-user desktop) and
        skips the ownership check; a non-empty owner must match the owner
        recorded at creation (legacy rows without one belong to ``local``).
        """
        with self.store.session() as connection:
            row = connection.execute(
                "SELECT * FROM voice_sessions WHERE id = ?", (session_id,)
            ).fetchone()
        if not row:
            return None
        session = session_row(row)
        if owner and str(session["metadata"].get("owner") or "local") != owner:
            return None
        if project and session["project"] != project:
            return None
        return session

    def sessions(
        self,
        *,
        project: str = "default",
        status: str = "",
        limit: int = 50,
        owner: str = "",
    ) -> list[dict[str, Any]]:
        clauses = ["project = ?"]
        params: list[Any] = [project]
        if owner:
            clauses.append(
                "COALESCE(json_extract(metadata_json, '$.owner'), 'local') = ?"
            )
            params.append(owner)
        if status:
            clauses.append("status = ?")
            params.append(status)
        params.append(max(1, min(limit, 200)))
        with self.store.session() as connection:
            rows = connection.execute(
                f"SELECT * FROM voice_sessions WHERE {' AND '.join(clauses)} ORDER BY updated_at DESC LIMIT ?",
                tuple(params),
            ).fetchall()
        return [session_row(row) for row in rows]

    def add_transcript(
        self,
        session_id: str,
        *,
        text: str,
        speaker: str = "user",
        role: str = "user",
        audio_asset_id: str = "",
        is_final: bool = True,
        metadata: dict[str, Any] | None = None,
        owner: str = "",
    ) -> dict[str, Any]:
        session = self.get_session(session_id, owner=owner)
        if session is None:
            raise ValueError(f"Unknown voice session '{session_id}'.")
        text = text.strip()
        if not text:
            raise ValueError("Transcript text is required.")
        now = utc_now()
        turn_id = stable_id(
            "voice-turn", session_id, speaker, role, text, now, uuid4().hex
        )
        with self.store.session() as connection:
            connection.execute(
                """
                INSERT INTO voice_turns (
                    id, session_id, project, speaker, role, text, audio_asset_id,
                    is_final, metadata_json, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    turn_id,
                    session_id,
                    session["project"],
                    speaker.strip() or "user",
                    role.strip() or "user",
                    text,
                    audio_asset_id.strip(),
                    1 if is_final else 0,
                    json.dumps(metadata or {}, sort_keys=True),
                    now,
                ),
            )
            connection.execute(
                "UPDATE voice_sessions SET updated_at = ? WHERE id = ?",
                (now, session_id),
            )
        self.store.add_event(
            ContextEvent(
                title=f"Voice transcript: {speaker}",
                content=text,
                type="voice_transcript",
                source="voice",
                project=session["project"],
                metadata={
                    "session_id": session_id,
                    "turn_id": turn_id,
                    "audio_asset_id": audio_asset_id,
                    "owner": (owner or "").strip() or "local",
                },
            )
        )
        self.store.add_audit_event(
            AuditEvent(
                actor="voice",
                action="voice.transcript.add",
                resource=f"voice-turn:{turn_id}",
                project=session["project"],
                metadata={"session_id": session_id, "is_final": is_final},
            )
        )
        return self.get_turn(turn_id) or {}

    def transcribe_audio(
        self,
        session_id: str,
        *,
        audio_data: bytes,
        filename: str = "speech.wav",
        speaker: str = "user",
        transcript_hint: str = "",
        language: str = "en",
        stt_engine: str = "",
        allow_fallback_stt: bool = False,
        owner: str = "",
        metadata: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        session = self.get_session(session_id, owner=owner)
        if session is None:
            raise ValueError(f"Unknown voice session '{session_id}'.")
        if not audio_data:
            raise ValueError("Audio data is required for speech-to-text.")
        media = MediaManager(self.store)
        audio_profile = analyze_wav_audio(audio_data)
        stt_result = (
            {
                "status": "provided_hint",
                "engine": "transcript_hint",
                "transcript": clean_transcript_text(transcript_hint),
                "message": "",
                "confidence": "provided",
            }
            if transcript_hint.strip()
            else transcribe_with_local_engine(
                audio_data,
                filename=filename,
                language=language,
                preferred_engine=stt_engine,
                allow_fallback=allow_fallback_stt,
            )
        )
        asset = media.ingest_bytes(
            audio_data,
            filename=filename,
            project=session["project"],
            owner=owner,
            title="Local speech-to-text audio",
            source="voice:stt",
            metadata={
                "language": language,
                "speaker": speaker,
                "transcript_hint": transcript_hint,
                "audio_profile": audio_profile,
                "stt_result": stt_result,
                **(metadata or {}),
            },
        )
        transcript = str(stt_result.get("transcript", "")).strip()
        transcript_status = str(stt_result.get("status", "unavailable"))
        display_text = (
            transcript
            or stt_result.get("message")
            or local_audio_capture_notice(audio_profile, asset["content_hash"])
        )
        turn = self.add_transcript(
            session_id,
            owner=owner,
            text=display_text,
            speaker=speaker,
            role="user",
            audio_asset_id=asset["id"],
            metadata={
                "stt": {
                    "provider": stt_result.get("engine", "unavailable"),
                    "status": transcript_status,
                    "language": language,
                    "requested_engine": stt_engine,
                    "allow_fallback_stt": allow_fallback_stt,
                    "audio_asset_id": asset["id"],
                    "audio_profile": audio_profile,
                    "prepared_audio_profile": stt_result.get(
                        "prepared_audio_profile", {}
                    ),
                    "confidence": stt_result.get("confidence", "unknown"),
                    "warnings": stt_result.get("warnings", []),
                    "message": stt_result.get("message", ""),
                    "engines": stt_result.get("engines", []),
                    "privacy_boundary": "Audio bytes were supplied by the client and stored locally before transcript creation.",
                }
            },
        )
        self.store.add_audit_event(
            AuditEvent(
                actor="voice",
                action="voice.stt.transcribe",
                resource=f"voice-turn:{turn['id']}",
                project=session["project"],
                metadata={"audio_asset_id": asset["id"], "language": language},
            )
        )
        return {
            "project": session["project"],
            "session_id": session_id,
            "turn": turn,
            "audio_asset": asset,
            "transcript": transcript,
            "display_text": display_text,
            "transcript_status": transcript_status,
            "stt_engine": stt_result.get("engine", ""),
            "stt_message": stt_result.get("message", ""),
            "confidence": stt_result.get("confidence", "unknown"),
            "warnings": stt_result.get("warnings", []),
            "prepared_audio_profile": stt_result.get("prepared_audio_profile", {}),
            "available_stt_engines": stt_result.get("engines", local_stt_engines()),
            "audio_profile": audio_profile,
            "privacy_boundary": "Speech-to-text stores submitted audio and transcript locally; microphone capture is explicit client input.",
        }

    def synthesize_text(
        self,
        *,
        text: str,
        session_id: str = "",
        project: str = "default",
        owner: str = "",
        persona_id: str = "",
        voice: str = "local-script",
    ) -> dict[str, Any]:
        text = text.strip()
        if not text:
            raise ValueError("Text is required for speech synthesis.")
        if session_id:
            session = self.get_session(session_id, owner=owner)
            if session is None:
                raise ValueError(f"Unknown voice session '{session_id}'.")
            project = session["project"]
        segments = [
            segment.strip()
            for segment in text.replace("\n", " ").split(".")
            if segment.strip()
        ]
        from .synthesis import synthesize_local_speech

        synthesis = synthesize_local_speech(text, voice)
        wav_bytes = synthesis["audio_bytes"]
        media = MediaManager(self.store)
        audio_asset = media.ingest_bytes(
            wav_bytes,
            filename=f"tts-{stable_id(project, session_id, text)}.wav",
            project=project,
            owner=owner,
            title="Local speech audio",
            source="voice:local-synth",
            metadata={
                "source_text": text,
                "voice": synthesis["voice"],
                "engine": synthesis["engine"],
                "persona_id": persona_id,
            },
        )
        result = {
            "project": project,
            "session_id": session_id,
            "persona_id": persona_id,
            "voice": synthesis["voice"],
            "audio_status": "generated_wav",
            "engine": synthesis["engine"],
            "duration_seconds": synthesis["duration_seconds"],
            "audio_asset_id": audio_asset["id"],
            "audio_mime_type": audio_asset["mime_type"],
            "segments": segments or [text],
            "privacy_boundary": "No external TTS provider is called; a local WAV artifact is generated and stored inside the OpenAgent data directory.",
            "created_at": utc_now(),
        }
        if session_id:
            self.add_transcript(
                session_id,
                text=text,
                speaker=voice,
                role="assistant",
                owner=owner,
                metadata={"tts": result},
            )
        self.store.add_audit_event(
            AuditEvent(
                actor="voice",
                action="voice.tts.audio",
                resource=f"voice-session:{session_id or project}",
                project=project,
                metadata={
                    "voice": voice,
                    "segments": len(result["segments"]),
                    "audio_asset_id": audio_asset["id"],
                },
            )
        )
        return result

    def translate_text(
        self,
        *,
        text: str,
        project: str = "default",
        source_language: str = "auto",
        target_language: str = "en",
        owner: str = "",
    ) -> dict[str, Any]:
        text = text.strip()
        if not text:
            raise ValueError("Text is required for translation.")
        translated = local_translate(text, target_language=target_language)
        translation_id = stable_id(
            "voice-translation",
            project,
            source_language,
            target_language,
            text,
            utc_now(),
            uuid4().hex,
        )
        created_at = utc_now()
        with self.store.session() as connection:
            connection.execute(
                """
                INSERT INTO voice_translations (
                    id, project, source_language, target_language, source_text,
                    translated_text, provider, metadata_json, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    translation_id,
                    project,
                    source_language,
                    target_language,
                    text,
                    translated,
                    "local-rule",
                    json.dumps(
                        {
                            "lossless": translated == text,
                            "owner": (owner or "").strip() or "local",
                        },
                        sort_keys=True,
                    ),
                    created_at,
                ),
            )
        self.store.add_audit_event(
            AuditEvent(
                actor="voice",
                action="voice.translate",
                resource=f"translation:{translation_id}",
                project=project,
                metadata={
                    "source_language": source_language,
                    "target_language": target_language,
                },
            )
        )
        return {
            "id": translation_id,
            "project": project,
            "source_language": source_language,
            "target_language": target_language,
            "source_text": text,
            "translated_text": translated,
            "provider": "local-rule",
            "created_at": created_at,
        }

    # ------------------------------------------------------------------
    # Browser microphone streaming (chunked upload protocol)
    # ------------------------------------------------------------------

    def start_stream_session(
        self,
        *,
        project: str = "default",
        owner: str = "local",
        voice_session_id: str = "",
        audio_format: str = "webm",
        language: str = "en",
        stt_engine: str = "",
        enable_partial_transcription: bool = False,
        sample_rate: int = 16000,
    ) -> dict[str, Any]:
        """Open a new streaming capture session; returns stream_id."""
        sample_rate = int(sample_rate)
        if sample_rate < 8000 or sample_rate > 96000:
            raise ValueError("sample_rate must be between 8000 and 96000 Hz.")
        if (
            voice_session_id
            and self.get_session(
                voice_session_id, owner=owner or "local", project=project or "default"
            )
            is None
        ):
            raise VoiceNotFoundError(
                "Voice session not found in the requested project."
            )
        stream_id = uuid4().hex
        now = utc_now()
        with self.store.session() as connection:
            connection.execute(
                """
                INSERT INTO voice_stream_sessions
                    (id, project, owner, voice_session_id, status, chunk_count, audio_format,
                     language, stt_engine, transcription, created_at)
                VALUES (?, ?, ?, ?, 'open', 0, ?, ?, ?, '', ?)
                """,
                (
                    stream_id,
                    project or "default",
                    owner or "local",
                    voice_session_id,
                    audio_format or "webm",
                    language or "en",
                    stt_engine,
                    now,
                ),
            )
        partial = {
            "enabled": False,
            "status": "unavailable",
            "engine": "",
            "message": "",
        }
        if enable_partial_transcription:
            partial = self._start_partial_vosk_session(
                stream_id, owner or "local", sample_rate
            )
        return {
            "stream_id": stream_id,
            "status": "open",
            "project": project,
            "created_at": now,
            "partial_transcription": partial,
        }

    def _start_partial_vosk_session(
        self, stream_id: str, owner: str, sample_rate: int
    ) -> dict[str, Any]:
        """Start a bounded Vosk recognizer from an NVMe-backed local model."""
        self.auto_configure_vosk_model()
        model_path = os.environ.get("OPENAGENT_VOSK_MODEL", "").strip()
        if not model_path or not Path(model_path).is_dir():
            return {
                "enabled": False,
                "status": "unavailable",
                "engine": "vosk",
                "message": "A local Vosk model is not configured.",
            }
        try:
            from ...adaptive_engine.residency.nvme_storage import require_nvme_path

            model_path = str(require_nvme_path(model_path)["path"])
        except (OSError, RuntimeError, TypeError, ValueError) as exc:
            return {
                "enabled": False,
                "status": "unavailable",
                "engine": "vosk",
                "message": f"Vosk model is not admitted on local NVMe storage: {exc}",
            }
        try:
            import vosk  # type: ignore
        except ImportError:
            return {
                "enabled": False,
                "status": "unavailable",
                "engine": "vosk",
                "message": "The local Vosk package is not installed.",
            }

        with self._partial_vosk_lock:
            if stream_id in self._partial_vosk_sessions:
                raise ValueError(
                    "Partial transcription is already active for this stream."
                )
            if len(self._partial_vosk_sessions) >= 4:
                return {
                    "enabled": False,
                    "status": "unavailable",
                    "engine": "vosk",
                    "message": "The local partial-transcription session limit has been reached.",
                }
            try:
                if (
                    self._partial_vosk_model is None
                    or self._partial_vosk_model_path != model_path
                ):
                    self._partial_vosk_model = vosk.Model(model_path)
                    self._partial_vosk_model_path = model_path
                recognizer = vosk.KaldiRecognizer(self._partial_vosk_model, sample_rate)
                if hasattr(recognizer, "SetWords"):
                    recognizer.SetWords(False)
            except Exception as exc:
                return {
                    "enabled": False,
                    "status": "unavailable",
                    "engine": "vosk",
                    "message": f"Local Vosk could not start: {exc}",
                }
            self._partial_vosk_sessions[stream_id] = {
                "owner": owner,
                "model": self._partial_vosk_model,
                "recognizer": recognizer,
                "finalized": [],
                "next_sequence": 0,
                "total_bytes": 0,
            }
        return {
            "enabled": True,
            "status": "ready",
            "engine": "vosk",
            "sample_rate": sample_rate,
        }

    def push_stream_partial(
        self,
        stream_id: str,
        *,
        pcm_s16le: bytes,
        sequence: int,
        owner: str = "local",
    ) -> dict[str, Any]:
        """Feed one ordered PCM16 microphone block and return Vosk's real interim text."""
        stream_id = str(stream_id or "").strip()
        if not stream_id:
            raise ValueError("stream_id is required.")
        if not pcm_s16le or len(pcm_s16le) % 2:
            raise ValueError("Partial audio must contain non-empty 16-bit PCM samples.")
        if len(pcm_s16le) > 512 * 1024:
            raise ValueError("Partial audio chunk exceeds the 512 KiB limit.")
        with self.store.session() as connection:
            row = connection.execute(
                "SELECT owner, status FROM voice_stream_sessions WHERE id = ?",
                (stream_id,),
            ).fetchone()
        if row is None or (owner and row["owner"] != owner):
            raise VoiceNotFoundError("Stream session not found.")
        if row["status"] != "open":
            raise ValueError("Stream session is already closed.")

        with self._partial_vosk_lock:
            state = self._partial_vosk_sessions.get(stream_id)
            if state is None or (owner and state["owner"] != owner):
                raise ValueError(
                    "Partial transcription is unavailable for this stream."
                )
            if int(sequence) != state["next_sequence"]:
                raise ValueError("Partial audio chunks must arrive in sequence.")
            if state["total_bytes"] + len(pcm_s16le) > VOICE_STREAM_MAX_BYTES:
                raise ValueError("Partial audio stream exceeds the 32 MiB limit.")
            state["total_bytes"] += len(pcm_s16le)
            state["next_sequence"] += 1
            recognizer = state["recognizer"]
            if recognizer.AcceptWaveform(pcm_s16le):
                final_text = str(
                    json.loads(recognizer.Result()).get("text", "")
                ).strip()
                if final_text:
                    state["finalized"].append(final_text)
                interim_text = ""
            else:
                interim_text = str(
                    json.loads(recognizer.PartialResult()).get("partial", "")
                ).strip()
            transcript = " ".join([*state["finalized"], interim_text]).strip()
        return {
            "stream_id": stream_id,
            "sequence": int(sequence),
            "partial_transcript": transcript,
            "partial_transcript_status": "partial" if transcript else "listening",
            "partial_transcription_engine": "vosk",
        }

    def _discard_partial_vosk_session(self, stream_id: str) -> None:
        with self._partial_vosk_lock:
            self._partial_vosk_sessions.pop(str(stream_id or "").strip(), None)
            if not self._partial_vosk_sessions:
                # A recognizer keeps the shared model reachable. Drop both the
                # session and manager references as soon as the last stream
                # ends so Vosk's resident weights can be reclaimed.
                self._partial_vosk_model = None
                self._partial_vosk_model_path = ""

    def push_stream_chunk(
        self,
        stream_id: str,
        *,
        audio_data: bytes,
        sequence: int,
        owner: str = "local",
    ) -> dict[str, Any]:
        """Append a binary audio chunk to an open streaming session."""
        stream_id = str(stream_id or "").strip()
        if not stream_id:
            raise ValueError("stream_id is required.")
        if not audio_data:
            raise ValueError("audio_data must not be empty.")
        if type(sequence) is not int or sequence < 0:
            raise ValueError("sequence must be a non-negative integer.")
        if len(audio_data) > VOICE_STREAM_MAX_BYTES:
            raise ValueError("Audio chunk exceeds the stream size limit.")
        chunk_id = uuid4().hex
        now = utc_now()
        with self.store.session() as connection:
            # Take the write lock before reading the status: a finish cannot then
            # claim the stream before this chunk commits, and concurrent uploads
            # cannot both fit under the limit.
            connection.execute("BEGIN IMMEDIATE")
            row = connection.execute(
                "SELECT id, owner, status FROM voice_stream_sessions WHERE id = ?",
                (stream_id,),
            ).fetchone()
            if row is None:
                raise VoiceNotFoundError("Stream session not found.")
            if owner and row["owner"] != owner:
                raise VoiceNotFoundError("Stream session not found.")
            if row["status"] != "open":
                raise ValueError("Stream session is already closed.")
            if connection.execute(
                "SELECT 1 FROM voice_stream_chunks WHERE stream_id=? AND sequence=?",
                (stream_id, sequence),
            ).fetchone():
                raise ValueError("Audio chunk sequence has already been received.")
            stored = connection.execute(
                "SELECT COALESCE(SUM(LENGTH(audio_data)), 0) FROM voice_stream_chunks WHERE stream_id = ?",
                (stream_id,),
            ).fetchone()[0]
            if stored + len(audio_data) > VOICE_STREAM_MAX_BYTES:
                raise ValueError(
                    f"Audio stream exceeds the {VOICE_STREAM_MAX_BYTES}-byte limit."
                )
            connection.execute(
                "INSERT INTO voice_stream_chunks (id, stream_id, sequence, audio_data, created_at) VALUES (?, ?, ?, ?, ?)",
                (chunk_id, stream_id, int(sequence), audio_data, now),
            )
            connection.execute(
                "UPDATE voice_stream_sessions SET chunk_count = chunk_count + 1 WHERE id = ?",
                (stream_id,),
            )
        return {
            "stream_id": stream_id,
            "chunk_id": chunk_id,
            "sequence": sequence,
            "received": True,
        }

    def finish_stream_session(
        self,
        stream_id: str,
        *,
        owner: str = "local",
        speaker: str = "user",
        transcript_hint: str = "",
        allow_fallback_stt: bool = False,
    ) -> dict[str, Any]:
        """Assemble chunks, run STT, close the stream session, return transcription."""
        stream_id = str(stream_id or "").strip()
        if not stream_id:
            raise ValueError("stream_id is required.")
        with self.store.session() as connection:
            row = connection.execute(
                "SELECT * FROM voice_stream_sessions WHERE id = ?", (stream_id,)
            ).fetchone()
            if row is None:
                raise VoiceNotFoundError("Stream session not found.")
            if owner and row["owner"] != owner:
                raise VoiceNotFoundError("Stream session not found.")
            if row["status"] == "closed":
                self._discard_partial_vosk_session(stream_id)
                return {
                    "stream_id": stream_id,
                    "status": "closed",
                    "transcription": row["transcription"],
                }
            if row["status"] == "cancelled":
                self._discard_partial_vosk_session(stream_id)
                return {
                    "stream_id": stream_id,
                    "status": "cancelled",
                    "transcription": "",
                }
            if row["status"] == "finishing":
                return {
                    "stream_id": stream_id,
                    "status": "finishing",
                    "transcription": "",
                }
            # Claim before reading chunks so a concurrent cancel or upload
            # cannot race with transcription.
            claimed = connection.execute(
                "UPDATE voice_stream_sessions SET status='finishing' WHERE id=? AND owner=? AND status='open'",
                (stream_id, row["owner"]),
            )
            if claimed.rowcount != 1:
                latest = connection.execute(
                    "SELECT status, transcription FROM voice_stream_sessions WHERE id=? AND owner=?",
                    (stream_id, row["owner"]),
                ).fetchone()
                if latest is None:
                    raise VoiceNotFoundError("Stream session not found.")
                return {
                    "stream_id": stream_id,
                    "status": latest["status"],
                    "transcription": latest["transcription"],
                }
            chunks = connection.execute(
                "SELECT audio_data FROM voice_stream_chunks WHERE stream_id = ? ORDER BY sequence ASC",
                (stream_id,),
            ).fetchall()
        assembled = b"".join(c["audio_data"] for c in chunks)
        transcription_text = ""
        transcription_result: dict[str, Any] = {}
        transcription_error = ""
        if assembled:
            try:
                transcription_result = self.transcribe_audio(
                    str(row["voice_session_id"]),
                    audio_data=assembled,
                    filename=f"stream-{stream_id}.{row['audio_format'] or 'webm'}",
                    speaker=speaker,
                    transcript_hint=transcript_hint,
                    language=str(row["language"] or "en"),
                    stt_engine=str(row["stt_engine"] or ""),
                    allow_fallback_stt=allow_fallback_stt,
                    owner=owner,
                )
                transcription_text = str(transcription_result.get("transcript", ""))
            except Exception as exc:
                transcription_text = ""
                transcription_error = public_error_text(exc, "Transcription failed.")
        now = utc_now()
        with self.store.session() as connection:
            connection.execute(
                "UPDATE voice_stream_sessions SET status='closed', transcription=?, finished_at=? WHERE id=? AND owner=? AND status='finishing'",
                (transcription_text, now, stream_id, row["owner"]),
            )
            # The recording is now a media asset; a failed run keeps its only copy.
            if not transcription_error:
                connection.execute(
                    "DELETE FROM voice_stream_chunks WHERE stream_id = ?", (stream_id,)
                )
        self._discard_partial_vosk_session(stream_id)
        return {
            "stream_id": stream_id,
            "status": "closed",
            "transcription": transcription_text,
            "transcript_status": str(
                transcription_result.get(
                    "transcript_status",
                    "error" if transcription_error else "unavailable",
                )
            ),
            "stt_engine": str(transcription_result.get("stt_engine", "")),
            "confidence": transcription_result.get("confidence", "unknown"),
            "stt_message": str(
                transcription_result.get("stt_message", transcription_error)
            ),
            "audio_profile": transcription_result.get("audio_profile", {}),
            "chunk_count": len(chunks),
            "finished_at": now,
        }

    def cancel_stream_session(
        self, stream_id: str, *, owner: str = "local"
    ) -> dict[str, Any]:
        """Discard an unfinished browser capture without running transcription."""
        stream_id = str(stream_id or "").strip()
        if not stream_id:
            raise ValueError("stream_id is required.")
        now = utc_now()
        with self.store.session() as connection:
            row = connection.execute(
                "SELECT id, owner, status FROM voice_stream_sessions WHERE id = ?",
                (stream_id,),
            ).fetchone()
            if row is None or (owner and row["owner"] != owner):
                # Keep unknown and foreign streams indistinguishable.
                raise VoiceNotFoundError("Stream session not found.")
            if row["status"] in {"closed", "finishing"}:
                return {
                    "stream_id": stream_id,
                    "status": row["status"],
                    "cancelled": False,
                }
            if row["status"] == "cancelled":
                self._discard_partial_vosk_session(stream_id)
                return {
                    "stream_id": stream_id,
                    "status": "cancelled",
                    "cancelled": True,
                }
            cursor = connection.execute(
                "UPDATE voice_stream_sessions SET status = 'cancelled', chunk_count = 0, transcription = '', finished_at = ? WHERE id = ? AND owner = ? AND status = 'open'",
                (now, stream_id, row["owner"]),
            )
            if cursor.rowcount != 1:
                latest = connection.execute(
                    "SELECT status FROM voice_stream_sessions WHERE id=? AND owner=?",
                    (stream_id, row["owner"]),
                ).fetchone()
                if latest is None:
                    raise VoiceNotFoundError("Stream session not found.")
                return {
                    "stream_id": stream_id,
                    "status": latest["status"],
                    "cancelled": latest["status"] == "cancelled",
                }
            connection.execute(
                "DELETE FROM voice_stream_chunks WHERE stream_id = ?", (stream_id,)
            )
        self._discard_partial_vosk_session(stream_id)
        return {
            "stream_id": stream_id,
            "status": "cancelled",
            "cancelled": True,
            "finished_at": now,
        }

    def get_turn(self, turn_id: str) -> dict[str, Any] | None:
        with self.store.session() as connection:
            row = connection.execute(
                "SELECT * FROM voice_turns WHERE id = ?", (turn_id,)
            ).fetchone()
        return turn_row(row) if row else None

    def turns(self, session_id: str, *, owner: str = "") -> list[dict[str, Any]]:
        if self.get_session(session_id, owner=owner) is None:
            return []
        with self.store.session() as connection:
            rows = connection.execute(
                "SELECT * FROM voice_turns WHERE session_id = ? ORDER BY created_at ASC",
                (session_id,),
            ).fetchall()
        return [turn_row(row) for row in rows]

    def status(self, *, project: str = "default", owner: str = "") -> dict[str, Any]:
        self.auto_configure_vosk_model()
        with self.store.session() as connection:
            if owner:
                sessions = connection.execute(
                    "SELECT count(*) FROM voice_sessions WHERE project = ? "
                    "AND COALESCE(json_extract(metadata_json, '$.owner'), 'local') = ?",
                    (project, owner),
                ).fetchone()[0]
                turns = connection.execute(
                    "SELECT count(*) FROM voice_turns WHERE project = ? AND session_id IN "
                    "(SELECT id FROM voice_sessions WHERE project = ? "
                    "AND COALESCE(json_extract(metadata_json, '$.owner'), 'local') = ?)",
                    (project, project, owner),
                ).fetchone()[0]
                translations = connection.execute(
                    "SELECT count(*) FROM voice_translations WHERE project = ? "
                    "AND COALESCE(json_extract(metadata_json, '$.owner'), 'local') = ?",
                    (project, owner),
                ).fetchone()[0]
            else:
                sessions = connection.execute(
                    "SELECT count(*) FROM voice_sessions WHERE project = ?", (project,)
                ).fetchone()[0]
                turns = connection.execute(
                    "SELECT count(*) FROM voice_turns WHERE project = ?", (project,)
                ).fetchone()[0]
                translations = connection.execute(
                    "SELECT count(*) FROM voice_translations WHERE project = ?",
                    (project,),
                ).fetchone()[0]
        return {
            "project": project,
            "sessions": sessions,
            "turns": turns,
            "translations": translations,
            "runtime": "local-session-runtime",
            "microphone_control": "explicit-client-audio-input",
            "stt": {
                "engines": local_stt_engines(),
                "privacy_boundary": "Only local STT engines are used by default. Browser or cloud speech services are not called by the backend.",
            },
            "privacy_boundary": "Voice text, submitted audio, and generated WAV artifacts stay in local SQLite/media storage.",
        }

    def vosk_model_path(self) -> Path:
        return self.store.data_dir / "models" / "vosk" / VOSK_SMALL_EN_MODEL

    def auto_configure_vosk_model(self) -> None:
        if os.environ.get("OPENAGENT_VOSK_MODEL", "").strip():
            return
        candidate = self.vosk_model_path()
        if candidate.exists() and candidate.is_dir():
            try:
                from ...adaptive_engine.residency.nvme_storage import require_nvme_path

                os.environ["OPENAGENT_VOSK_MODEL"] = str(
                    require_nvme_path(candidate)["path"]
                )
            except (OSError, RuntimeError, TypeError, ValueError):
                return

    def setup_vosk_model(
        self, *, allow_network: bool = False, project: str = "default"
    ) -> dict[str, Any]:
        model_dir = self.vosk_model_path()
        root = model_dir.parent
        try:
            from ...adaptive_engine.residency.nvme_storage import require_nvme_path

            require_nvme_path(self.store.data_dir)
        except (OSError, RuntimeError, TypeError, ValueError) as exc:
            raise ValueError(
                "Vosk setup is restricted to model storage on a proven local NVMe volume."
            ) from exc
        root.mkdir(parents=True, exist_ok=True)
        downloaded = False
        extracted_local_archive = False
        if not model_dir.exists():
            archive_path = root / f"{VOSK_SMALL_EN_MODEL}.zip"
            local_archive = first_existing_vosk_archive(root)
            if local_archive:
                with zipfile.ZipFile(local_archive) as archive:
                    safe_extract_zip(archive, root)
                extracted_local_archive = True
            else:
                if not allow_network:
                    raise ValueError(
                        "Vosk model setup requires allow_network=true or a local Vosk zip archive "
                        f"at {archive_path} or .tmp-vosk.zip in the OpenAgent repo root."
                    )
                errors = []
                for url in VOSK_SMALL_EN_URLS:
                    try:
                        download_file(url, archive_path, approved=allow_network)
                        with zipfile.ZipFile(archive_path) as archive:
                            safe_extract_zip(archive, root)
                        downloaded = True
                        break
                    except Exception as exc:
                        archive_path.unlink(missing_ok=True)
                        errors.append(f"{url}: {exc}")
            if not model_dir.exists():
                if local_archive:
                    raise ValueError(
                        f"Local Vosk archive did not contain {VOSK_SMALL_EN_MODEL}."
                    )
                raise ValueError(
                    "Vosk model download failed. " + " | ".join(errors[-2:])
                )
        try:
            require_nvme_path(model_dir)
        except (OSError, RuntimeError, TypeError, ValueError) as exc:
            raise ValueError(
                "Vosk setup produced a model outside proven local NVMe storage."
            ) from exc
        os.environ["OPENAGENT_VOSK_MODEL"] = str(model_dir)
        package_available = module_available("vosk")
        self.store.add_audit_event(
            AuditEvent(
                actor="voice",
                action="voice.vosk.setup",
                resource=f"vosk:{VOSK_SMALL_EN_MODEL}",
                project=project,
                metadata={
                    "allow_network": allow_network,
                    "downloaded": downloaded,
                    "local_archive": extracted_local_archive,
                    "package_available": package_available,
                },
            )
        )
        return {
            "engine": "vosk",
            "model": VOSK_SMALL_EN_MODEL,
            "model_path": str(model_dir),
            "downloaded": downloaded,
            "local_archive": extracted_local_archive,
            "package_available": package_available,
            "enabled": package_available and model_dir.exists(),
            "next_step": (
                "Vosk is ready for local STT."
                if package_available
                else "Voice dependencies are missing. Rerun `installers/windows/install.ps1` from the repository checkout."
            ),
            "privacy_boundary": "The Vosk acoustic model is downloaded into the local OpenAgent data directory and used only by local speech-to-text.",
            "stt": {"engines": local_stt_engines()},
        }

    def process_continuous_stream(
        self,
        session_id: str,
        audio_data: bytes,
        *,
        project: str = "default",
        owner: str = "",
        language: str = "en",
        metadata: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Acknowledge and audit one continuous-audio chunk.

        The audio is neither stored nor transcribed, and the result says so; the
        stream start/chunk/finish calls are the ones that keep a recording.
        """
        if not session_id:
            raise ValueError("session_id is required.")
        if not audio_data:
            raise ValueError("audio_data is required.")

        session = self.get_session(session_id, owner=owner)
        if session is None:
            raise VoiceNotFoundError(f"Voice session '{session_id}' not found.")

        received_at = utc_now()
        chunk_id = stable_id(
            "voice-stream-chunk", session_id, str(len(audio_data)), received_at
        )
        self.store.add_audit_event(
            AuditEvent(
                actor=owner or "local",
                action="voice.stream.chunk",
                resource=f"session:{session_id}",
                # The record belongs to the session, whatever project the caller names.
                project=session["project"],
                metadata={"chunk_id": chunk_id, "chunk_size": len(audio_data)},
            )
        )

        return {
            "chunk_id": chunk_id,
            "session_id": session_id,
            "chunk_size": len(audio_data),
            "received_at": received_at,
            "buffering": False,
            "stored": False,
            "message": "Audio was not stored or transcribed. Use /api/voice/stream/start, /chunk and /finish to record.",
        }


def safe_extract_zip(archive: zipfile.ZipFile, target_dir: Path) -> None:
    """Publish only the expected Vosk model after a bounded, staged extraction."""
    root = target_dir.resolve()
    members = archive.infolist()
    if len(members) > 10_000:
        raise ValueError("Vosk archive has too many members.")
    seen: set[str] = set()
    total = 0
    for member in members:
        name = member.filename
        parts = name.rstrip("/").split("/")
        if (
            not parts
            or parts[0] != VOSK_SMALL_EN_MODEL
            or any(
                part in {"", ".", ".."} or "\\" in part or ":" in part for part in parts
            )
            or stat.S_ISLNK(member.external_attr >> 16)
        ):
            raise ValueError(f"Unsafe Vosk archive member: {name}")
        key = "/".join(parts).casefold()
        if key in seen:
            raise ValueError(f"Duplicate Vosk archive member: {name}")
        seen.add(key)
        total += member.file_size
        if total > 512 * MIB:
            raise ValueError("Vosk archive exceeds the extracted size limit.")
    root.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".vosk-stage-", dir=root) as temporary:
        stage = Path(temporary)
        for member in members:
            destination = stage.joinpath(*member.filename.rstrip("/").split("/"))
            if not is_within(destination.resolve(), stage.resolve()):
                raise ValueError("Vosk archive member escapes staging.")
            if member.is_dir():
                destination.mkdir(parents=True, exist_ok=True)
            else:
                destination.parent.mkdir(parents=True, exist_ok=True)
                with archive.open(member) as source, destination.open("xb") as output:
                    shutil.copyfileobj(source, output, length=1024 * 1024)
        model = stage / VOSK_SMALL_EN_MODEL
        if not model.is_dir() or not any(model.iterdir()):
            raise ValueError("Vosk archive does not contain the expected model.")
        model.rename(root / VOSK_SMALL_EN_MODEL)


def first_existing_vosk_archive(model_root: Path) -> Path | None:
    repo_root = Path(__file__).resolve().parents[3]
    candidates = [
        model_root / f"{VOSK_SMALL_EN_MODEL}.zip",
        repo_root / f"{VOSK_SMALL_EN_MODEL}.zip",
        repo_root / ".tmp-vosk.zip",
        Path.cwd() / f"{VOSK_SMALL_EN_MODEL}.zip",
        Path.cwd() / ".tmp-vosk.zip",
    ]
    for candidate in candidates:
        try:
            if candidate.is_file():
                return candidate.resolve()
        except OSError:
            continue
    return None


def download_file(url: str, target: Path, *, approved: bool = False) -> None:
    EgressClient().download(
        url,
        target,
        approved=approved,
        purpose="Vosk acoustic model setup",
        timeout_seconds=600,
        max_total_bytes=300 * MIB,
        resume=False,
    )
    with target.open("rb") as handle:
        signature = handle.read(4)
    if signature != b"PK\x03\x04":
        target.unlink(missing_ok=True)
        raise ValueError("Downloaded payload was not a ZIP archive.")


def local_translate(text: str, *, target_language: str) -> str:
    phrasebook = {
        "es": {"hello": "hola", "thanks": "gracias", "meeting": "reunion"},
        "fr": {"hello": "bonjour", "thanks": "merci", "meeting": "reunion"},
        "ur": {"hello": "salam", "thanks": "shukriya", "meeting": "meeting"},
    }
    mapping = phrasebook.get(target_language.lower())
    if not mapping:
        return text
    words = text.split()
    translated = [mapping.get(word.lower().strip(".,!?"), word) for word in words]
    return " ".join(translated)


def synthesize_tone_wav(text: str, *, sample_rate: int = 8000) -> bytes:
    """Create a tiny deterministic local WAV cue for text.

    This dependency-free offline synthesizer gives the voice runtime a real
    local audio artifact to pass through storage, audit, playback, and sync paths.
    """

    frames = bytearray()
    cleaned = text.strip() or "OpenAgent"
    amplitude = 8000
    for char in cleaned[:240]:
        if char.isspace():
            frames.extend(struct.pack("<h", 0) * int(sample_rate * 0.035))
            continue
        frequency = 360 + (ord(char.lower()) % 32) * 18
        duration = 0.045
        samples = int(sample_rate * duration)
        for index in range(samples):
            envelope = 1.0 - (index / samples) * 0.35
            value = int(
                amplitude
                * envelope
                * math.sin(2 * math.pi * frequency * index / sample_rate)
            )
            frames.extend(struct.pack("<h", value))
        frames.extend(struct.pack("<h", 0) * int(sample_rate * 0.01))
    import io

    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(sample_rate)
        wav.writeframes(bytes(frames))
    return buffer.getvalue()


def decode_audio_base64(value: str) -> bytes:
    try:
        return base64.b64decode(value.encode("ascii"), validate=True)
    except Exception as exc:
        raise ValueError(f"Invalid audio base64: {exc}") from exc


def analyze_wav_audio(audio_data: bytes) -> dict[str, Any]:
    profile: dict[str, Any] = {"format": "binary", "size_bytes": len(audio_data)}
    if audio_data.startswith(b"\x1a\x45\xdf\xa3"):
        profile.update(
            {
                "format": "webm",
                "container": "matroska/webm",
                "duration_seconds": 0,
                "browser_recording": True,
            }
        )
        return profile
    if audio_data.startswith(b"OggS"):
        profile.update(
            {
                "format": "ogg",
                "container": "ogg",
                "duration_seconds": 0,
                "browser_recording": True,
            }
        )
        return profile
    if len(audio_data) > 12 and audio_data[4:8] == b"ftyp":
        profile.update(
            {
                "format": "mp4",
                "container": "iso-bmff",
                "duration_seconds": 0,
                "browser_recording": True,
            }
        )
        return profile
    try:
        with wave.open(io.BytesIO(audio_data), "rb") as wav:
            frame_count = wav.getnframes()
            sample_rate = wav.getframerate()
            channels = wav.getnchannels()
            width = wav.getsampwidth()
            raw = wav.readframes(min(frame_count, sample_rate * 5))
        values = []
        if width == 2:
            values = [sample[0] for sample in struct.iter_unpack("<h", raw)]
        energy = (
            sum(abs(value) for value in values) / max(1, len(values)) if values else 0
        )
        peak = max((abs(value) for value in values), default=0)
        clipped = sum(1 for value in values if abs(value) >= 32700)
        rms = (
            math.sqrt(sum(value * value for value in values) / max(1, len(values)))
            if values
            else 0
        )
        profile.update(
            {
                "format": "wav",
                "sample_rate": sample_rate,
                "channels": channels,
                "sample_width": width,
                "frames": frame_count,
                "duration_seconds": round(frame_count / sample_rate, 3)
                if sample_rate
                else 0,
                "average_energy": round(energy, 3),
                "rms": round(rms, 3),
                "peak": peak,
                "clipped_percent": round((clipped / max(1, len(values))) * 100, 4),
                "silence_likely": bool(peak < 120 or energy < 25),
            }
        )
    except Exception:
        profile["format"] = "binary-audio"
        profile["duration_seconds"] = 0
    return profile


def local_audio_capture_notice(profile: dict[str, Any], content_hash: str) -> str:
    if profile.get("format") == "wav":
        return (
            "Audio was captured locally, but no local speech-to-text engine returned text. "
            f"Duration {profile.get('duration_seconds', 0)}s, "
            f"sample rate {profile.get('sample_rate', 0)} Hz, "
            f"fingerprint {content_hash[:12]}."
        )
    if profile.get("browser_recording"):
        return (
            "Browser microphone recording was captured locally, but no local speech-to-text engine returned text. "
            f"Container {profile.get('format')}, "
            f"size {profile.get('size_bytes', 0)} bytes, "
            f"fingerprint {content_hash[:12]}."
        )
    return f"Audio was captured locally, but no local speech-to-text engine returned text. Fingerprint {content_hash[:12]}."


def local_stt_engines() -> list[dict[str, Any]]:
    from .transcription import whisper_cpp_configuration

    configuration = whisper_cpp_configuration()
    ffmpeg_path = shutil.which("ffmpeg")
    engines = [
        {
            "id": "whisper-cpp",
            "name": "whisper.cpp",
            "available": bool(configuration.get("admitted")),
            "enabled": bool(configuration.get("admitted")),
            "configured": bool(
                os.environ.get("OPENAGENT_WHISPER_CPP_EXE", "").strip()
                or os.environ.get("OPENAGENT_WHISPER_CPP_MODEL", "").strip()
            ),
            "model": str(configuration.get("model", "")),
            "quality": "high",
            "reason": str(configuration.get("reason", "")),
            "privacy_boundary": "Runs a short-lived CPU whisper.cpp process with NVMe-admitted model storage and mmap; model pages are released when the process exits.",
        }
    ]
    vosk_model = os.environ.get("OPENAGENT_VOSK_MODEL", "").strip()
    vosk_available = bool(vosk_model and module_available("vosk"))
    vosk_reason = "Vosk partial streaming requires a configured model on local NVMe and the Vosk runtime."
    if vosk_available:
        try:
            from ...adaptive_engine.residency.nvme_storage import require_nvme_path

            vosk_model = str(require_nvme_path(vosk_model)["path"])
            vosk_reason = ""
        except (OSError, RuntimeError, TypeError, ValueError) as exc:
            vosk_available = False
            vosk_reason = f"Vosk partial streaming is disabled: model storage is not admitted on NVMe ({exc})."
    engines.append(
        {
            "id": "vosk-partial",
            "name": "Vosk partial streaming",
            "available": vosk_available,
            "enabled": vosk_available,
            "configured": bool(os.environ.get("OPENAGENT_VOSK_MODEL", "").strip()),
            "model": vosk_model,
            "partial_only": True,
            "reason": vosk_reason,
            "privacy_boundary": "The model is admitted only from local NVMe and stays loaded only while one or more partial streams are active.",
        }
    )
    engines.append(
        {
            "id": "ffmpeg",
            "name": "FFmpeg audio converter",
            "available": bool(ffmpeg_path),
            "enabled": bool(ffmpeg_path),
            "configured": bool(ffmpeg_path),
            "quality": "converter",
            "path": ffmpeg_path or "",
            "reason": ""
            if ffmpeg_path
            else "Install ffmpeg to convert WebM/Ogg/MP4 recordings before local STT.",
            "privacy_boundary": "Runs local ffmpeg only for audio format conversion.",
        }
    )
    return engines


def transcribe_with_local_engine(
    audio_data: bytes,
    *,
    filename: str,
    language: str = "en",
    preferred_engine: str = "",
    allow_fallback: bool = False,
) -> dict[str, Any]:
    from .transcription import transcribe_whisper_cpp_file, validate_language

    language = validate_language(language)
    suffix = Path(filename).suffix.lower() or ".bin"
    engines = local_stt_engines()
    preferred_engine = preferred_engine.strip()
    if preferred_engine and preferred_engine != "whisper-cpp":
        return {
            "status": "unavailable",
            "engine": "none",
            "transcript": "",
            "message": f"Speech engine {preferred_engine!r} is disabled. Configure the NVMe-admitted whisper.cpp CPU engine.",
            "engines": engines,
            "confidence": "none",
        }
    warnings: list[str] = []
    if allow_fallback:
        warnings.append(
            "Fallback speech engines are disabled; only NVMe-admitted whisper.cpp is used."
        )
    profile = analyze_wav_audio(audio_data)
    with tempfile.TemporaryDirectory(prefix="openagent-stt-") as tmp:
        audio_path = Path(tmp) / f"input{suffix}"
        audio_path.write_bytes(audio_data)
        prepared = prepare_audio_for_stt(audio_path, profile=profile, workdir=Path(tmp))
        warnings.extend(prepared.get("warnings", []))
        prepared_profile = prepared.get("profile", {})
        if prepared.get("silence_likely"):
            return {
                "status": "low_audio",
                "engine": "none",
                "transcript": "",
                "message": "Audio was too quiet or too short for reliable transcription. Move closer to the microphone and record again.",
                "confidence": "none",
                "warnings": warnings,
                "prepared_audio_profile": prepared_profile,
                "engines": engines,
            }
        input_path = choose_stt_input_path(prepared=prepared)
        if input_path is None:
            return {
                "status": "unavailable",
                "engine": "none",
                "transcript": "",
                "message": "The configured whisper.cpp engine requires a valid WAV input; install local ffmpeg to convert this recording.",
                "engines": engines,
                "warnings": warnings,
                "prepared_audio_profile": prepared_profile,
                "confidence": "none",
            }
        result = transcribe_whisper_cpp_file(input_path, language=language)
        result["transcript"] = clean_transcript_text(str(result.get("transcript", "")))
        if result.get("status") == "transcribed" and result["transcript"]:
            scored = score_stt_result(result, prepared_profile)
            return {
                **result,
                **scored,
                "engines": engines,
                "warnings": warnings + list(scored.get("warnings", [])),
                "prepared_audio_profile": prepared_profile,
                "attempts": [
                    {
                        "engine": "whisper-cpp",
                        "confidence": scored["confidence"],
                        "score": scored["score"],
                    }
                ],
            }
        return {
            **result,
            "engines": engines,
            "warnings": warnings,
            "prepared_audio_profile": prepared_profile,
            "confidence": "none",
        }


def prepare_audio_for_stt(
    audio_path: Path, *, profile: dict[str, Any], workdir: Path
) -> dict[str, Any]:
    warnings: list[str] = []
    if profile.get("format") == "wav":
        try:
            samples, sample_rate = read_wav_as_mono_float(audio_path)
        except Exception as exc:
            return {
                "path": audio_path,
                "profile": profile,
                "warnings": [f"Could not normalize WAV audio: {exc}"],
                "silence_likely": False,
            }
        prepared_samples, prep_warnings = normalize_voice_samples(samples, sample_rate)
        warnings.extend(prep_warnings)
        if sample_rate != 16000:
            prepared_samples = resample_linear(prepared_samples, sample_rate, 16000)
            sample_rate = 16000
            warnings.append("Audio was resampled to 16 kHz mono PCM for local STT.")
        prepared_path = workdir / "prepared.wav"
        write_mono_wav(prepared_path, prepared_samples, sample_rate)
        prepared_bytes = prepared_path.read_bytes()
        prepared_profile = analyze_wav_audio(prepared_bytes)
        return {
            "path": prepared_path,
            "profile": prepared_profile,
            "warnings": warnings,
            "silence_likely": bool(
                prepared_profile.get("duration_seconds", 0) < 0.25
                or prepared_profile.get("silence_likely")
            ),
        }

    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        return {
            "path": audio_path,
            "profile": profile,
            "warnings": warnings
            + [
                "Input is not WAV and ffmpeg is not installed, so some local STT engines cannot read it."
            ],
            "silence_likely": False,
        }
    prepared_path = workdir / "prepared.wav"
    command = [
        ffmpeg,
        "-hide_banner",
        "-loglevel",
        "error",
        "-y",
        "-i",
        str(audio_path),
        "-ac",
        "1",
        "-ar",
        "16000",
        "-c:a",
        "pcm_s16le",
        str(prepared_path),
    ]
    try:
        completed = run_process(
            command,
            cwd=workdir,
            policy=ProcessPolicy(
                timeout_seconds=90,
                max_output_bytes=32_000,
                allowed_cwd_roots=(workdir,),
                allowed_executables=(ffmpeg,),
            ),
        )
    except Exception as exc:
        return {
            "path": audio_path,
            "profile": profile,
            "warnings": warnings + [f"Local ffmpeg conversion failed: {exc}"],
            "silence_likely": False,
        }
    if completed.returncode != 0 or not prepared_path.exists():
        return {
            "path": audio_path,
            "profile": profile,
            "warnings": warnings
            + [completed.stderr.strip() or "Local ffmpeg conversion failed."],
            "silence_likely": False,
        }
    prepared_profile = analyze_wav_audio(prepared_path.read_bytes())
    return {
        "path": prepared_path,
        "profile": prepared_profile,
        "warnings": warnings
        + ["Audio was converted to 16 kHz mono WAV before local STT."],
        "silence_likely": bool(
            prepared_profile.get("duration_seconds", 0) < 0.25
            or prepared_profile.get("silence_likely")
        ),
    }


def choose_stt_input_path(*, prepared: dict[str, Any]) -> Path | None:
    prepared_path = prepared.get("path")
    prepared_is_wav = (
        isinstance(prepared_path, Path)
        and prepared_path.suffix.lower() == ".wav"
        and prepared_path.exists()
    )
    return prepared_path if prepared_is_wav else None


def read_wav_as_mono_float(path: Path) -> tuple[list[float], int]:
    with wave.open(str(path), "rb") as wav:
        sample_rate = wav.getframerate()
        channels = max(1, wav.getnchannels())
        width = wav.getsampwidth()
        raw = wav.readframes(wav.getnframes())
    if width not in {1, 2, 4}:
        raise ValueError(f"Unsupported WAV sample width {width}.")
    samples: list[float] = []
    frame: list[float] = []
    if width == 1:
        values = ((byte - 128) / 128.0 for byte in raw)
    elif width == 2:
        values = (value[0] / 32768.0 for value in struct.iter_unpack("<h", raw))
    else:
        values = (value[0] / 2147483648.0 for value in struct.iter_unpack("<i", raw))
    for value in values:
        frame.append(float(value))
        if len(frame) == channels:
            samples.append(sum(frame) / channels)
            frame = []
    return samples, sample_rate


def normalize_voice_samples(
    samples: list[float], sample_rate: int
) -> tuple[list[float], list[str]]:
    warnings: list[str] = []
    if not samples:
        return [], ["No audio samples were present in the WAV file."]
    peak = max(abs(sample) for sample in samples)
    rms = math.sqrt(sum(sample * sample for sample in samples) / len(samples))
    if peak < 0.004 or rms < 0.001:
        return samples, ["Audio level is extremely low; transcription may be wrong."]

    threshold = max(0.006, min(0.04, peak * 0.025), rms * 0.55)
    first = 0
    while first < len(samples) and abs(samples[first]) < threshold:
        first += 1
    last = len(samples) - 1
    while last > first and abs(samples[last]) < threshold:
        last -= 1
    pad = int(sample_rate * 0.18)
    if first > 0 or last < len(samples) - 1:
        start = max(0, first - pad)
        end = min(len(samples), last + pad)
        samples = samples[start:end]
        warnings.append("Leading/trailing silence was trimmed before transcription.")

    peak = max((abs(sample) for sample in samples), default=0.0)
    if peak > 0:
        gain = min(8.0, 0.88 / peak)
        if gain > 1.15:
            warnings.append("Audio gain was normalized before transcription.")
        samples = [max(-0.98, min(0.98, sample * gain)) for sample in samples]

    fade = min(int(sample_rate * 0.006), len(samples) // 2)
    if fade > 0:
        for index in range(fade):
            factor = index / fade
            samples[index] *= factor
            samples[-index - 1] *= factor
    return samples, warnings


def resample_linear(
    samples: list[float], source_rate: int, target_rate: int
) -> list[float]:
    if not samples or source_rate == target_rate:
        return samples
    target_count = max(1, int(len(samples) * target_rate / source_rate))
    ratio = source_rate / target_rate
    output: list[float] = []
    last_index = len(samples) - 1
    for index in range(target_count):
        source_pos = index * ratio
        left = min(int(source_pos), last_index)
        right = min(left + 1, last_index)
        fraction = source_pos - left
        output.append(samples[left] * (1.0 - fraction) + samples[right] * fraction)
    return output


def write_mono_wav(path: Path, samples: list[float], sample_rate: int) -> None:
    frames = bytearray()
    for sample in samples:
        clamped = max(-1.0, min(1.0, sample))
        frames.extend(struct.pack("<h", int(clamped * 32767)))
    with wave.open(str(path), "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(sample_rate)
        wav.writeframes(bytes(frames))


def clean_transcript_text(text: str) -> str:
    cleaned = " ".join(str(text or "").replace("\r", " ").replace("\n", " ").split())
    cleaned = cleaned.strip(" \t\n\r\"'")
    if not cleaned:
        return ""
    repeated = []
    last = ""
    repeats = 0
    for word in cleaned.split():
        key = word.lower().strip(".,!?")
        if key == last:
            repeats += 1
            if repeats > 2:
                continue
        else:
            repeats = 0
        repeated.append(word)
        last = key
    cleaned = " ".join(repeated)
    if cleaned and cleaned[-1] not in ".?!":
        cleaned += "."
    return cleaned[0].upper() + cleaned[1:] if cleaned else cleaned


def score_stt_result(
    result: dict[str, Any], audio_profile: dict[str, Any]
) -> dict[str, Any]:
    transcript = str(result.get("transcript", "")).strip()
    words = [word for word in transcript.split() if word.strip(".,!?")]
    engine = str(result.get("engine", ""))
    engine_weight = 0.94 if engine == "whisper-cpp" else 0.0
    duration = float(audio_profile.get("duration_seconds", 0) or 0)
    score = engine_weight * 100
    if len(words) < 2 and duration > 1.0:
        score -= 25
    if len(words) > 2:
        score += min(10, len(words) * 0.5)
    if audio_profile.get("clipped_percent", 0) > 1:
        score -= 10
    if audio_profile.get("silence_likely"):
        score -= 20
    lower = transcript.lower()
    suspicious = {"thank you for watching", "subscribe", "music", "applause"}
    warnings = []
    if any(phrase in lower for phrase in suspicious):
        score -= 20
        warnings.append(
            "Transcript contains common hallucination/filler text; verify before sending."
        )
    confidence = "high" if score >= 82 else "medium" if score >= 62 else "low"
    return {"score": round(score, 3), "confidence": confidence, "warnings": warnings}


def module_available(name: str) -> bool:
    try:
        __import__(name)
        return True
    except Exception:
        return False


def persona_row(row: Any) -> dict[str, Any]:
    return {
        "id": row["id"],
        "project": row["project"],
        "name": row["name"],
        "language": row["language"],
        "style": row["style"],
        "voiceprint_asset_id": row["voiceprint_asset_id"],
        "owner": row["owner"] if "owner" in row.keys() else "local",
        "metadata": json.loads(row["metadata_json"]),
        "created_at": row["created_at"],
        "updated_at": row["updated_at"],
    }


def session_row(row: Any) -> dict[str, Any]:
    return {
        "id": row["id"],
        "project": row["project"],
        "mode": row["mode"],
        "persona_id": row["persona_id"],
        "language": row["language"],
        "wake_word": row["wake_word"],
        "always_listening": bool(row["always_listening"]),
        "status": row["status"],
        "metadata": json.loads(row["metadata_json"]),
        "created_at": row["created_at"],
        "updated_at": row["updated_at"],
    }


def turn_row(row: Any) -> dict[str, Any]:
    return {
        "id": row["id"],
        "session_id": row["session_id"],
        "project": row["project"],
        "speaker": row["speaker"],
        "role": row["role"],
        "text": row["text"],
        "audio_asset_id": row["audio_asset_id"],
        "is_final": bool(row["is_final"]),
        "metadata": json.loads(row["metadata_json"]),
        "created_at": row["created_at"],
    }
