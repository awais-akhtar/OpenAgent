"""G05-G06: Full voice conversation orchestration."""

from __future__ import annotations
import json
import logging
import math
import threading
import time
from pathlib import Path
from typing import Any
from uuid import uuid4

from openagent.infrastructure.util.files import atomic_write_json

logger = logging.getLogger(__name__)


class VoiceConversation:
    """Single voice conversation session."""

    def __init__(
        self, conversation_id: str, project: str = "default", owner: str = "default"
    ):
        self.conversation_id = conversation_id
        self.created_at = time.time()
        self.messages: list[dict[str, Any]] = []
        self.status = "active"
        self.project = project
        self.owner = owner

    def to_dict(self) -> dict[str, Any]:
        return {
            "conversation_id": self.conversation_id,
            "created_at": self.created_at,
            "status": self.status,
            "message_count": len(self.messages),
            "messages": self.messages,
            "project": self.project,
            "owner": self.owner,
        }


class VoiceConversationManager:
    """Manage full voice conversations (listen→transcribe→process→respond→speak)."""

    def __init__(self, state_dir: Path | str | None = None):
        from .transcription import VoiceTranscriptionService
        from .synthesis import VoiceSynthesisService

        self.transcriber = VoiceTranscriptionService()
        self.synthesizer = VoiceSynthesisService()
        # Guards conversations/metadata/messages; never held across model calls.
        self._lock = threading.RLock()
        self.conversations: dict[str, VoiceConversation] = {}
        self.conversation_metadata: dict[str, dict[str, Any]] = {}
        self._voices: dict[tuple[str, str], str] = {}
        # A bare relative name would drop this file into whatever directory the
        # server was started from, so the caller supplies the data directory.
        self.state_file = (
            Path(state_dir) / "voice_conversations_state.json"
            if state_dir
            else Path("voice_conversations_state.json")
        )
        self._load_state()

    def _load_state(self) -> None:
        """Restore persisted conversations, keeping each one's project and owner."""
        if not self.state_file.exists():
            return
        try:
            data = json.loads(self.state_file.read_text(encoding="utf-8"))
        except (OSError, UnicodeError, json.JSONDecodeError) as exc:
            logger.error(f"Failed to load voice conversation state: {exc}")
            return
        records = data.get("conversations") if isinstance(data, dict) else None
        if not isinstance(records, dict):
            logger.error("Voice conversation state has no valid conversations map")
            return
        settings = data.get("voice_settings")
        for setting in settings if isinstance(settings, list) else ():
            if (
                isinstance(setting, dict)
                and isinstance(setting.get("project"), str)
                and isinstance(setting.get("owner"), str)
                and isinstance(setting.get("voice"), str)
            ):
                self._voices[(setting["project"], setting["owner"])] = setting["voice"]
        for conv_id, record in records.items():
            if not isinstance(conv_id, str) or not isinstance(record, dict):
                continue
            project = str(record.get("project", "default"))
            owner = str(record.get("owner", "default"))
            conv = VoiceConversation(conv_id, project, owner)
            messages = record.get("messages")
            conv.messages = (
                [item for item in messages if isinstance(item, dict)]
                if isinstance(messages, list)
                else []
            )
            conv.status = str(record.get("status", "active"))
            try:
                created_at = float(record.get("created_at", conv.created_at))
                if math.isfinite(created_at):
                    conv.created_at = created_at
            except (TypeError, ValueError):
                pass
            self.conversations[conv_id] = conv
            self.conversation_metadata[conv_id] = {"project": project, "owner": owner}

    def _save_state(self) -> None:
        """Persist conversations so they survive a restart."""
        with self._lock:
            state = {
                "conversations": {
                    cid: {**conv.to_dict(), "messages": list(conv.messages)}
                    for cid, conv in self.conversations.items()
                },
                "voice_settings": [
                    {"project": project, "owner": owner, "voice": voice}
                    for (project, owner), voice in self._voices.items()
                ],
            }
        try:
            self.state_file.parent.mkdir(parents=True, exist_ok=True)
            atomic_write_json(self.state_file, state, indent=2)
        except OSError as exc:
            logger.error(f"Failed to save voice conversation state: {exc}")

    def create_conversation(
        self, project: str = "default", owner: str = "default"
    ) -> dict[str, Any]:
        """Create new voice conversation."""
        conv_id = str(uuid4())
        conv = VoiceConversation(conv_id, project, owner)
        with self._lock:
            self.conversations[conv_id] = conv
            self.conversation_metadata[conv_id] = {"project": project, "owner": owner}
            self._save_state()
        logger.info(
            f"Created voice conversation: {conv_id} (project={project}, owner={owner})"
        )
        return {
            "conversation_id": conv_id,
            "status": "ready",
            "created_at": conv.created_at,
            "project": project,
            "owner": owner,
        }

    def _owned(
        self, conv_id: str, project: str, owner: str
    ) -> VoiceConversation | None:
        with self._lock:
            conv = self.conversations.get(conv_id)
            meta = self.conversation_metadata.get(conv_id, {})
            if (
                conv is None
                or meta.get("project") != project
                or meta.get("owner") != owner
            ):
                return None
            return conv

    def _refusal(self, conv_id: str, project: str, owner: str) -> dict[str, str] | None:
        """Why a conversation cannot take new input, or None when it can."""
        with self._lock:
            if conv_id not in self.conversations:
                return {"error": f"Conversation {conv_id} not found"}
            conv = self._owned(conv_id, project, owner)
            if conv is None:
                return {"error": "Conversation does not belong to this project/owner"}
            if conv.status == "closed":
                return {"error": "Conversation is closed"}
            return None

    def _append_message(
        self, conv_id: str, role: str, text: str, project: str, owner: str
    ) -> dict[str, str] | None:
        with self._lock:
            refusal = self._refusal(conv_id, project, owner)
            if refusal:
                return refusal
            conv = self._owned(conv_id, project, owner)
            assert conv is not None
            conv.messages.append({"role": role, "text": text, "timestamp": time.time()})
            self._save_state()
            return None

    def process_audio_input(
        self,
        conv_id: str,
        audio_data: bytes,
        project: str = "default",
        owner: str = "default",
    ) -> dict[str, Any]:
        """Process audio: transcribe to text."""
        refusal = self._refusal(conv_id, project, owner)
        if refusal:
            return refusal

        logger.info(
            f"Processing audio input for {conv_id} (project={project}, owner={owner})"
        )
        result = self.transcriber.transcribe_audio(audio_data)

        if "error" in result:
            return {"error": result["error"], "transcription": ""}

        text = result.get("transcription", result.get("text", ""))
        refusal = self._append_message(conv_id, "user", text, project, owner)
        if refusal:
            return refusal

        return {
            "transcription": text,
            "confidence": result.get("confidence", 0.8),
            "language": "en",
        }

    def generate_speech_response(
        self,
        conv_id: str,
        response_text: str,
        project: str = "default",
        owner: str = "default",
    ) -> dict[str, Any]:
        """Generate speech from text response."""
        refusal = self._refusal(conv_id, project, owner)
        if refusal:
            return refusal

        logger.info(
            f"Generating speech response for {conv_id} (project={project}, owner={owner})"
        )
        with self._lock:
            voice = self._voices.get((project, owner), self.synthesizer.voice)
        result = self.synthesizer.synthesize_text(response_text, voice=voice)

        if "error" in result:
            return {"error": result["error"], "audio_bytes": b""}

        audio_bytes = result.get("audio_bytes", b"")
        refusal = self._append_message(
            conv_id, "assistant", response_text, project, owner
        )
        if refusal:
            return refusal

        return {
            "audio_bytes": audio_bytes,
            "duration_seconds": result.get("duration_seconds", 0),
            "engine": result.get("engine", "unknown"),
        }

    def full_voice_conversation(
        self,
        conv_id: str,
        audio_input: bytes,
        response_text: str,
        project: str = "default",
        owner: str = "default",
    ) -> dict[str, Any]:
        """Complete full-duplex: listen + transcribe + respond + speak."""
        refusal = self._refusal(conv_id, project, owner)
        if refusal:
            return refusal

        logger.info(
            f"Full voice conversation for {conv_id} (project={project}, owner={owner})"
        )

        transcription = self.process_audio_input(conv_id, audio_input, project, owner)
        if "error" in transcription:
            return {"error": f"Transcription failed: {transcription['error']}"}

        synthesis = self.generate_speech_response(
            conv_id, response_text, project, owner
        )
        if "error" in synthesis:
            return {"error": f"Synthesis failed: {synthesis['error']}"}

        return {
            "user_transcription": transcription.get("transcription", ""),
            "user_confidence": transcription.get("confidence", 0),
            "assistant_response": response_text,
            "response_audio_bytes": synthesis.get("audio_bytes", b""),
            "response_duration": synthesis.get("duration_seconds", 0),
        }

    def get_conversation(
        self, conv_id: str, project: str = "default", owner: str = "default"
    ) -> dict[str, Any] | None:
        """Get conversation details."""
        with self._lock:
            conv = self._owned(conv_id, project, owner)
            if conv is None:
                return None
            return {**conv.to_dict(), "messages": list(conv.messages)}

    def list_conversations(
        self, project: str = "default", owner: str = "default"
    ) -> list[dict[str, Any]]:
        """List all conversations."""
        with self._lock:
            return [
                {**conv.to_dict(), "messages": list(conv.messages)}
                for conv_id, conv in self.conversations.items()
                if self.conversation_metadata.get(conv_id, {}).get("project") == project
                and self.conversation_metadata.get(conv_id, {}).get("owner") == owner
            ]

    def close_conversation(
        self, conv_id: str, project: str = "default", owner: str = "default"
    ) -> bool:
        """Close a conversation."""
        with self._lock:
            conv = self._owned(conv_id, project, owner)
            if conv is None:
                return False
            conv.status = "closed"
            self._save_state()
        logger.info(
            f"Closed conversation: {conv_id} (project={project}, owner={owner})"
        )
        return True

    def get_transcription_models(
        self, project: str = "default", owner: str = "default"
    ) -> dict[str, Any]:
        """List transcription models and which one is selected."""
        return {
            "models": self.transcriber.get_available_models(),
            "current": self.transcriber.model,
        }

    def get_synthesis_voices(
        self, project: str = "default", owner: str = "default"
    ) -> dict[str, Any]:
        """List synthesis voices and which one is selected."""
        # The service already reports both, unlike get_available_models().
        voices = self.synthesizer.get_available_voices()
        with self._lock:
            return {
                **voices,
                "current": self._voices.get((project, owner), self.synthesizer.voice),
            }

    def set_transcription_model(
        self, model: str, project: str = "default", owner: str = "default"
    ) -> bool:
        """Select a transcription model, returning False when it is unknown."""
        return self.transcriber.set_model(model)

    def set_synthesis_voice(
        self, voice: str, project: str = "default", owner: str = "default"
    ) -> bool:
        """Select a synthesis voice, returning False when it is unknown."""
        if voice not in self.synthesizer.get_available_voices()["voices"]:
            return False
        with self._lock:
            self._voices[(project, owner)] = voice
            self._save_state()
        return True
