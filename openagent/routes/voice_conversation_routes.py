"""Routes for G05-G06: Full voice conversation."""

from __future__ import annotations
from dataclasses import dataclass
from http import HTTPStatus
from typing import Any, Callable
from urllib.parse import parse_qs

from ..domain.voice.conversation import VoiceConversationManager
from . import (
    JsonRouteResult,
    decode_audio_base64,
    decoded_path_identifier,
    first_query_value as _first,
)
from ._contracts import route_contract
from .voice_routes import MAX_AUDIO_BYTES

ROUTE_GROUP = "voice_conversation"
ROUTES = (
    ("POST", "/api/voice/conversations"),
    ("GET", "/api/voice/conversations"),
    ("GET", "/api/voice/conversations/{id}"),
    ("POST", "/api/voice/conversations/{id}/audio"),
    ("POST", "/api/voice/conversations/{id}/respond"),
    ("POST", "/api/voice/conversations/{id}/full-conversation"),
    ("POST", "/api/voice/conversations/{id}/close"),
    ("GET", "/api/voice/conversation-models"),
    ("GET", "/api/voice/conversation-voices"),
    ("POST", "/api/voice/conversation-models/{id}"),
    ("POST", "/api/voice/conversation-voices/{id}"),
)


def contract() -> dict[str, Any]:
    return route_contract(ROUTE_GROUP, ROUTES)


@dataclass(frozen=True)
class VoiceConversationRouteDependencies:
    manager: VoiceConversationManager
    read_json: Any
    query_owner: Callable[[dict[str, list[str]]], str]
    auth_scope_owner: Callable[[dict[str, object]], str]


def _conversation_status(error: str) -> HTTPStatus:
    """Pick the status a conversation refusal deserves.

    Every refusal used to be answered with 400, so a conversation belonging to
    another owner or project read as a malformed request rather than one the
    caller may not make, and an unknown id read the same way.
    """
    if "does not belong" in error:
        return HTTPStatus.FORBIDDEN
    if "not found" in error:
        return HTTPStatus.NOT_FOUND
    return HTTPStatus.BAD_REQUEST


def _owns_post_path(path: str) -> bool:
    if path == "/api/voice/conversations":
        return True
    for prefix in (
        "/api/voice/conversation-models/",
        "/api/voice/conversation-voices/",
    ):
        identifier = decoded_path_identifier(path, prefix)
        if identifier is not None:
            return bool(identifier.strip()) and "/" not in identifier
    for action in ("/audio", "/respond", "/full-conversation", "/close"):
        identifier = decoded_path_identifier(path, "/api/voice/conversations/", action)
        if identifier is not None:
            return bool(identifier.strip()) and "/" not in identifier
    return False


def handle_get(
    path: str, query: str, deps: VoiceConversationRouteDependencies
) -> JsonRouteResult | None:
    """Handle GET requests."""
    params = parse_qs(query)
    project = _first(params, "project") or "default"
    owner = deps.query_owner(params) or "local"

    if path == "/api/voice/conversations":
        return JsonRouteResult(
            {
                "conversations": deps.manager.list_conversations(
                    project=project, owner=owner
                )
            }
        )

    if path == "/api/voice/conversation-models":
        return JsonRouteResult(
            deps.manager.get_transcription_models(project=project, owner=owner)
        )

    if path == "/api/voice/conversation-voices":
        return JsonRouteResult(
            deps.manager.get_synthesis_voices(project=project, owner=owner)
        )

    if path.startswith("/api/voice/conversations/"):
        conv_id = (
            decoded_path_identifier(path, "/api/voice/conversations/") or ""
        ).strip("/")
        if not conv_id or "/" in conv_id:
            return None
        conv = deps.manager.get_conversation(conv_id, project=project, owner=owner)
        if not conv:
            return JsonRouteResult(
                {"error": f"Conversation {conv_id} not found"}, HTTPStatus.NOT_FOUND
            )
        return JsonRouteResult(conv)

    return None


def handle_post(
    path: str, deps: VoiceConversationRouteDependencies
) -> JsonRouteResult | None:
    """Handle POST requests."""
    if not _owns_post_path(path):
        return None

    payload = deps.read_json()
    project = str(payload.get("project", "")).strip() or "default"
    owner = deps.auth_scope_owner(payload)

    if path == "/api/voice/conversations":
        return JsonRouteResult(
            deps.manager.create_conversation(project=project, owner=owner),
            HTTPStatus.CREATED,
        )

    if path.startswith("/api/voice/conversation-models/"):
        model = (
            decoded_path_identifier(path, "/api/voice/conversation-models/") or ""
        ).strip()
        if not deps.manager.set_transcription_model(
            model, project=project, owner=owner
        ):
            return JsonRouteResult(
                {"error": f"Unknown transcription model: {model}"},
                HTTPStatus.BAD_REQUEST,
            )
        return JsonRouteResult({"model": model, "status": "selected"})

    if path.startswith("/api/voice/conversation-voices/"):
        voice = (
            decoded_path_identifier(path, "/api/voice/conversation-voices/") or ""
        ).strip()
        if not deps.manager.set_synthesis_voice(voice, project=project, owner=owner):
            return JsonRouteResult(
                {"error": f"Unknown synthesis voice: {voice}"}, HTTPStatus.BAD_REQUEST
            )
        return JsonRouteResult({"voice": voice, "status": "selected"})

    if path.startswith("/api/voice/conversations/") and path.endswith("/audio"):
        conv_id = (
            decoded_path_identifier(path, "/api/voice/conversations/", "/audio") or ""
        ).strip()
        audio_b64 = str(payload.get("audio", "")).strip()

        if not audio_b64:
            return JsonRouteResult({"error": "audio required"}, HTTPStatus.BAD_REQUEST)

        try:
            audio_bytes = decode_audio_base64(audio_b64, MAX_AUDIO_BYTES)
        except Exception as e:
            return JsonRouteResult(
                {"error": f"Invalid audio: {e}"}, HTTPStatus.BAD_REQUEST
            )

        result = deps.manager.process_audio_input(
            conv_id, audio_bytes, project=project, owner=owner
        )
        if "error" in result:
            return JsonRouteResult(result, _conversation_status(str(result["error"])))
        return JsonRouteResult(result)

    if path.startswith("/api/voice/conversations/") and path.endswith("/respond"):
        conv_id = (
            decoded_path_identifier(path, "/api/voice/conversations/", "/respond") or ""
        ).strip()
        response_text = str(payload.get("text", "")).strip()

        if not response_text:
            return JsonRouteResult({"error": "text required"}, HTTPStatus.BAD_REQUEST)

        result = deps.manager.generate_speech_response(
            conv_id, response_text, project=project, owner=owner
        )
        if "error" in result:
            return JsonRouteResult(result, _conversation_status(str(result["error"])))

        import base64

        audio_b64 = base64.b64encode(result.get("audio_bytes", b"")).decode()
        return JsonRouteResult(
            {
                "audio_base64": audio_b64,
                "duration_seconds": result.get("duration_seconds", 0),
            }
        )

    if path.startswith("/api/voice/conversations/") and path.endswith(
        "/full-conversation"
    ):
        conv_id = (
            decoded_path_identifier(
                path, "/api/voice/conversations/", "/full-conversation"
            )
            or ""
        ).strip()
        audio_b64 = str(payload.get("audio", "")).strip()
        response_text = str(payload.get("response_text", "")).strip()

        if not audio_b64 or not response_text:
            return JsonRouteResult(
                {"error": "audio and response_text required"}, HTTPStatus.BAD_REQUEST
            )

        try:
            audio_bytes = decode_audio_base64(audio_b64, MAX_AUDIO_BYTES)
        except Exception as e:
            return JsonRouteResult(
                {"error": f"Invalid audio: {e}"}, HTTPStatus.BAD_REQUEST
            )

        result = deps.manager.full_voice_conversation(
            conv_id, audio_bytes, response_text, project=project, owner=owner
        )
        if "error" in result:
            return JsonRouteResult(result, _conversation_status(str(result["error"])))

        import base64

        response_b64 = base64.b64encode(
            result.get("response_audio_bytes", b"")
        ).decode()
        return JsonRouteResult(
            {
                "user_transcription": result.get("user_transcription", ""),
                "user_confidence": result.get("user_confidence", 0),
                "assistant_response": result.get("assistant_response", ""),
                "response_audio_base64": response_b64,
                "response_duration": result.get("response_duration", 0),
            }
        )

    if path.startswith("/api/voice/conversations/") and path.endswith("/close"):
        conv_id = (
            decoded_path_identifier(path, "/api/voice/conversations/", "/close") or ""
        ).strip()
        if not deps.manager.close_conversation(conv_id, project=project, owner=owner):
            return JsonRouteResult(
                {"error": "Conversation not found"}, HTTPStatus.NOT_FOUND
            )
        return JsonRouteResult({"status": "closed", "conversation_id": conv_id})

    return None
