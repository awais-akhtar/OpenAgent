"""Shared data models for OpenAgent."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
import base64
import secrets
from typing import Any
from uuid import uuid4

from openagent.infrastructure.util.hashing import sha256_json, sha256_hex


def utc_now() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def utc_timestamp() -> str:
    """Return a precise ISO-8601 UTC timestamp, including fractional seconds."""
    return datetime.now(timezone.utc).isoformat()


def utc_after(seconds: int) -> str:
    """Return a whole-second UTC timestamp offset from now."""
    return (
        datetime.now(timezone.utc).replace(microsecond=0) + timedelta(seconds=seconds)
    ).isoformat()


sha256 = sha256_hex


def stable_id(*parts: Any) -> str:
    """Return a deterministic identifier for the supplied values."""
    return sha256("::".join(str(part) for part in parts))[:32]


hash_json = sha256_json


def decode_base64url(value: str) -> bytes:
    """Decode a JWT-style base64url segment, including omitted padding."""
    padding = "=" * (-len(value) % 4)
    return base64.urlsafe_b64decode((value + padding).encode("ascii"))


def unique_id(*parts: str) -> str:
    """Return an identifier that is unique for each creation."""
    return stable_id(*parts, utc_now(), secrets.token_hex(8))


def without_vector(record: dict[str, Any]) -> dict[str, Any]:
    """Return a record without its internal vector payload."""
    return {key: value for key, value in record.items() if key != "vector"}


@dataclass(frozen=True)
class ContextEvent:
    title: str
    content: str
    type: str = "note"
    source: str = "manual"
    project: str = "default"
    metadata: dict[str, Any] = field(default_factory=dict)
    id: str = field(default_factory=lambda: uuid4().hex)
    created_at: str = field(default_factory=utc_now)

    def to_record(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "type": self.type,
            "source": self.source,
            "project": self.project,
            "title": self.title,
            "content": self.content,
            "metadata": self.metadata,
            "created_at": self.created_at,
        }


@dataclass(frozen=True)
class AgentResponse:
    agent: str
    goal: str
    response: str
    next_actions: list[str]
    confidence: float
    context_used: list[str]
    metadata: dict[str, Any] = field(default_factory=dict)
    created_at: str = field(default_factory=utc_now)

    def to_record(self) -> dict[str, Any]:
        return {
            "agent": self.agent,
            "goal": self.goal,
            "response": self.response,
            "next_actions": self.next_actions,
            "confidence": self.confidence,
            "context_used": self.context_used,
            "metadata": self.metadata,
            "created_at": self.created_at,
        }


@dataclass(frozen=True)
class ChatMessage:
    conversation_id: str
    role: str
    content: str
    provider: str = "local"
    model: str = "openagent-local"
    metadata: dict[str, Any] = field(default_factory=dict)
    id: str = field(default_factory=lambda: uuid4().hex)
    created_at: str = field(default_factory=utc_now)

    def to_record(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "conversation_id": self.conversation_id,
            "role": self.role,
            "content": self.content,
            "provider": self.provider,
            "model": self.model,
            "metadata": self.metadata,
            "created_at": self.created_at,
        }


@dataclass(frozen=True)
class AuditEvent:
    actor: str
    action: str
    resource: str
    project: str = "default"
    status: str = "allowed"
    metadata: dict[str, Any] = field(default_factory=dict)
    id: str = field(default_factory=lambda: uuid4().hex)
    created_at: str = field(default_factory=utc_now)

    def to_record(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "actor": self.actor,
            "action": self.action,
            "resource": self.resource,
            "project": self.project,
            "status": self.status,
            "metadata": self.metadata,
            "created_at": self.created_at,
        }
