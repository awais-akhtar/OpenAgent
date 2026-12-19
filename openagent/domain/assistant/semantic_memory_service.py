"""G25: Semantic memory - conversation history, context persistence, session recovery."""

from __future__ import annotations

import copy
from functools import wraps
import json
import logging
import threading
import time
from pathlib import Path
from typing import Any
from uuid import uuid4

from openagent.config import default_home
from openagent.infrastructure.util.files import atomic_write_json

logger = logging.getLogger(__name__)

MAX_MESSAGES_PER_SESSION = 2000
MAX_SESSIONS = 500


def _synchronized(method):
    """Keep ownership checks and access in the same critical section."""

    @wraps(method)
    def wrapped(self, *args, **kwargs):
        with self._lock:
            return copy.deepcopy(method(self, *args, **kwargs))

    return wrapped


class SemanticMemoryService:
    """Long-term semantic memory and session management."""

    def __init__(self, state_dir: str | Path | None = None):
        self.sessions = {}
        self.conversation_history = {}
        self.context_memories = {}
        self.session_metadata: dict[str, dict[str, Any]] = {}
        # Without a directory from the caller the state file used to land in
        # whatever directory the process happened to start in, which put it in
        # the repository when the server was run from a checkout.
        base = Path(state_dir) if state_dir is not None else default_home()
        base.mkdir(parents=True, exist_ok=True)
        self.state_file = base / "semantic_memory_state.json"
        # Request threads mutate the dictionaries that _save_state serialises;
        # one re-entrant lock keeps a save from seeing a half-applied change
        # and keeps two saves from writing the same temporary file at once.
        self._lock = threading.RLock()
        self._state_unreadable = False
        self._load_state()

    @_synchronized
    def create_session(
        self, project: str = "default", owner: str = "default"
    ) -> dict[str, Any]:
        """Create new memory session."""
        session_id = str(uuid4())
        with self._lock:
            self.sessions[session_id] = {
                "id": session_id,
                "created_at": time.time(),
                "last_access": time.time(),
                "messages": [],
                "context_embedding": None,
                "project": project,
                "owner": owner,
            }
            self.session_metadata[session_id] = {"project": project, "owner": owner}
            # Bounded: drop the least recently used sessions beyond the cap.
            evicted = {}
            overflow = len(self.sessions) - MAX_SESSIONS
            if overflow > 0:
                oldest = sorted(
                    (sid for sid in self.sessions if sid != session_id),
                    key=lambda sid: float(self.sessions[sid].get("last_access") or 0),
                )[:overflow]
                for sid in oldest:
                    evicted[sid] = (
                        self.sessions.get(sid),
                        self.session_metadata.get(sid),
                        self.context_memories.pop(sid, None),
                        self.conversation_history.pop(sid, None),
                    )
                    self.sessions.pop(sid, None)
                    self.session_metadata.pop(sid, None)
            # Saved here too: a session created and not yet written to was lost on
            # restart, so the first message to it came back "Session not found".
            try:
                self._save_state()
            except Exception:
                self.sessions.pop(session_id, None)
                self.session_metadata.pop(session_id, None)
                for sid, (session, metadata, context, history) in evicted.items():
                    self.sessions[sid] = session
                    if metadata is not None:
                        self.session_metadata[sid] = metadata
                    if context is not None:
                        self.context_memories[sid] = context
                    if history is not None:
                        self.conversation_history[sid] = history
                raise
        logger.info(
            f"Created memory session: {session_id} (project={project}, owner={owner})"
        )
        return {
            "session_id": session_id,
            "created_at": self.sessions[session_id]["created_at"],
            "project": project,
            "owner": owner,
        }

    @_synchronized
    def store_message(
        self,
        session_id: str,
        role: str,
        content: str,
        embedding: list[float] | None = None,
        project: str = "default",
        owner: str = "default",
    ) -> dict[str, Any]:
        """Store message in conversation history."""
        if session_id not in self.sessions:
            return {"error": "Session not found"}

        meta = self.session_metadata.get(session_id, {})
        if meta.get("project") != project or meta.get("owner") != owner:
            return {"error": "Session does not belong to this project/owner"}

        with self._lock:
            previous_messages = list(self.sessions[session_id]["messages"])
            previous_access = self.sessions[session_id].get(
                "last_access", self.sessions[session_id].get("created_at", 0)
            )
            self.sessions[session_id]["messages"].append(
                {
                    "role": role,
                    "content": content,
                    "embedding": copy.deepcopy(embedding),
                    "timestamp": time.time(),
                    "project": project,
                    "owner": owner,
                }
            )
            self.sessions[session_id]["last_access"] = time.time()
            messages = self.sessions[session_id]["messages"]
            if len(messages) > MAX_MESSAGES_PER_SESSION:
                del messages[: len(messages) - MAX_MESSAGES_PER_SESSION]

            try:
                self._save_state()
            except Exception:
                self.sessions[session_id]["messages"] = previous_messages
                self.sessions[session_id]["last_access"] = previous_access
                raise
            return {
                "stored": True,
                "message_count": len(self.sessions[session_id]["messages"]),
            }

    @_synchronized
    def get_conversation_history(
        self,
        session_id: str,
        limit: int = 10,
        project: str = "default",
        owner: str = "default",
    ) -> dict[str, Any]:
        """Get conversation history for session."""
        if session_id not in self.sessions:
            return {"error": "Session not found"}

        meta = self.session_metadata.get(session_id, {})
        if meta.get("project") != project or meta.get("owner") != owner:
            return {"error": "Session does not belong to this project/owner"}

        safe_limit = max(0, min(int(limit), 500))
        all_messages = self.sessions[session_id]["messages"]
        messages = all_messages[-safe_limit:] if safe_limit else []
        return {
            "session_id": session_id,
            "messages": messages,
            "total_messages": len(self.sessions[session_id]["messages"]),
            "project": project,
            "owner": owner,
        }

    @_synchronized
    def search_history(
        self,
        session_id: str,
        query: str,
        project: str = "default",
        owner: str = "default",
    ) -> dict[str, Any]:
        """Search conversation history."""
        if not self._owns_session(session_id, project=project, owner=owner):
            return {"error": "Session not found or not owned by this project/owner"}

        messages = self.sessions[session_id]["messages"]
        results = [m for m in messages if query.lower() in m["content"].lower()]

        return {
            "query": query,
            "results": results[:5],
            "total_found": len(results),
        }

    @_synchronized
    def store_context(
        self,
        session_id: str,
        key: str,
        value: Any,
        project: str = "default",
        owner: str = "default",
    ) -> dict[str, Any]:
        """Store context memory."""
        if not self._owns_session(session_id, project=project, owner=owner):
            return {"error": "Session not found or not owned by this project/owner"}
        try:
            json.dumps(value)
        except (TypeError, ValueError):
            return {"error": "Context value must be JSON serializable"}
        with self._lock:
            previous = (
                dict(self.context_memories[session_id])
                if session_id in self.context_memories
                else None
            )
            if session_id not in self.context_memories:
                self.context_memories[session_id] = {}

            self.context_memories[session_id][key] = {
                "value": copy.deepcopy(value),
                "stored_at": time.time(),
            }
            try:
                self._save_state()
            except Exception:
                if previous is None:
                    self.context_memories.pop(session_id, None)
                else:
                    self.context_memories[session_id] = previous
                raise

        return {"stored": True, "key": key}

    @_synchronized
    def retrieve_context(
        self,
        session_id: str,
        key: str,
        project: str = "default",
        owner: str = "default",
    ) -> Any:
        """Retrieve context memory."""
        if not self._owns_session(session_id, project=project, owner=owner):
            return None
        if (
            session_id in self.context_memories
            and key in self.context_memories[session_id]
        ):
            return self.context_memories[session_id][key]["value"]
        return None

    @_synchronized
    def get_session_context(
        self,
        session_id: str,
        project: str = "default",
        owner: str = "default",
    ) -> dict[str, Any]:
        """Get all context for session."""
        if not self._owns_session(session_id, project=project, owner=owner):
            return {"error": "Session not found or not owned by this project/owner"}
        context = self.context_memories.get(session_id, {})
        return {
            "session_id": session_id,
            "context": {k: v["value"] for k, v in context.items()},
            "context_size": len(context),
        }

    @_synchronized
    def recover_session(
        self,
        session_id: str,
        project: str = "default",
        owner: str = "default",
    ) -> dict[str, Any]:
        """Recover session from persistence."""
        if not self._owns_session(session_id, project=project, owner=owner):
            return {"error": "Session not found or not recoverable"}

        session = self.sessions[session_id]
        return {
            "session_id": session_id,
            "recovered": True,
            "message_count": len(session["messages"]),
            "context_memory_size": len(self.context_memories.get(session_id, {})),
        }

    @_synchronized
    def get_memory_analytics(
        self,
        session_id: str,
        project: str = "default",
        owner: str = "default",
    ) -> dict[str, Any]:
        """Get memory analytics for session."""
        if not self._owns_session(session_id, project=project, owner=owner):
            return {"error": "Session not found"}

        session = self.sessions[session_id]
        messages = session["messages"]

        return {
            "session_id": session_id,
            "total_messages": len(messages),
            "user_messages": len([m for m in messages if m["role"] == "user"]),
            "assistant_messages": len(
                [m for m in messages if m["role"] == "assistant"]
            ),
            "session_duration": time.time() - session["created_at"],
            "context_items": len(self.context_memories.get(session_id, {})),
        }

    def _owns_session(self, session_id: str, *, project: str, owner: str) -> bool:
        if session_id not in self.sessions:
            return False
        metadata = self.session_metadata.get(session_id, {})
        return metadata.get("project") == project and metadata.get("owner") == owner

    @_synchronized
    def list_sessions(
        self, project: str = "default", owner: str = "default"
    ) -> list[dict[str, Any]]:
        """List all sessions."""
        return [
            {
                "id": s["id"],
                "created_at": s["created_at"],
                "messages": len(s["messages"]),
                "last_access": s["last_access"],
                "project": s.get("project"),
                "owner": s.get("owner"),
            }
            for s in self.sessions.values()
            if s.get("project") == project and s.get("owner") == owner
        ]

    def _save_state(self) -> None:
        """Persist memory state.

        The sessions, their messages and their context memories are written in
        full. An earlier version saved only counts, so a restart reported a
        number of sessions it could no longer serve: every session id came back
        as "Session not found".
        """
        if self._state_unreadable:
            raise RuntimeError(
                "Memory state could not be loaded; preserve and recover the existing file before writing."
            )
        state = {
            "version": 2,
            "sessions": self.sessions,
            "context_memories": self.context_memories,
        }
        # Written beside the real file and moved into place, so a crash during
        # the write cannot leave a truncated file that the next start refuses.
        try:
            atomic_write_json(self.state_file, state)
        except (OSError, TypeError, ValueError) as error:
            logger.warning("Failed to persist memory state: %s", type(error).__name__)
            raise RuntimeError("Memory state could not be saved.") from error

    def _load_state(self) -> None:
        """Restore the sessions and context memories of an earlier run."""
        if not self.state_file.exists():
            return
        try:
            with open(self.state_file, encoding="utf-8") as handle:
                state = json.load(handle)
        except json.JSONDecodeError as error:
            # Preserve the damaged file before allowing a new state to be saved.
            backup = self.state_file.with_name(
                f"{self.state_file.name}.corrupt.{uuid4().hex}"
            )
            try:
                self.state_file.replace(backup)
            except OSError:
                self._state_unreadable = True
            logger.warning("Invalid memory state preserved: %s", type(error).__name__)
            return
        except (OSError, ValueError) as error:
            self._state_unreadable = True
            logger.warning("Failed to load memory state: %s", type(error).__name__)
            return
        if not isinstance(state, dict) or state.get("version") != 2:
            # A state file from the counts-only version holds nothing that can
            # be served, so it is dropped rather than half-restored.
            self._state_unreadable = True
            logger.info("Preserving memory state written by an earlier version")
            return
        sessions = state.get("sessions")
        valid_session_ids: set[str] = set()
        if isinstance(sessions, dict):
            for session_id, session in sessions.items():
                if not isinstance(session, dict) or not isinstance(
                    session.get("messages"), list
                ):
                    continue
                project = session.get("project")
                owner = session.get("owner")
                if (
                    not isinstance(project, str)
                    or not project.strip()
                    or not isinstance(owner, str)
                    or not owner.strip()
                ):
                    continue
                if any(
                    not isinstance(message, dict)
                    or not isinstance(message.get("role"), str)
                    or not isinstance(message.get("content"), str)
                    or not isinstance(message.get("timestamp"), (int, float))
                    for message in session["messages"]
                ):
                    continue
                session["messages"] = session["messages"][-MAX_MESSAGES_PER_SESSION:]
                session.setdefault("id", session_id)
                self.sessions[str(session_id)] = session
                self.session_metadata[str(session_id)] = {
                    "project": project,
                    "owner": owner,
                }
                valid_session_ids.add(str(session_id))
        # Apply the live session cap to recovered files too. Corrupted or
        # manually replaced files must not bypass resource bounds on restart.
        if len(self.sessions) > MAX_SESSIONS:
            retained = sorted(
                self.sessions,
                key=lambda sid: float(
                    self.sessions[sid].get("last_access")
                    or self.sessions[sid].get("created_at")
                    or 0
                ),
                reverse=True,
            )[:MAX_SESSIONS]
            retained_ids = set(retained)
            self.sessions = {sid: self.sessions[sid] for sid in retained}
            self.session_metadata = {
                sid: self.session_metadata[sid] for sid in retained
            }
            valid_session_ids = retained_ids
        contexts = state.get("context_memories")
        if isinstance(contexts, dict):
            for session_id, context in contexts.items():
                if str(session_id) in valid_session_ids and isinstance(context, dict):
                    self.context_memories[str(session_id)] = context
        logger.info("Loaded memory state: %d sessions", len(self.sessions))
