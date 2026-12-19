"""Conversation branching, search, import, export, and replay."""

from __future__ import annotations

import json

from openagent.infrastructure.persistence.models import (
    AuditEvent,
    ChatMessage,
    stable_id,
    unique_id,
    utc_now,
)
from openagent.infrastructure.persistence.owner_space import account_project
from openagent.infrastructure.persistence.storage import OpenAgentStore
from openagent.infrastructure.util.files import atomic_write_json
from openagent.infrastructure.util.hashing import sha256_hex
from openagent.infrastructure.util.sql import like_escape


def _context_project(project: str, owner: str) -> str:
    """Partition ownerless context/audit tables while preserving legacy local rows."""
    normalized_owner = str(owner or "").strip()
    account_owner = "" if normalized_owner in {"", "local"} else normalized_owner
    return account_project(
        str(project or "default").strip() or "default", account_owner
    )


class ConversationHistory:
    """History operations backed by the chat service store."""

    store: OpenAgentStore

    def branch(
        self,
        conversation_id: str,
        *,
        at_message_id: str = "",
        title: str = "",
        project: str = "default",
        owner: str = "local",
    ) -> dict[str, object]:
        source = self.store.get_conversation(
            conversation_id, project=project, owner=owner
        )
        if source is None:
            raise ValueError(f"Unknown conversation '{conversation_id}'.")
        messages = list(
            self.store.iter_chat_messages(conversation_id, project=project, owner=owner)
        )
        selected = []
        for message in messages:
            selected.append(message)
            if at_message_id and message["id"] == at_message_id:
                break
        if at_message_id and (not selected or selected[-1]["id"] != at_message_id):
            raise ValueError(
                f"Unknown message '{at_message_id}' in conversation '{conversation_id}'."
            )
        branch_title = title.strip() or f"Branch: {source['title']}"
        branch_conversation = self.store.create_conversation(
            branch_title,
            project=str(source["project"]),
            owner=owner,
            conversation_id=unique_id("conversation-branch", conversation_id),
        )
        for message in selected:
            metadata = dict(message.get("metadata", {}))
            metadata.update(
                {
                    "branched_from_conversation_id": conversation_id,
                    "branched_from_message_id": message["id"],
                }
            )
            self.store.add_chat_message(
                ChatMessage(
                    conversation_id=str(branch_conversation["id"]),
                    role=message["role"],
                    content=message["content"],
                    provider=message["provider"],
                    model=message["model"],
                    metadata=metadata,
                ),
                project=str(source["project"]),
                owner=owner,
            )
        branch_id = stable_id("branch", conversation_id, str(branch_conversation["id"]))
        created_at = utc_now()
        with self.store.session() as connection:
            connection.execute(
                """
                INSERT INTO conversation_branches (
                    id, project, source_conversation_id, branch_conversation_id,
                    at_message_id, created_at
                ) VALUES (?, ?, ?, ?, ?, ?)
                """,
                (
                    branch_id,
                    source["project"],
                    conversation_id,
                    branch_conversation["id"],
                    at_message_id,
                    created_at,
                ),
            )
        self.store.add_audit_event(
            AuditEvent(
                actor="chat",
                action="conversation.branch",
                resource=f"conversation:{conversation_id}",
                project=str(source["project"]),
                metadata={
                    "branch_conversation_id": branch_conversation["id"],
                    "message_count": len(selected),
                },
            )
        )
        return {
            "id": branch_id,
            "source": source,
            "conversation": branch_conversation,
            "messages": list(
                self.store.iter_chat_messages(
                    str(branch_conversation["id"]),
                    project=str(source["project"]),
                    owner=owner,
                )
            ),
            "created_at": created_at,
        }

    def search(
        self,
        query: str,
        *,
        project: str = "default",
        owner: str = "local",
        limit: int = 50,
    ) -> list[dict[str, object]]:
        query = query.strip()
        if not query:
            return []
        pattern = f"%{like_escape(query.casefold())}%"
        with self.store.session() as connection:
            # SQLite's lower() and LIKE only fold ASCII.
            connection.create_function(
                "casefold", 1, lambda value: str(value or "").casefold()
            )
            rows = connection.execute(
                """
                SELECT m.*, c.title AS conversation_title, c.project
                FROM chat_messages m
                JOIN conversations c ON c.id = m.conversation_id
                WHERE c.project = ? AND c.owner = ?
                  AND (casefold(m.content) LIKE ? ESCAPE '!' OR casefold(c.title) LIKE ? ESCAPE '!')
                ORDER BY m.created_at DESC
                LIMIT ?
                """,
                (project, owner or "local", pattern, pattern, max(1, min(limit, 200))),
            ).fetchall()
        return [
            {
                **self.store._chat_message_row_to_dict(row),  # noqa: SLF001 - shared row conversion.
                "conversation_title": row["conversation_title"],
                "project": row["project"],
            }
            for row in rows
        ]

    def export_conversation(
        self,
        conversation_id: str,
        *,
        project: str = "default",
        owner: str = "local",
        write_file: bool = True,
    ) -> dict[str, object]:
        conversation = self.store.get_conversation(
            conversation_id, project=project, owner=owner
        )
        if conversation is None:
            raise ValueError(f"Unknown conversation '{conversation_id}'.")
        payload = {
            "format": "openagent.conversation.v1",
            "exported_at": utc_now(),
            "conversation": conversation,
            "messages": list(
                self.store.iter_chat_messages(
                    conversation_id, project=project, owner=owner
                )
            ),
        }
        path = ""
        if write_file:
            export_dir = self.store.data_dir / "conversation_exports"
            export_dir.mkdir(parents=True, exist_ok=True)
            # Conversation ids can be chosen by the client. Include the
            # authenticated scope so equal ids in different projects or
            # accounts cannot overwrite one another's export file.
            file_stem = (
                "conversation-"
                + sha256_hex(
                    json.dumps(
                        [project, owner or "local", conversation_id],
                        separators=(",", ":"),
                    )
                )[:32]
            )
            path = str((export_dir / f"{file_stem}.json").resolve())
            atomic_write_json(path, payload, indent=2, sort_keys=True)
        self.store.add_audit_event(
            AuditEvent(
                actor="chat",
                action="conversation.export",
                resource=f"conversation:{conversation_id}",
                project=_context_project(str(conversation["project"]), owner),
                metadata={"path": path, "message_count": len(payload["messages"])},
            )
        )
        return {**payload, "path": path}

    def import_conversation(
        self,
        payload: dict[str, object],
        *,
        project: str = "default",
        owner: str = "local",
    ) -> dict[str, object]:
        conversation_payload = (
            payload.get("conversation")
            if isinstance(payload.get("conversation"), dict)
            else {}
        )
        messages_payload = (
            payload.get("messages") if isinstance(payload.get("messages"), list) else []
        )
        title = (
            str(conversation_payload.get("title", "Imported conversation")).strip()
            or "Imported conversation"
        )
        conversation = self.store.create_conversation(
            f"Imported: {title}",
            project=project,
            owner=owner,
            conversation_id=unique_id("conversation-import", title),
        )
        imported_messages = []
        for message in messages_payload:
            if not isinstance(message, dict):
                continue
            # Imports may carry user/assistant turns only; a forged system or
            # tool turn would otherwise become trusted context.
            if str(message.get("role", "user")).strip().lower() not in {
                "user",
                "assistant",
            }:
                continue
            imported_messages.append(
                self.store.add_chat_message(
                    ChatMessage(
                        conversation_id=str(conversation["id"]),
                        role=str(message.get("role", "user")).strip().lower(),
                        content=str(message.get("content", "")),
                        provider=str(message.get("provider", "import")),
                        model=str(message.get("model", "imported")),
                        metadata={
                            **(
                                message.get("metadata")
                                if isinstance(message.get("metadata"), dict)
                                else {}
                            ),
                            "imported": True,
                        },
                    ),
                    project=project,
                    owner=owner,
                )
            )
        self.store.add_audit_event(
            AuditEvent(
                actor="chat",
                action="conversation.import",
                resource=f"conversation:{conversation['id']}",
                project=_context_project(project, owner),
                metadata={"message_count": len(imported_messages)},
            )
        )
        return {"conversation": conversation, "messages": imported_messages}

    def replay(
        self,
        conversation_id: str,
        *,
        project: str = "default",
        owner: str = "local",
    ) -> dict[str, object]:
        conversation = self.store.get_conversation(
            conversation_id, project=project, owner=owner
        )
        if conversation is None:
            raise ValueError(f"Unknown conversation '{conversation_id}'.")
        messages = list(
            self.store.iter_chat_messages(conversation_id, project=project, owner=owner)
        )
        context_events = self.store.list_conversation_events(
            conversation_id,
            project=_context_project(str(conversation["project"]), owner),
            limit=20,
        )
        replay = {
            "conversation": conversation,
            "timeline": [
                {
                    "type": "message",
                    "role": message["role"],
                    "content": message["content"],
                    "created_at": message["created_at"],
                    "provider": message["provider"],
                }
                for message in messages
            ],
            "context_events": context_events,
            "message_count": len(messages),
        }
        replay_id = unique_id("conversation-replay", conversation_id)
        created_at = utc_now()
        with self.store.session() as connection:
            connection.execute(
                """
                INSERT INTO conversation_replays (
                    id, project, conversation_id, replay_json, created_at
                ) VALUES (?, ?, ?, ?, ?)
                """,
                (
                    replay_id,
                    _context_project(str(conversation["project"]), owner),
                    conversation_id,
                    json.dumps(replay, sort_keys=True),
                    created_at,
                ),
            )
        return {
            "id": replay_id,
            "project": conversation["project"],
            "replay": replay,
            "created_at": created_at,
        }
