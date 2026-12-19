"""Durable local organization and context controls for conversations."""

from __future__ import annotations

from collections import Counter
import re
import sqlite3
from typing import Any
from uuid import uuid4

from openagent.infrastructure.persistence.models import AuditEvent, utc_now
from openagent.infrastructure.persistence.owner_space import account_project
from openagent.infrastructure.persistence.storage import OpenAgentStore


class ConversationOrganization:
    def __init__(self, store: OpenAgentStore) -> None:
        self.store = store
        self.initialize()

    def initialize(self) -> None:
        with self.store.session() as connection:
            connection.executescript(
                """
                CREATE TABLE IF NOT EXISTS conversation_preferences (
                    conversation_id TEXT PRIMARY KEY,
                    project TEXT NOT NULL,
                    owner TEXT NOT NULL DEFAULT 'local',
                    folder TEXT NOT NULL DEFAULT '',
                    pinned INTEGER NOT NULL DEFAULT 0,
                    archived INTEGER NOT NULL DEFAULT 0,
                    compaction_mode TEXT NOT NULL DEFAULT 'adaptive',
                    compact_after INTEGER NOT NULL DEFAULT 20,
                    updated_at TEXT NOT NULL,
                    FOREIGN KEY(conversation_id) REFERENCES conversations(id) ON DELETE CASCADE
                );
                CREATE INDEX IF NOT EXISTS idx_conversation_preferences_project
                    ON conversation_preferences(project, archived, pinned, updated_at DESC);
                CREATE TABLE IF NOT EXISTS conversation_folders (
                    id TEXT PRIMARY KEY,
                    project TEXT NOT NULL,
                    owner TEXT NOT NULL DEFAULT 'local',
                    name TEXT NOT NULL,
                    color TEXT NOT NULL DEFAULT '',
                    created_at TEXT NOT NULL,
                    UNIQUE(project, owner, name)
                );
                CREATE TABLE IF NOT EXISTS conversation_compactions (
                    id TEXT PRIMARY KEY,
                    conversation_id TEXT NOT NULL,
                    project TEXT NOT NULL,
                    mode TEXT NOT NULL,
                    source_message_count INTEGER NOT NULL,
                    preserved_message_count INTEGER NOT NULL,
                    digest TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    FOREIGN KEY(conversation_id) REFERENCES conversations(id) ON DELETE CASCADE
                );
                CREATE INDEX IF NOT EXISTS idx_conversation_compactions_conversation
                    ON conversation_compactions(conversation_id, created_at DESC);
                """
            )
            # Older releases stored account ownership on organization
            # preferences before the conversation row itself had an owner.
            connection.execute(
                """UPDATE conversations SET owner = COALESCE((
                       SELECT NULLIF(p.owner, '') FROM conversation_preferences p
                       WHERE p.conversation_id = conversations.id
                   ), owner) WHERE EXISTS (
                       SELECT 1 FROM conversation_preferences p
                       WHERE p.conversation_id = conversations.id AND COALESCE(p.owner, '') != ''
                   )"""
            )
            connection.execute(
                """UPDATE conversation_preferences SET owner = (
                       SELECT c.owner FROM conversations c WHERE c.id = conversation_preferences.conversation_id
                   ), project = (
                       SELECT c.project FROM conversations c WHERE c.id = conversation_preferences.conversation_id
                   ) WHERE EXISTS (
                       SELECT 1 FROM conversations c WHERE c.id = conversation_preferences.conversation_id
                   )"""
            )

    def _conversation(
        self,
        conversation_id: str,
        *,
        project: str | None = None,
        owner: str = "local",
    ) -> dict[str, Any]:
        conversation = self.store.get_conversation(
            conversation_id, project=project, owner=owner
        )
        if conversation is None:
            raise KeyError(conversation_id)
        return conversation

    def _ensure_preferences(self, conversation: dict[str, Any]) -> None:
        with self.store.session() as connection:
            connection.execute(
                """
                INSERT OR IGNORE INTO conversation_preferences
                    (conversation_id, project, owner, updated_at)
                VALUES (?, ?, ?, ?)
                """,
                (
                    conversation["id"],
                    conversation["project"],
                    conversation.get("owner") or "local",
                    utc_now(),
                ),
            )

    def update(
        self,
        conversation_id: str,
        *,
        patch: dict[str, Any],
        project: str = "default",
        owner: str = "local",
    ) -> dict[str, Any]:
        conversation = self._conversation(conversation_id, project=project, owner=owner)
        allowed = {
            "folder",
            "pinned",
            "archived",
            "compaction_mode",
            "compact_after",
            "title",
        }
        unknown = set(patch) - allowed
        if unknown:
            raise ValueError(
                f"Unsupported conversation fields: {', '.join(sorted(unknown))}"
            )
        mode = str(patch.get("compaction_mode", "adaptive"))
        if mode not in {"off", "adaptive", "aggressive", "manual"}:
            raise ValueError(
                "compaction_mode must be off, adaptive, aggressive, or manual"
            )
        try:
            compact_after = max(4, min(int(patch.get("compact_after", 20)), 500))
        except (TypeError, ValueError, OverflowError) as exc:
            raise ValueError("compact_after must be an integer") from exc
        if "title" in patch and not str(patch["title"] or "").strip():
            raise ValueError("title cannot be empty")
        self._ensure_preferences(conversation)
        now = utc_now()
        with self.store.session() as connection:
            if "title" in patch:
                title = str(patch["title"]).strip()
                if not title:
                    raise ValueError("title cannot be empty")
                # A rename is not activity: updated_at orders the recent list and
                # shows "Just now", so it stays as the last message left it.
                connection.execute(
                    "UPDATE conversations SET title = ? WHERE id = ? AND project = ? AND owner = ?",
                    (
                        title,
                        conversation_id,
                        conversation["project"],
                        conversation["owner"],
                    ),
                )
            current = connection.execute(
                "SELECT * FROM conversation_preferences WHERE conversation_id = ? AND project = ? AND owner = ?",
                (conversation_id, conversation["project"], conversation["owner"]),
            ).fetchone()
            if current is None:
                raise KeyError(conversation_id)
            connection.execute(
                """
                UPDATE conversation_preferences SET folder = ?, pinned = ?, archived = ?,
                    compaction_mode = ?, compact_after = ?, updated_at = ?
                WHERE conversation_id = ? AND project = ? AND owner = ?
                """,
                (
                    str(patch.get("folder", current["folder"])).strip(),
                    int(bool(patch.get("pinned", current["pinned"]))),
                    int(bool(patch.get("archived", current["archived"]))),
                    mode if "compaction_mode" in patch else current["compaction_mode"],
                    compact_after
                    if "compact_after" in patch
                    else current["compact_after"],
                    now,
                    conversation_id,
                    conversation["project"],
                    conversation["owner"],
                ),
            )
        self._audit(
            "conversation.organization.update",
            conversation,
            {key: patch[key] for key in patch if key in allowed},
        )
        return self.get(conversation_id, project=project, owner=owner)

    def get(
        self, conversation_id: str, *, project: str = "default", owner: str = "local"
    ) -> dict[str, Any]:
        conversation = self._conversation(conversation_id, project=project, owner=owner)
        self._ensure_preferences(conversation)
        with self.store.session() as connection:
            pref = connection.execute(
                "SELECT * FROM conversation_preferences WHERE conversation_id = ? AND project = ? AND owner = ?",
                (conversation_id, conversation["project"], conversation["owner"]),
            ).fetchone()
            if pref is None:
                raise KeyError(conversation_id)
            count = connection.execute(
                "SELECT COUNT(*) AS n FROM chat_messages WHERE conversation_id = ?",
                (conversation_id,),
            ).fetchone()["n"]
        return {
            **conversation,
            "folder": pref["folder"],
            "pinned": bool(pref["pinned"]),
            "archived": bool(pref["archived"]),
            "compaction_mode": pref["compaction_mode"],
            "compact_after": pref["compact_after"],
            "message_count": count,
        }

    def list(
        self,
        *,
        project: str = "default",
        owner: str = "local",
        include_archived: bool = False,
        archived_only: bool = False,
        folder: str = "",
        sort: str = "pinned",
        query: str = "",
        limit: int = 100,
    ) -> list[dict[str, Any]]:
        # Filter and order before the limit, so older matches are not cut off first.
        where, values = ["c.owner = ?"], [(owner or "").strip() or "local"]
        if project:
            where.append("c.project = ?")
            values.append(project)
        if archived_only or not include_archived:
            where.append("COALESCE(p.archived, 0) = ?")
            values.append(int(archived_only))
        if folder:
            where.append("p.folder = ?")
            values.append(folder)
        query = query.strip()
        if query and sort != "semantic":
            where.append(
                "(instr(casefold(c.title), ?) > 0 OR EXISTS (SELECT 1 FROM chat_messages m "
                "WHERE m.conversation_id = c.id AND instr(casefold(m.content), ?) > 0))"
            )
            values.extend([query.casefold(), query.casefold()])
        order = {
            "oldest": "c.updated_at",
            "recent": "c.updated_at DESC",
            "semantic": "c.updated_at DESC",
        }.get(sort, "COALESCE(p.pinned, 0) DESC, c.updated_at DESC")
        with self.store.session() as connection:
            connection.create_function(
                "casefold", 1, lambda value: str(value or "").casefold()
            )
            score_column = ""
            parameters = list(values)
            if sort == "semantic" and query:
                connection.create_function(
                    "conversation_score", 2, self._semantic_score
                )
                score_column = (
                    ", conversation_score(?, c.title || ' ' || COALESCE((SELECT group_concat(content, ' ') "
                    "FROM (SELECT m.content FROM chat_messages m WHERE m.conversation_id = c.id "
                    "ORDER BY m.created_at DESC, m.rowid DESC LIMIT 80)), '')) AS semantic_score"
                )
                parameters.insert(0, query)
                order = "semantic_score DESC, c.updated_at DESC"
            rows = connection.execute(
                f"SELECT c.id, c.project{score_column} FROM conversations c LEFT JOIN conversation_preferences p ON p.conversation_id = c.id "
                f"WHERE {' AND '.join(where)} ORDER BY {order} LIMIT ?",
                (*parameters, max(1, min(limit, 200))),
            ).fetchall()
        records = [
            self.get(str(row["id"]), project=str(row["project"]), owner=owner)
            for row in rows
        ]
        if sort == "semantic" and query.strip():
            for item, row in zip(records, rows):
                item["semantic_score"] = row["semantic_score"]
        elif sort == "oldest":
            records.sort(key=lambda item: item["updated_at"])
        elif sort == "recent":
            records.sort(key=lambda item: item["updated_at"], reverse=True)
        else:
            records.sort(
                key=lambda item: (item["pinned"], item["updated_at"]), reverse=True
            )
        return records

    def bulk(
        self,
        conversation_ids: list[str],
        *,
        action: str,
        folder: str = "",
        project: str = "default",
        owner: str = "local",
    ) -> dict[str, Any]:
        if not isinstance(conversation_ids, list) or any(
            not isinstance(item, str) for item in conversation_ids
        ):
            raise ValueError("conversation_ids must be a list of strings")
        ids = list(
            dict.fromkeys(item.strip() for item in conversation_ids if item.strip())
        )
        if not ids:
            raise ValueError("conversation_ids is required")
        if action not in {"pin", "unpin", "archive", "unarchive", "move", "delete"}:
            raise ValueError("Unsupported bulk action")
        for conversation_id in ids:
            self._conversation(conversation_id, project=project, owner=owner)
        changed = []
        for conversation_id in ids:
            if action == "delete":
                effective_owner = owner or "local"
                conversation = self._conversation(
                    conversation_id, project=project, owner=effective_owner
                )
                with self.store.session() as connection:
                    removed = connection.execute(
                        "DELETE FROM conversations WHERE id = ? AND project = ? AND owner = ?",
                        (conversation_id, project, effective_owner),
                    ).rowcount
                if removed:
                    self._audit("conversation.delete", conversation, {})
                changed.append({"id": conversation_id, "deleted": bool(removed)})
                continue
            patch: dict[str, Any] = {}
            if action in {"pin", "unpin"}:
                patch["pinned"] = action == "pin"
            elif action in {"archive", "unarchive"}:
                patch["archived"] = action == "archive"
            else:
                patch["folder"] = folder
            changed.append(
                self.update(conversation_id, patch=patch, project=project, owner=owner)
            )
        return {"action": action, "changed": changed, "count": len(changed)}

    def create_folder(
        self,
        name: str,
        *,
        project: str = "default",
        owner: str = "local",
        color: str = "",
    ) -> dict[str, Any]:
        name = name.strip()
        if not name:
            raise ValueError("Folder name is required")
        folder = {
            "id": uuid4().hex,
            "project": project,
            "owner": owner or "local",
            "name": name,
            "color": color.strip(),
            "created_at": utc_now(),
        }
        try:
            with self.store.session() as connection:
                connection.execute(
                    "INSERT INTO conversation_folders (id, project, owner, name, color, created_at) VALUES (?, ?, ?, ?, ?, ?)",
                    tuple(folder.values()),
                )
        except sqlite3.IntegrityError:
            raise ValueError("A folder with this name already exists") from None
        return folder

    def folders(
        self, *, project: str = "default", owner: str = "local"
    ) -> list[dict[str, Any]]:
        with self.store.session() as connection:
            rows = connection.execute(
                "SELECT * FROM conversation_folders WHERE project = ? AND owner = ? ORDER BY name",
                (project, owner or "local"),
            ).fetchall()
        return [dict(row) for row in rows]

    def compact(
        self,
        conversation_id: str,
        *,
        project: str = "default",
        owner: str = "local",
        preserve: int = 8,
        mode: str = "manual",
    ) -> dict[str, Any]:
        conversation = self._conversation(conversation_id, project=project, owner=owner)
        if mode not in {"manual", "adaptive", "aggressive"}:
            raise ValueError("Unsupported compaction mode")
        # The store returns the newest messages; its own ceiling (5000) keeps the oldest of a long conversation in the digest.
        messages = self.store.list_chat_messages(
            conversation_id, project=project, owner=owner, limit=5000
        )
        preserve = max(2, min(int(preserve), 100))
        source = messages[:-preserve] if len(messages) > preserve else []
        digest = "\n".join(
            f"{item['role']}: {self._compact_text(str(item['content']))}"
            for item in source
        )
        record = {
            "id": uuid4().hex,
            "conversation_id": conversation_id,
            "project": conversation["project"],
            "mode": mode,
            "source_message_count": len(source),
            "preserved_message_count": min(len(messages), preserve),
            "digest": digest,
            "created_at": utc_now(),
        }
        with self.store.session() as connection:
            connection.execute(
                "INSERT INTO conversation_compactions (id, conversation_id, project, mode, source_message_count, preserved_message_count, digest, created_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                tuple(record.values()),
            )
        self._audit(
            "conversation.compact",
            conversation,
            {"source_message_count": len(source), "preserve": preserve, "mode": mode},
        )
        return record

    def compactions(
        self, conversation_id: str, *, project: str = "default", owner: str = "local"
    ) -> list[dict[str, Any]]:
        self._conversation(conversation_id, project=project, owner=owner)
        with self.store.session() as connection:
            rows = connection.execute(
                "SELECT * FROM conversation_compactions WHERE conversation_id = ? ORDER BY created_at DESC",
                (conversation_id,),
            ).fetchall()
        return [dict(row) for row in rows]

    def branch_graph(
        self, conversation_id: str, *, project: str = "default", owner: str = "local"
    ) -> dict[str, Any]:
        root = self._conversation(conversation_id, project=project, owner=owner)
        with self.store.session() as connection:
            rows = connection.execute(
                """SELECT * FROM conversation_branches WHERE project = ? AND
                   (source_conversation_id = ? OR branch_conversation_id = ?) ORDER BY created_at""",
                (root["project"], conversation_id, conversation_id),
            ).fetchall()
        edges = [
            dict(row)
            for row in rows
            if self.store.get_conversation(
                str(row["source_conversation_id"]), project=project, owner=owner
            )
            and self.store.get_conversation(
                str(row["branch_conversation_id"]), project=project, owner=owner
            )
        ]
        node_ids = {
            conversation_id,
            *(edge["source_conversation_id"] for edge in edges),
            *(edge["branch_conversation_id"] for edge in edges),
        }
        return {
            "root": conversation_id,
            "nodes": [
                self.get(node_id, project=project, owner=owner) for node_id in node_ids
            ],
            "edges": [
                {
                    "id": edge["id"],
                    "source": edge["source_conversation_id"],
                    "target": edge["branch_conversation_id"],
                    "at_message_id": edge["at_message_id"],
                    "created_at": edge["created_at"],
                }
                for edge in edges
            ],
        }

    @staticmethod
    def _compact_text(value: str, limit: int = 240) -> str:
        value = re.sub(r"\s+", " ", value).strip()
        return value if len(value) <= limit else value[: limit - 3].rstrip() + "..."

    @staticmethod
    def _semantic_score(query: str, corpus: str) -> float:
        query_terms = re.findall(r"[a-z0-9_]{2,}", query.lower())
        frequencies = Counter(re.findall(r"[a-z0-9_]{2,}", corpus.lower()))
        return sum(
            1.0 + min(frequencies[term], 8) / 8
            for term in set(query_terms)
            if frequencies[term]
        )

    def _audit(
        self, action: str, conversation: dict[str, Any], metadata: dict[str, Any]
    ) -> None:
        owner = str(conversation.get("owner", "local")).strip() or "local"
        project = str(conversation["project"])
        self.store.add_audit_event(
            AuditEvent(
                actor="conversation-organization",
                action=action,
                resource=f"conversation:{conversation['id']}",
                project=account_project(project, "" if owner == "local" else owner),
                metadata=metadata,
            )
        )
