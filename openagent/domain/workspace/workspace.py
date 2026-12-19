"""Workspace objects for notes, docs, wiki pages, canvases, and templates."""

from __future__ import annotations

import json
from typing import Any

from openagent.infrastructure.persistence.models import (
    AuditEvent,
    ContextEvent,
    unique_id,
    utc_now,
)
from openagent.infrastructure.persistence.scoping import owner_scope
from openagent.infrastructure.persistence.owner_space import attributed
from openagent.infrastructure.persistence.storage import OpenAgentStore
from openagent.infrastructure.util.sql import like_escape


WORKSPACE_KINDS = {
    "folder",
    "document",
    "note",
    "wiki_page",
    "dashboard",
    "research_canvas",
    "whiteboard",
    "mind_map",
    "template",
}


class WorkspaceItemNotFoundError(LookupError):
    """Raised when a workspace item is absent from the requested project."""


class WorkspaceManager:
    def __init__(self, store: OpenAgentStore):
        self.store = store
        self.initialize()

    def initialize(self) -> None:
        self.store.initialize()

    def create_item(
        self,
        *,
        kind: str,
        title: str,
        project: str = "default",
        parent_id: str = "",
        content: str = "",
        metadata: dict[str, Any] | None = None,
        owner: str = "",
    ) -> dict[str, Any]:
        kind = kind.strip()
        if kind not in WORKSPACE_KINDS:
            raise ValueError(f"Unsupported workspace item kind '{kind}'.")
        title = title.strip()
        if not title:
            raise ValueError("Workspace item title is required.")
        if metadata is not None and not isinstance(metadata, dict):
            raise ValueError("Workspace item metadata must be an object.")
        project = project.strip() or "default"
        parent_id = parent_id.strip()
        item_id = unique_id("workspace", project, kind, title)
        now = utc_now()
        with self.store.session() as connection:
            connection.execute("BEGIN IMMEDIATE")
            if parent_id:
                scope, params = owner_scope(project, owner)
                if (
                    connection.execute(
                        f"SELECT 1 FROM workspace_items WHERE id = ? AND {scope}",
                        (parent_id, *params),
                    ).fetchone()
                    is None
                ):
                    raise ValueError(f"Unknown parent workspace item '{parent_id}'.")
            connection.execute(
                """
                INSERT INTO workspace_items (
                    id, project, owner, kind, title, parent_id, content,
                    metadata_json, created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    item_id,
                    project,
                    owner,
                    kind,
                    title,
                    parent_id,
                    content,
                    json.dumps(metadata or {}, sort_keys=True),
                    now,
                    now,
                ),
            )
            item = workspace_item_row(
                connection.execute(
                    "SELECT * FROM workspace_items WHERE id = ?",
                    (item_id,),
                ).fetchone()
            )
            self._index_item(item, owner=owner, connection=connection)
        self._audit(
            "workspace.item.create", item_id, project=project, metadata={"kind": kind}
        )
        return item

    def update_item(
        self,
        item_id: str,
        *,
        project: str = "default",
        title: str | None = None,
        content: str | None = None,
        metadata: dict[str, Any] | None = None,
        owner: str = "",
    ) -> dict[str, Any]:
        item_id = item_id.strip()
        project = project.strip() or "default"
        if metadata is not None and not isinstance(metadata, dict):
            raise ValueError("Workspace item metadata must be an object.")
        if not item_id:
            raise WorkspaceItemNotFoundError("Workspace item not found.")
        now = utc_now()
        scope, params = owner_scope(project, owner)
        with self.store.session() as connection:
            connection.execute("BEGIN IMMEDIATE")
            row = connection.execute(
                f"SELECT * FROM workspace_items WHERE id = ? AND {scope}",
                (item_id, *params),
            ).fetchone()
            if row is None:
                raise WorkspaceItemNotFoundError("Workspace item not found.")
            item = workspace_item_row(row)
            updated = {
                "title": item["title"]
                if title is None
                else title.strip() or item["title"],
                "content": item["content"] if content is None else content,
                "metadata": item["metadata"] if metadata is None else metadata,
            }
            connection.execute(
                """
                UPDATE workspace_items
                SET title = ?, content = ?, metadata_json = ?, updated_at = ?
                WHERE id = ? AND project = ?
                """,
                (
                    updated["title"],
                    updated["content"],
                    json.dumps(updated["metadata"], sort_keys=True),
                    now,
                    item_id,
                    project,
                ),
            )
            self._remove_index(connection, item_id, project)
            refreshed = workspace_item_row(
                connection.execute(
                    "SELECT * FROM workspace_items WHERE id = ? AND project = ?",
                    (item_id, project),
                ).fetchone()
            )
            self._index_item(refreshed, owner=owner, connection=connection)
        self._audit(
            "workspace.item.update",
            item_id,
            project=refreshed["project"],
            metadata={"kind": refreshed["kind"]},
        )
        return refreshed

    def get_item(
        self, item_id: str, *, project: str = "default", owner: str = ""
    ) -> dict[str, Any] | None:
        scope, params = owner_scope(project.strip() or "default", owner)
        with self.store.session() as connection:
            row = connection.execute(
                f"SELECT * FROM workspace_items WHERE id = ? AND {scope}",
                (item_id, *params),
            ).fetchone()
        return workspace_item_row(row) if row else None

    def delete_item(
        self, item_id: str, *, project: str = "default", owner: str = ""
    ) -> dict[str, Any]:
        """Delete one leaf workspace item and its searchable workspace events."""

        item_id = item_id.strip()
        project = project.strip() or "default"
        if not item_id:
            return {"deleted": False, "item_id": item_id}
        scope, params = owner_scope(project, owner)
        with self.store.session() as connection:
            connection.execute("BEGIN IMMEDIATE")
            row = connection.execute(
                f"SELECT id, kind FROM workspace_items WHERE id = ? AND {scope}",
                (item_id, *params),
            ).fetchone()
            if row is None:
                return {"deleted": False, "item_id": item_id}
            child = connection.execute(
                "SELECT 1 FROM workspace_items WHERE parent_id = ? AND project = ? LIMIT 1",
                (item_id, project),
            ).fetchone()
            if child is not None:
                raise ValueError(
                    "Move or delete this item's children before deleting it."
                )
            removed = self._remove_index(connection, item_id, project)
            connection.execute(
                "DELETE FROM workspace_items WHERE id = ? AND project = ?",
                (item_id, project),
            )
        self._audit(
            "workspace.item.delete",
            item_id,
            project=project,
            metadata={"kind": str(row["kind"])},
        )
        return {"deleted": True, "item_id": item_id, "removed_search_events": removed}

    def archive_item(
        self, item_id: str, *, project: str = "default", owner: str = ""
    ) -> dict[str, Any]:
        """Soft-archive a workspace item so it is hidden from normal listings."""
        item_id = item_id.strip()
        project = project.strip() or "default"
        if not item_id:
            raise ValueError("item_id is required.")
        now = utc_now()
        scope, params = owner_scope(project, owner)
        with self.store.session() as connection:
            connection.execute("BEGIN IMMEDIATE")
            row = connection.execute(
                f"SELECT id, kind, archived FROM workspace_items WHERE id = ? AND {scope}",
                (item_id, *params),
            ).fetchone()
            if row is None:
                raise KeyError("Workspace item not found.")
            if int(row["archived"] or 0):
                raise ValueError("Item is already archived.")
            connection.execute(
                "UPDATE workspace_items SET archived = 1, archived_at = ?, updated_at = ? WHERE id = ? AND project = ?",
                (now, now, item_id, project),
            )
            self._remove_index(connection, item_id, project)
        self._audit(
            "workspace.item.archive",
            item_id,
            project=project,
            metadata={"kind": str(row["kind"])},
        )
        return {"archived": True, "item_id": item_id}

    def restore_item(
        self, item_id: str, *, project: str = "default", owner: str = ""
    ) -> dict[str, Any]:
        """Restore a previously archived workspace item."""
        item_id = item_id.strip()
        project = project.strip() or "default"
        if not item_id:
            raise ValueError("item_id is required.")
        now = utc_now()
        scope, params = owner_scope(project, owner)
        with self.store.session() as connection:
            connection.execute("BEGIN IMMEDIATE")
            row = connection.execute(
                f"SELECT id, kind, archived FROM workspace_items WHERE id = ? AND {scope}",
                (item_id, *params),
            ).fetchone()
            if row is None:
                raise KeyError("Workspace item not found.")
            if not int(row["archived"] or 0):
                raise ValueError("Item is not archived.")
            connection.execute(
                "UPDATE workspace_items SET archived = 0, archived_at = '', updated_at = ? WHERE id = ? AND project = ?",
                (now, item_id, project),
            )
            restored = workspace_item_row(
                connection.execute(
                    "SELECT * FROM workspace_items WHERE id = ? AND project = ?",
                    (item_id, project),
                ).fetchone()
            )
            self._remove_index(connection, item_id, project)
            self._index_item(restored, owner=owner, connection=connection)
        self._audit(
            "workspace.item.restore",
            item_id,
            project=project,
            metadata={"kind": str(row["kind"])},
        )
        return {"restored": True, "item_id": item_id}

    def list_items(
        self,
        *,
        project: str = "default",
        kind: str = "",
        parent_id: str | None = None,
        limit: int = 100,
        include_archived: bool = False,
        owner: str = "",
    ) -> list[dict[str, Any]]:
        scope, params = owner_scope(project, owner)
        clauses = [scope]
        if not include_archived:
            clauses.append("(archived = 0 OR archived IS NULL)")
        if kind:
            clauses.append("kind = ?")
            params.append(kind)
        if parent_id is not None:
            clauses.append("parent_id = ?")
            params.append(parent_id)
        params.append(max(1, min(limit, 500)))
        with self.store.session() as connection:
            rows = connection.execute(
                f"""
                SELECT * FROM workspace_items
                WHERE {" AND ".join(clauses)}
                ORDER BY updated_at DESC
                LIMIT ?
                """,
                tuple(params),
            ).fetchall()
        return [workspace_item_row(row) for row in rows]

    def search(
        self, query: str, *, project: str = "default", limit: int = 50, owner: str = ""
    ) -> list[dict[str, Any]]:
        query = query.strip()
        if not query:
            return self.list_items(project=project, limit=limit, owner=owner)
        pattern = f"%{like_escape(query, lowercase=True)}%"
        scope, params = owner_scope(project, owner)
        with self.store.session() as connection:
            rows = connection.execute(
                f"""
                SELECT * FROM workspace_items
                WHERE {scope}
                  AND (archived = 0 OR archived IS NULL)
                  AND (
                    lower(title) LIKE ? ESCAPE '!'
                    OR lower(content) LIKE ? ESCAPE '!'
                    OR lower(metadata_json) LIKE ? ESCAPE '!'
                  )
                ORDER BY updated_at DESC
                LIMIT ?
                """,
                (*params, pattern, pattern, pattern, max(1, min(limit, 200))),
            ).fetchall()
        return [workspace_item_row(row) for row in rows]

    def instantiate_template(
        self,
        template_id: str,
        *,
        title: str,
        project: str = "default",
        variables: dict[str, Any] | None = None,
        owner: str = "",
    ) -> dict[str, Any]:
        template = self.get_item(template_id, project=project, owner=owner)
        if template is None or template["kind"] != "template":
            raise ValueError(f"Unknown workspace template '{template_id}'.")
        variables = variables or {}
        content = template["content"]
        for key, value in variables.items():
            content = content.replace(f"{{{{{key}}}}}", str(value))
        metadata = {
            "template_id": template_id,
            "template_title": template["title"],
            "variables": variables,
        }
        return self.create_item(
            kind="document",
            title=title or f"{template['title']} instance",
            project=project or template["project"],
            content=content,
            metadata=metadata,
            owner=owner,
        )

    def dashboard(self, *, project: str = "default", owner: str = "") -> dict[str, Any]:
        items = self.list_items(project=project, limit=500, owner=owner)
        # Counted in SQL: ``items`` is capped by the listing limit.
        scope, params = owner_scope(project, owner)
        with self.store.session() as connection:
            rows = connection.execute(
                f"SELECT kind, COUNT(*) FROM workspace_items WHERE {scope} "
                "AND (archived = 0 OR archived IS NULL) GROUP BY kind",
                tuple(params),
            ).fetchall()
        by_kind = {row[0]: row[1] for row in rows}
        recent = items[:10]
        pinned = [item for item in items if item["metadata"].get("pinned")][:10]
        return {
            "project": project,
            "total_items": sum(by_kind.values()),
            "by_kind": by_kind,
            "recent": recent,
            "pinned": pinned,
        }

    def canvas_model(
        self, *, project: str = "default", owner: str = ""
    ) -> dict[str, Any]:
        canvas_items = [
            item
            for item in self.list_items(project=project, limit=500, owner=owner)
            if item["kind"]
            in {"research_canvas", "whiteboard", "mind_map", "dashboard"}
        ]
        nodes = []
        edges = []
        for index, item in enumerate(canvas_items):
            nodes.append(
                {
                    "id": item["id"],
                    "type": item["kind"],
                    "label": item["title"],
                    "x": 80 + (index % 4) * 220,
                    "y": 80 + (index // 4) * 140,
                    "metadata": item["metadata"],
                }
            )
            links = item["metadata"].get("links", [])
            for linked_id in links if isinstance(links, list) else []:
                edges.append({"from": item["id"], "to": str(linked_id)})
        return {"project": project, "nodes": nodes, "edges": edges}

    @staticmethod
    def _remove_index(connection: Any, item_id: str, project: str) -> int:
        return connection.execute(
            "DELETE FROM events WHERE source = 'workspace' AND project = ? "
            "AND CASE WHEN json_valid(metadata_json) THEN json_extract(metadata_json, '$.workspace_item_id') END = ?",
            (project, item_id),
        ).rowcount

    def _index_item(
        self, item: dict[str, Any], *, owner: str = "", connection: Any = None
    ) -> None:
        # Context events carry no owner, so an account's items stay out of that
        # shared store; only the single-user local mode indexes them there.
        if not item or owner or item.get("owner") or item.get("archived"):
            return
        if item["kind"] == "folder":
            return
        text = item["content"] or item["title"]
        event = ContextEvent(
            title=f"Workspace {item['kind']}: {item['title']}",
            content=text[:4000],
            type=f"workspace_{item['kind']}",
            source="workspace",
            project=item["project"],
            metadata={"workspace_item_id": item["id"], "kind": item["kind"]},
        )
        if connection is None:
            self.store.add_event(event)
        else:
            event = attributed(event)
            connection.execute(
                "INSERT INTO events (id, type, source, project, title, content, metadata_json, created_at) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    event.id,
                    event.type,
                    event.source,
                    event.project,
                    event.title,
                    event.content,
                    json.dumps(event.metadata, sort_keys=True),
                    event.created_at,
                ),
            )

    def _audit(
        self,
        action: str,
        resource: str,
        *,
        project: str,
        metadata: dict[str, Any] | None = None,
    ) -> None:
        self.store.add_audit_event(
            AuditEvent(
                actor="workspace",
                action=action,
                resource=f"workspace:{resource}",
                project=project,
                metadata=metadata or {},
            )
        )


def workspace_item_row(row: Any) -> dict[str, Any]:
    try:
        archived = bool(int(row["archived"] or 0))
        archived_at = str(row["archived_at"] or "")
    except (IndexError, TypeError):
        archived = False
        archived_at = ""
    return {
        "id": row["id"],
        "project": row["project"],
        "owner": row["owner"] if "owner" in row.keys() else "",
        "kind": row["kind"],
        "title": row["title"],
        "parent_id": row["parent_id"],
        "content": row["content"],
        "metadata": json.loads(row["metadata_json"]),
        "created_at": row["created_at"],
        "updated_at": row["updated_at"],
        "archived": archived,
        "archived_at": archived_at,
    }
