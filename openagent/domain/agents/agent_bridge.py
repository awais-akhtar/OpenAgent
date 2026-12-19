"""Unified local agent bridge over memory, calendar, documents, and tasks."""

from __future__ import annotations

import json
from typing import Any
from uuid import uuid4

from openagent.config import auth_enforcement_enabled
from openagent.domain.calendar.calendar_system import CalendarSystem
from openagent.domain.documents.documents import DocumentManager
from openagent.infrastructure.persistence.models import (
    AuditEvent,
    ContextEvent,
    utc_now,
)
from openagent.domain.automation.scheduler import Scheduler
from openagent.infrastructure.persistence.storage import OpenAgentStore
from openagent.infrastructure.persistence.owner_space import account_project


class AgentBridge:
    """Small stable API for agents to read/write core local OpenAgent objects."""

    def __init__(self, store: OpenAgentStore) -> None:
        self.store = store
        self.documents = DocumentManager(store)
        self.calendar = CalendarSystem(store)
        self.scheduler = Scheduler(store)
        self.initialize()

    def initialize(self) -> None:
        self.store.initialize()

    def capabilities(self) -> dict[str, Any]:
        return {
            "runtime": "local-agent-bridge",
            "capabilities": [
                "memory.read",
                "memory.write",
                "calendar.read",
                "calendar.write",
                "documents.read",
                "documents.write",
                "tasks.read",
                "tasks.write",
            ],
            "privacy_boundary": "Agent bridge reads and writes only local OpenAgent SQLite/media records.",
        }

    def create_task(
        self,
        *,
        goal: str,
        project: str = "default",
        owner: str = "local",
        agent: str = "assistant",
        payload: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        if not goal.strip():
            raise ValueError("goal is required")
        owner = owner.strip() or "local"
        project = project.strip() or "default"
        task_id = uuid4().hex
        now = utc_now()
        with self.store.session() as connection:
            connection.execute(
                """
                INSERT INTO agent_bridge_tasks (
                    id, project, owner, agent, goal, status, payload_json, created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, 'queued', ?, ?, ?)
                """,
                (
                    task_id,
                    project,
                    owner,
                    agent or "assistant",
                    goal.strip(),
                    json.dumps(payload or {}, sort_keys=True),
                    now,
                    now,
                ),
            )
            row = connection.execute(
                "SELECT * FROM agent_bridge_tasks WHERE id = ?", (task_id,)
            ).fetchone()
        self.store.add_audit_event(
            AuditEvent(
                actor="agent-bridge",
                action="agent.task.create",
                resource=f"agent_task:{task_id}",
                project=project,
                metadata={"owner": owner, "agent": agent},
            )
        )
        return task_row(row)

    def tasks(
        self,
        *,
        project: str = "default",
        owner: str = "local",
        status: str = "",
        limit: int = 100,
    ) -> list[dict[str, Any]]:
        clauses = ["project = ?"]
        args: list[Any] = [project]
        owner = owner.strip() or "local"
        clauses.append("owner = ?")
        args.append(owner)
        if status:
            clauses.append("status = ?")
            args.append(status)
        sql = (
            "SELECT * FROM agent_bridge_tasks WHERE "
            + " AND ".join(clauses)
            + " ORDER BY updated_at DESC LIMIT ?"
        )
        args.append(max(1, min(int(limit), 500)))
        with self.store.session() as connection:
            rows = connection.execute(sql, args).fetchall()
        return [task_row(row) for row in rows]

    def memory(
        self,
        *,
        project: str = "default",
        owner: str = "local",
        query: str = "",
        limit: int = 50,
    ) -> list[dict[str, Any]]:
        owner = owner.strip() or "local"
        scoped_project = account_project(
            project.strip() or "default", "" if owner == "local" else owner
        )
        if query:
            events = self.store.search_events(query, limit=100, project=scoped_project)
        else:
            events = self.store.list_events(limit=500, project=scoped_project)
        visible = []
        for event in events:
            metadata = event.get("metadata")
            stored_owner = (
                str(metadata.get("owner", "local"))
                if isinstance(metadata, dict)
                else "local"
            )
            if stored_owner == owner:
                visible.append({**event, "project": project})
                if len(visible) >= max(1, min(int(limit), 200)):
                    break
        return visible

    def write_memory(
        self,
        *,
        title: str,
        content: str,
        project: str = "default",
        owner: str = "local",
        memory_type: str = "agent_memory",
        metadata: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        if not title.strip() or not content.strip():
            raise ValueError("title and content are required")
        owner = owner.strip() or "local"
        scoped_project = account_project(
            project.strip() or "default", "" if owner == "local" else owner
        )
        event_metadata = dict(metadata or {})
        event_metadata["owner"] = owner
        event = self.store.add_event(
            ContextEvent(
                title=title.strip(),
                content=content.strip(),
                type=memory_type or "agent_memory",
                source="agent-bridge",
                project=scoped_project,
                metadata=event_metadata,
            )
        )
        self.store.add_audit_event(
            AuditEvent(
                actor="agent-bridge",
                action="memory.write",
                resource=f"event:{event['id']}",
                project=scoped_project,
                metadata={"title": title, "owner": owner},
            )
        )
        return {**event, "project": project}

    def documents_list(
        self,
        *,
        project: str = "default",
        owner: str = "",
        query: str = "",
        limit: int = 50,
    ) -> dict[str, Any]:
        owner = (owner or "").strip()
        if not owner and auth_enforcement_enabled():
            # Enforced accounts: an unscoped call must not list every owner's documents.
            return {"items": [], "count": 0}
        return self.documents.list_library(
            project=project, owner=owner, query=query, limit=limit
        )

    def create_document(
        self,
        *,
        title: str,
        content: str = "",
        project: str = "default",
        owner: str = "local",
        tags: list[str] | None = None,
    ) -> dict[str, Any]:
        doc = self.documents.create_document(
            title=title,
            content=content,
            project=project,
            owner=owner,
            tags=tags or ["agent"],
        )
        self.store.add_audit_event(
            AuditEvent(
                actor="agent-bridge",
                action="document.write",
                resource=f"document:{doc['doc_id']}",
                project=project,
                metadata={"owner": owner, "title": title},
            )
        )
        return doc

    def calendar_events(
        self,
        *,
        project: str = "default",
        owner: str = "local",
        calendar_id: str = "",
        limit: int = 100,
    ) -> list[dict[str, Any]]:
        owner = owner.strip() or "local"
        # The owner lives only in each event's metadata_json and CalendarSystem.list_events (not editable
        # from here) has no owner filter; merging recurrence overrides there is also range based, so the
        # filter cannot be pushed into a duplicate SQL query without copying that logic. Filter here.
        events = self.calendar.list_events(
            project=project, calendar_id=calendar_id, limit=5000
        )
        visible = []
        for event in events:
            metadata = event.get("metadata")
            stored_owner = (
                str(metadata.get("owner", "local"))
                if isinstance(metadata, dict)
                else "local"
            )
            if stored_owner == owner:
                visible.append(event)
        return visible[: max(1, min(int(limit), 500))]

    def create_calendar_event(
        self,
        *,
        title: str,
        starts_at: str,
        ends_at: str,
        project: str = "default",
        owner: str = "local",
        calendar_id: str = "",
        description: str = "",
    ) -> dict[str, Any]:
        owner = owner.strip() or "local"
        event = self.calendar.create_event(
            title,
            starts_at,
            ends_at,
            project=project,
            calendar_id=calendar_id,
            description=description,
            metadata={"created_by": "agent-bridge", "owner": owner},
        )
        self.store.add_audit_event(
            AuditEvent(
                actor="agent-bridge",
                action="calendar.write",
                resource=f"calendar_event:{event['id']}",
                project=project,
                metadata={"title": title, "owner": owner},
            )
        )
        return event


def task_row(row: Any) -> dict[str, Any]:
    return {
        "id": row["id"],
        "project": row["project"],
        "owner": row["owner"],
        "agent": row["agent"],
        "goal": row["goal"],
        "status": row["status"],
        "payload": json.loads(row["payload_json"] or "{}"),
        "result": json.loads(row["result_json"] or "{}"),
        "created_at": row["created_at"],
        "updated_at": row["updated_at"],
    }
