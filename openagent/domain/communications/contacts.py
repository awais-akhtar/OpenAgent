"""Contacts and personal CRM service."""

from __future__ import annotations

import json
from typing import Any

from openagent.domain.communications.communication import CommunicationHub
from openagent.infrastructure.persistence.models import AuditEvent, utc_now
from openagent.infrastructure.persistence.storage import OpenAgentStore


class ContactsManager:
    """Standalone contacts/CRM facade over local communication contacts."""

    def __init__(self, store: OpenAgentStore) -> None:
        self.store = store
        self.communication = CommunicationHub(store)

    def list_contacts(
        self, *, project: str = "default", query: str = "", owner: str = ""
    ) -> list[dict[str, Any]]:
        contacts = self.communication.contacts(
            project=project, query=query, owner=owner
        )
        deduped: list[dict[str, Any]] = []
        seen: set[tuple[str, str]] = set()
        for contact in contacts:
            identities = {
                (str(contact.get("owner", "")), value)
                for value in self._identity_values(contact)
            }
            if identities and seen.intersection(identities):
                continue
            seen.update(identities)
            deduped.append(contact)
        return self._enrich_many(deduped, owner=owner)

    def search(
        self, query: str, *, project: str = "default", owner: str = ""
    ) -> list[dict[str, Any]]:
        return self.list_contacts(project=project, query=query, owner=owner)

    def create_contact(
        self,
        *,
        name: str,
        project: str = "default",
        owner: str = "local",
        handles: dict[str, str] | None = None,
        notes: str = "",
        metadata: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        contact = self.communication.upsert_contact(
            name,
            project=project,
            owner=owner,
            handles=handles or {},
            notes=notes,
            metadata=metadata or {},
        )
        self.store.add_audit_event(
            AuditEvent(
                actor="contacts",
                action="contact.upsert",
                resource=f"contact:{contact['id']}",
                project=project,
                metadata={"owner": owner, "handles": sorted((handles or {}).keys())},
            )
        )
        return self._enrich(contact, owner=owner)

    def update_contact(
        self,
        contact_id: str,
        *,
        owner: str = "",
        project: str | None = None,
        name: str | None = None,
        handles: dict[str, str] | None = None,
        notes: str | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        existing = self.get_contact(contact_id, owner=owner, project=project)
        now = utc_now()
        merged_metadata = dict(existing.get("metadata", {}))
        if metadata is not None:
            merged_metadata.update(metadata)
        with self.store.session() as connection:
            connection.execute(
                """
                UPDATE contacts
                SET name = ?,
                    handles_json = ?,
                    notes = ?,
                    metadata_json = ?,
                    updated_at = ?
                WHERE id = ? AND project = ? AND owner = ?
                """,
                (
                    name.strip()
                    if isinstance(name, str) and name.strip()
                    else existing["name"],
                    json.dumps(
                        handles if handles is not None else existing.get("handles", {}),
                        sort_keys=True,
                    ),
                    notes if notes is not None else existing.get("notes", ""),
                    json.dumps(merged_metadata, sort_keys=True),
                    now,
                    contact_id,
                    existing["project"],
                    existing["owner"],
                ),
            )
        updated = self.get_contact(contact_id, owner=owner, project=project)
        self.store.add_audit_event(
            AuditEvent(
                actor="contacts",
                action="contact.update",
                resource=f"contact:{contact_id}",
                project=str(existing.get("project", "default")),
                metadata={"owner": owner or existing.get("owner", "")},
            )
        )
        return updated

    def delete_contact(
        self, contact_id: str, *, owner: str = "", project: str | None = None
    ) -> dict[str, Any]:
        existing = self.get_contact(contact_id, owner=owner, project=project)
        scope = existing["project"], existing["owner"]
        identities = self._identity_values(existing)
        aliases = (
            self.communication.contacts(project=scope[0], owner=scope[1])
            if identities
            else []
        )
        contact_ids = {contact_id}
        contact_ids.update(
            alias["id"]
            for alias in aliases
            if identities.intersection(self._identity_values(alias))
        )
        with self.store.session() as connection:
            connection.executemany(
                "DELETE FROM contacts WHERE id = ? AND project = ? AND owner = ?",
                [(identifier, *scope) for identifier in contact_ids],
            )
        self.store.add_audit_event(
            AuditEvent(
                actor="contacts",
                action="contact.delete",
                resource=f"contact:{contact_id}",
                project=str(existing.get("project", "default")),
                metadata={"owner": owner or existing.get("owner", "")},
            )
        )
        return {"deleted": True, "contact_id": contact_id}

    def get_contact(
        self, contact_id: str, *, owner: str = "", project: str | None = None
    ) -> dict[str, Any]:
        contact = self.communication.get_contact(contact_id)
        if (
            contact is None
            or (owner and contact.get("owner") != owner)
            or (project is not None and contact.get("project") != project)
        ):
            raise KeyError(f"Unknown contact '{contact_id}'.")
        return self._enrich(contact, owner=owner)

    def import_contacts(
        self,
        records: list[dict[str, Any]],
        *,
        project: str = "default",
        owner: str = "local",
    ) -> dict[str, Any]:
        imported = []
        for record in records:
            if not isinstance(record, dict):
                continue
            name = str(record.get("name", "")).strip()
            if not name:
                continue
            imported.append(
                self.create_contact(
                    name=name,
                    # Import files are untrusted data. They may describe
                    # arbitrary contact fields, but cannot choose which
                    # installation owner or project receives the records.
                    project=project,
                    owner=owner,
                    handles=record.get("handles")
                    if isinstance(record.get("handles"), dict)
                    else {},
                    notes=str(record.get("notes", "")),
                    metadata=record.get("metadata")
                    if isinstance(record.get("metadata"), dict)
                    else {},
                )
            )
        self.store.add_audit_event(
            AuditEvent(
                actor="contacts",
                action="contact.import",
                resource=f"contacts:{project}",
                project=project,
                metadata={"count": len(imported), "owner": owner},
            )
        )
        return {"imported": imported, "count": len(imported)}

    def export_contacts(
        self, *, project: str = "default", owner: str = ""
    ) -> dict[str, Any]:
        contacts = self.list_contacts(project=project, owner=owner)
        return {
            "project": project,
            "owner": owner or "all",
            "count": len(contacts),
            "contacts": contacts,
            "privacy_boundary": "Contacts export is generated from the local OpenAgent SQLite database.",
        }

    def _enrich(self, contact: dict[str, Any], *, owner: str = "") -> dict[str, Any]:
        return self._enrich_many([contact], owner=owner)[0]

    def _enrich_many(
        self, contacts: list[dict[str, Any]], *, owner: str = ""
    ) -> list[dict[str, Any]]:
        # Scan each inbox once per scope, even when listing many contacts.
        groups: dict[tuple[str, str], dict[str, set[int]]] = {}
        counts = [0] * len(contacts)
        for index, contact in enumerate(contacts):
            identities = self._identity_values(contact)
            if not identities:
                continue
            scope = (
                str(contact.get("project", "default")),
                str(contact.get("owner", owner)),
            )
            lookup = groups.setdefault(scope, {})
            for identity in identities:
                lookup.setdefault(identity, set()).add(index)
        if groups:
            with self.store.session() as connection:
                for scope, lookup in groups.items():
                    rows = connection.execute(
                        "SELECT sender, recipients_json FROM inbox_messages WHERE project = ? AND owner = ?",
                        scope,
                    )
                    for row in rows:
                        matched = set(
                            lookup.get(str(row["sender"]).strip().lower(), ())
                        )
                        try:
                            recipients = json.loads(row["recipients_json"] or "[]")
                        except (TypeError, ValueError):
                            recipients = []
                        if isinstance(recipients, list):
                            for recipient in recipients:
                                matched.update(
                                    lookup.get(str(recipient).strip().lower(), ())
                                )
                        for index in matched:
                            counts[index] += 1
        return [
            {
                **contact,
                "message_count": counts[index],
                "privacy_boundary": "Contact data stays in local SQLite unless an explicit connector sync is approved.",
            }
            for index, contact in enumerate(contacts)
        ]

    @staticmethod
    def _identity_values(contact: dict[str, Any]) -> set[str]:
        handles = (
            contact.get("handles") if isinstance(contact.get("handles"), dict) else {}
        )
        # Names are not unique identifiers. Only explicit contact handles may
        # merge imported aliases or cause multiple records to be deleted.
        return {
            str(value).strip().lower()
            for value in handles.values()
            if str(value).strip()
        }
