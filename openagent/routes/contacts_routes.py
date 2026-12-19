"""Contacts and personal CRM route contracts and handlers."""

from __future__ import annotations

from dataclasses import dataclass
from http import HTTPStatus
from typing import Any
from urllib.parse import parse_qs

from ..domain.communications.contacts import ContactsManager
from . import JsonRouteResult, decoded_path_identifier, first_query_value as _first
from .request_parsing import bad_request, not_found, optional_typed
from ._contracts import route_contract


ROUTE_GROUP = "contacts"
ROUTES = (
    ("GET", "/api/contacts"),
    ("POST", "/api/contacts"),
    ("GET", "/api/contacts/search"),
    ("POST", "/api/contacts/import"),
    ("GET", "/api/contacts/export"),
    ("PATCH", "/api/contacts/{id}"),
    ("DELETE", "/api/contacts/{id}"),
)


def contract() -> dict[str, Any]:
    return route_contract(ROUTE_GROUP, ROUTES)


@dataclass(frozen=True)
class ContactsRouteDependencies:
    contacts: ContactsManager
    query_owner: Any
    payload_owner: Any
    read_json: Any


def handle_get(
    path: str, query: str, deps: ContactsRouteDependencies
) -> JsonRouteResult | None:
    if path not in {"/api/contacts", "/api/contacts/search", "/api/contacts/export"}:
        return None
    params = parse_qs(query)
    project = _first(params, "project") or "default"
    owner = deps.query_owner(params)
    if path == "/api/contacts":
        return JsonRouteResult(
            {
                "contacts": deps.contacts.list_contacts(
                    project=project,
                    query=_first(params, "q"),
                    owner=owner,
                )
            }
        )
    if path == "/api/contacts/search":
        return JsonRouteResult(
            {
                "contacts": deps.contacts.search(
                    _first(params, "q"),
                    project=project,
                    owner=owner,
                )
            }
        )
    if path == "/api/contacts/export":
        return JsonRouteResult(
            deps.contacts.export_contacts(project=project, owner=owner)
        )
    return None


def handle_post(path: str, deps: ContactsRouteDependencies) -> JsonRouteResult | None:
    if path not in {"/api/contacts", "/api/contacts/import"}:
        return None
    payload = deps.read_json()
    project = str(payload.get("project", "default")).strip() or "default"
    owner = deps.payload_owner(payload, "local")
    try:
        if path == "/api/contacts":
            name = payload.get("name", "")
            # A contact with no name cannot be found again by the person who
            # created it. An empty body used to create one.
            if not isinstance(name, str) or not name.strip():
                return JsonRouteResult(
                    {"error": "name is required."}, HTTPStatus.BAD_REQUEST
                )
            contact = deps.contacts.create_contact(
                name=name.strip(),
                project=project,
                owner=owner,
                handles=optional_typed(payload, "handles", dict) or {},
                notes=str(payload.get("notes", "")),
                metadata=optional_typed(payload, "metadata", dict) or {},
            )
            return JsonRouteResult({"contact": contact}, HTTPStatus.CREATED)
        records = payload.get("contacts")
        if not isinstance(records, list):
            return JsonRouteResult(
                {"error": "contacts must be a list."}, HTTPStatus.BAD_REQUEST
            )
        if any(not isinstance(record, dict) for record in records):
            return bad_request("Each contact must be an object.")
        return JsonRouteResult(
            deps.contacts.import_contacts(records, project=project, owner=owner),
            HTTPStatus.CREATED,
        )
    except (KeyError, ValueError) as exc:
        return bad_request(exc)


def _contact_id_from_path(path: str) -> str | None:
    prefix = "/api/contacts/"
    contact_id = decoded_path_identifier(path, prefix)
    if contact_id is None:
        return None
    contact_id = contact_id.strip()
    return contact_id if contact_id and "/" not in contact_id else None


def handle_patch(path: str, deps: ContactsRouteDependencies) -> JsonRouteResult | None:
    contact_id = _contact_id_from_path(path)
    if contact_id is None:
        return None
    payload = deps.read_json()
    # name is required on a contact: null (or blank) must not become the text "None" or erase it.
    if "name" in payload and (
        not isinstance(payload["name"], str) or not payload["name"].strip()
    ):
        return JsonRouteResult(
            {"error": "name must be a non-empty string."}, HTTPStatus.BAD_REQUEST
        )
    if (
        "notes" in payload
        and payload["notes"] is not None
        and not isinstance(payload["notes"], str)
    ):
        return JsonRouteResult(
            {"error": "notes must be a string."}, HTTPStatus.BAD_REQUEST
        )
    try:
        contact = deps.contacts.update_contact(
            contact_id,
            owner=deps.payload_owner(payload, ""),
            project=str(payload.get("project") or "default").strip() or "default",
            name=str(payload["name"]) if "name" in payload else None,
            handles=payload.get("handles")
            if isinstance(payload.get("handles"), dict)
            else None,
            notes=payload["notes"] if payload.get("notes") is not None else None,
            metadata=payload.get("metadata")
            if isinstance(payload.get("metadata"), dict)
            else None,
        )
    except KeyError as exc:
        return not_found(exc)
    return JsonRouteResult({"contact": contact})


def handle_delete(
    path: str, deps: ContactsRouteDependencies, query: str = ""
) -> JsonRouteResult | None:
    contact_id = _contact_id_from_path(path)
    if contact_id is None:
        return None
    try:
        params = parse_qs(query)
        result = deps.contacts.delete_contact(
            contact_id,
            owner=deps.query_owner(params),
            project=_first(params, "project") or "default",
        )
    except KeyError as exc:
        return not_found(exc)
    return JsonRouteResult(result)
