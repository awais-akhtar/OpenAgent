"""Communication hub HTTP routes.

The stdlib server delegates here so communication protocol details stay out of
the runtime facade while existing URLs keep their shape.
"""

from __future__ import annotations

import base64
import binascii
from dataclasses import dataclass
from http import HTTPStatus
from typing import Any, Callable
from urllib.parse import parse_qs

from . import JsonRouteResult
from .request_parsing import bad_request, not_found, public_error_text
from ._contracts import route_contract


ROUTE_GROUP = "communication"
ROUTES = (
    ("GET", "/api/communication/connectors"),
    ("GET", "/api/communication/inbox"),
    ("GET", "/api/communication/drafts"),
    ("GET", "/api/communication/sent"),
    ("GET", "/api/communication/contacts"),
    ("GET", "/api/communication/calendar"),
    ("GET", "/api/communication/analytics"),
    ("GET", "/api/communication/sync-runs"),
    ("GET", "/api/communication/dead-letters"),
    ("GET", "/api/communication/oauth/providers"),
    ("GET", "/api/communication/oauth/accounts"),
    ("GET", "/api/communication/oauth/callback"),
    ("GET", "/api/communication/oauth/callbacks"),
    ("GET", "/api/communication/oauth/mailbox-policy"),
    ("GET", "/api/communication/provider-certification"),
    ("GET", "/api/communication/attachments"),
    ("GET", "/api/communication/approvals"),
    ("GET", "/api/communication/scheduled"),
    ("POST", "/api/communication/connectors/configure"),
    ("POST", "/api/communication/connectors/email/verify"),
    ("POST", "/api/communication/contacts"),
    ("POST", "/api/communication/messages/import"),
    ("POST", "/api/communication/messages/update"),
    ("POST", "/api/communication/drafts/reply"),
    ("POST", "/api/communication/drafts"),
    ("POST", "/api/communication/send/request-approval"),
    ("POST", "/api/communication/send/resolve"),
    ("POST", "/api/communication/send"),
    ("POST", "/api/communication/calendar"),
    ("POST", "/api/communication/sync"),
    ("POST", "/api/communication/sync-resilient"),
    ("POST", "/api/communication/oauth/configure"),
    ("POST", "/api/communication/oauth/accounts/configure"),
    ("POST", "/api/communication/oauth/authorize-url"),
    ("POST", "/api/communication/oauth/refresh"),
    ("POST", "/api/communication/attachments"),
    ("POST", "/api/communication/messages/state"),
    ("POST", "/api/communication/messages/provider-trash"),
    ("POST", "/api/communication/messages/{id}/send"),
    ("POST", "/api/communication/scheduled"),
    ("POST", "/api/communication/scheduled/process"),
    ("DELETE", "/api/communication/messages/{message_id}"),
    ("DELETE", "/api/communication/sent/{message_id}"),
)


def contract() -> dict[str, object]:
    return route_contract(ROUTE_GROUP, ROUTES)


@dataclass(frozen=True)
class CommunicationRouteDependencies:
    communication: Any
    first: Callable[[dict[str, list[str]], str], str | None]
    parse_bool: Callable[[object, bool], bool]
    parse_int: Callable[[object, int], int]
    query_owner: Callable[[dict[str, list[str]]], str]
    payload_owner: Callable[[dict[str, object], str], str]
    read_json: Callable[[], dict[str, object]]


def handle_get(
    path: str, query: str, deps: CommunicationRouteDependencies
) -> JsonRouteResult | None:
    params = parse_qs(query)
    first = deps.first
    communication = deps.communication

    if path == "/api/communication/connectors":
        return JsonRouteResult(
            {"connectors": communication.connectors(deps.query_owner(params))}
        )
    if path == "/api/communication/approvals":
        return JsonRouteResult(
            {
                "approvals": communication.send_approvals(
                    project=first(params, "project") or "default",
                    owner=deps.query_owner(params),
                    limit=deps.parse_int(first(params, "limit"), default=100),
                )
            }
        )
    if path == "/api/communication/scheduled":
        return JsonRouteResult(
            {
                "scheduled": communication.scheduled_sends(
                    project=first(params, "project") or "default",
                    owner=deps.query_owner(params),
                    limit=deps.parse_int(first(params, "limit"), default=100),
                )
            }
        )
    if path == "/api/communication/inbox":
        follow_up = first(params, "follow_up")
        follow_filter = (
            None if follow_up is None else deps.parse_bool(follow_up, default=False)
        )
        return JsonRouteResult(
            {
                "messages": communication.inbox(
                    project=first(params, "project") or "default",
                    query=first(params, "q") or "",
                    follow_up=follow_filter,
                    owner=deps.query_owner(params),
                )
            }
        )
    if path == "/api/communication/drafts":
        return JsonRouteResult(
            {
                "drafts": communication.list_drafts(
                    project=first(params, "project") or "default",
                    owner=deps.query_owner(params),
                    limit=deps.parse_int(first(params, "limit"), default=100),
                )
            }
        )
    if path == "/api/communication/sent":
        return JsonRouteResult(
            {
                "sent": communication.list_sent_messages(
                    project=first(params, "project") or "default",
                    owner=deps.query_owner(params),
                    limit=deps.parse_int(first(params, "limit"), default=100),
                )
            }
        )
    if path == "/api/communication/contacts":
        return JsonRouteResult(
            {
                "contacts": communication.contacts(
                    project=first(params, "project") or "default",
                    query=first(params, "q") or "",
                    owner=deps.query_owner(params),
                )
            }
        )
    if path == "/api/communication/calendar":
        return JsonRouteResult(
            {
                "events": communication.calendar(
                    project=first(params, "project") or "default",
                    owner=deps.query_owner(params),
                )
            }
        )
    if path == "/api/communication/analytics":
        return JsonRouteResult(
            communication.analytics(
                project=first(params, "project") or "default",
                owner=deps.query_owner(params),
            )
        )
    if path == "/api/communication/sync-runs":
        return JsonRouteResult(
            {
                "runs": communication.sync_runs(
                    project=first(params, "project") or "default",
                    platform=first(params, "platform") or "",
                    owner=deps.query_owner(params),
                    limit=deps.parse_int(first(params, "limit"), default=50),
                )
            }
        )
    if path == "/api/communication/dead-letters":
        return JsonRouteResult(
            {
                "dead_letters": communication.list_dead_letters(
                    project=first(params, "project") or "default",
                    owner=deps.query_owner(params),
                )
            }
        )
    if path == "/api/communication/oauth/providers":
        return JsonRouteResult({"providers": communication.oauth_providers()})
    if path == "/api/communication/provider-certification":
        return JsonRouteResult(communication.provider_certification_matrix())
    if path == "/api/communication/oauth/accounts":
        return JsonRouteResult(
            {
                "accounts": communication.oauth_accounts(
                    project=first(params, "project") or "default",
                    owner=deps.query_owner(params),
                    platform=first(params, "platform") or "",
                )
            }
        )
    if path == "/api/communication/oauth/callback":
        callback = communication.record_oauth_callback(
            state=first(params, "state") or "",
            code=first(params, "code") or "",
            error=first(params, "error") or "",
            account_id=first(params, "account_id") or "",
            redirect_uri=first(params, "redirect_uri") or "",
            owner=deps.query_owner(params) or "local",
            project=first(params, "project") or "default",
            metadata={"source": "local-callback-route"},
        )
        return JsonRouteResult({"callback": callback})
    if path == "/api/communication/oauth/callbacks":
        return JsonRouteResult(
            {
                "callbacks": communication.oauth_callbacks(
                    project=first(params, "project") or "default",
                    owner=deps.query_owner(params),
                    limit=deps.parse_int(first(params, "limit"), default=50),
                )
            }
        )
    if path == "/api/communication/oauth/mailbox-policy":
        try:
            policy = communication.mailbox_policy(
                provider=first(params, "provider") or "generic",
                account_id=first(params, "account_id") or "",
                owner=deps.query_owner(params),
            )
        except ValueError as exc:
            return not_found(exc)
        return JsonRouteResult(policy)
    if path == "/api/communication/attachments":
        return JsonRouteResult(
            {
                "attachments": communication.attachments(
                    project=first(params, "project") or "default",
                    owner=deps.query_owner(params),
                    limit=deps.parse_int(first(params, "limit"), default=50),
                )
            }
        )
    return None


def handle_post(
    path: str, deps: CommunicationRouteDependencies
) -> JsonRouteResult | None:
    if not path.startswith("/api/communication/"):
        return None
    communication = deps.communication
    payload = deps.read_json()
    project = str(payload.get("project", "default")).strip() or "default"

    def owner_for(default="local"):
        return deps.payload_owner(payload, default)

    try:
        if path == "/api/communication/messages/update":
            return JsonRouteResult(
                {
                    "message": communication.update_message(
                        str(payload.get("message_id", "")),
                        project=project,
                        owner=owner_for(""),
                        subject=str(payload.get("subject", "")),
                        sender=str(payload.get("sender", "")),
                        body=str(payload.get("body", "")),
                    )
                }
            )
        if path == "/api/communication/messages/state":
            return JsonRouteResult(
                {
                    "message": communication.mutate_message(
                        str(payload.get("message_id", "")),
                        project=project,
                        owner=owner_for(""),
                        folder=str(payload["folder"]) if "folder" in payload else None,
                        read=deps.parse_bool(payload["read"], default=False)
                        if "read" in payload
                        else None,
                        answered=deps.parse_bool(payload["answered"], default=False)
                        if "answered" in payload
                        else None,
                        spam=deps.parse_bool(payload["spam"], default=False)
                        if "spam" in payload
                        else None,
                        archived=deps.parse_bool(payload["archived"], default=False)
                        if "archived" in payload
                        else None,
                    )
                }
            )
        if path == "/api/communication/messages/provider-trash":
            return JsonRouteResult(
                communication.trash_provider_message(
                    str(payload.get("message_id", "")),
                    project=project,
                    owner=owner_for(""),
                    allow_external=deps.parse_bool(
                        payload.get("allow_external"), default=False
                    ),
                )
            )
        if path.startswith("/api/communication/messages/") and path.endswith("/send"):
            from urllib.parse import unquote

            message_id = unquote(
                path.removeprefix("/api/communication/messages/").removesuffix("/send")
            ).strip()
            if not message_id or "/" in message_id:
                return JsonRouteResult(
                    {"error": "message_id is required."}, HTTPStatus.BAD_REQUEST
                )
            return JsonRouteResult(
                {
                    "message": communication.send_message(
                        message_id,
                        project=project,
                        owner=owner_for(""),
                        recipients=[str(item) for item in payload.get("recipients", [])]
                        if isinstance(payload.get("recipients"), list)
                        else None,
                        subject=str(payload.get("subject", "")) or None,
                        body=str(payload.get("body", "")) or None,
                    )
                },
                HTTPStatus.CREATED,
            )
        if path == "/api/communication/scheduled":
            return JsonRouteResult(
                {
                    "scheduled": communication.schedule_draft(
                        str(payload.get("draft_id", "")),
                        send_at=str(payload.get("send_at", "")),
                        approval_id=str(payload.get("approval_id", "")),
                        project=project,
                        owner=owner_for(),
                    )
                },
                HTTPStatus.CREATED,
            )
        if path == "/api/communication/scheduled/process":
            return JsonRouteResult(
                communication.process_scheduled_sends(
                    project=project,
                    owner=owner_for(""),
                    allow_external=deps.parse_bool(
                        payload.get("allow_external"), default=False
                    ),
                )
            )
        if path == "/api/communication/connectors/configure":
            connector = communication.configure_connector(
                str(payload.get("platform", "")).strip(),
                enabled=deps.parse_bool(payload.get("enabled"), default=False),
                config=payload.get("config")
                if isinstance(payload.get("config"), dict)
                else {},
                owner=owner_for(),
            )
            return JsonRouteResult({"connector": connector})
        if path == "/api/communication/connectors/email/verify":
            return JsonRouteResult(
                communication.verify_email_login(
                    allow_external=deps.parse_bool(
                        payload.get("allow_external"), default=False
                    ),
                    owner=owner_for(),
                )
            )
        if path == "/api/communication/contacts":
            name = str(payload.get("name", "")).strip()
            # A contact is identified by its name, and upsert keys on it, so an
            # empty body used to create a nameless contact that a second empty
            # body would then silently overwrite.
            if not name:
                return JsonRouteResult(
                    {"error": "name is required."}, HTTPStatus.BAD_REQUEST
                )
            contact = communication.upsert_contact(
                name,
                project=str(payload.get("project", "default")).strip() or "default",
                owner=owner_for(),
                handles=payload.get("handles")
                if isinstance(payload.get("handles"), dict)
                else {},
                notes=str(payload.get("notes", "")),
                metadata=payload.get("metadata")
                if isinstance(payload.get("metadata"), dict)
                else {},
            )
            return JsonRouteResult({"contact": contact}, HTTPStatus.CREATED)
        if path == "/api/communication/messages/import":
            message = communication.import_message(
                platform=str(payload.get("platform", "email")).strip() or "email",
                sender=str(payload.get("sender", "")).strip(),
                recipients=[str(item) for item in payload.get("recipients", [])]
                if isinstance(payload.get("recipients"), list)
                else [],
                subject=str(payload.get("subject", "")),
                body=str(payload.get("body", "")),
                project=str(payload.get("project", "default")).strip() or "default",
                owner=owner_for(),
                thread_id=str(payload.get("thread_id", "")),
                metadata=payload.get("metadata")
                if isinstance(payload.get("metadata"), dict)
                else {},
            )
            return JsonRouteResult({"message": message}, HTTPStatus.CREATED)
        if path == "/api/communication/drafts/reply":
            draft = communication.draft_reply(
                str(payload.get("message_id", "")).strip(),
                project=str(payload.get("project", "default")).strip() or "default",
                owner=owner_for(),
                instructions=str(payload.get("instructions", "")),
            )
            return JsonRouteResult({"draft": draft}, HTTPStatus.CREATED)
        if path == "/api/communication/drafts":
            recipients = (
                [str(item) for item in payload.get("recipients", [])]
                if isinstance(payload.get("recipients"), list)
                else []
            )
            subject = str(payload.get("subject", ""))
            body = str(payload.get("body", ""))
            # A draft that names nobody and says nothing is not a message. An
            # empty body used to create one, ready to be sent.
            if (
                not [item for item in recipients if item.strip()]
                and not subject.strip()
                and not body.strip()
            ):
                return JsonRouteResult(
                    {
                        "error": "a draft needs at least one of recipients, subject or body."
                    },
                    HTTPStatus.BAD_REQUEST,
                )
            draft = communication.create_draft(
                platform=str(payload.get("platform", "email")).strip() or "email",
                recipients=recipients,
                subject=subject,
                body=body,
                project=str(payload.get("project", "default")).strip() or "default",
                owner=owner_for(),
                message_id=str(payload.get("message_id", "")).strip(),
            )
            return JsonRouteResult({"draft": draft}, HTTPStatus.CREATED)
        if path == "/api/communication/send/request-approval":
            approval = communication.request_send_approval(
                str(payload.get("draft_id", "")).strip(),
                project=str(payload.get("project", "default")).strip() or "default",
                owner=owner_for(),
                reason=str(payload.get("reason", "")),
            )
            return JsonRouteResult({"approval": approval}, HTTPStatus.CREATED)
        if path == "/api/communication/send/resolve":
            approval = communication.resolve_send_approval(
                str(payload.get("approval_id", "")).strip(),
                approved=deps.parse_bool(payload.get("approved"), default=False),
                owner=owner_for(""),
            )
            return JsonRouteResult({"approval": approval})
        if path == "/api/communication/send":
            sent = communication.send_draft(
                str(payload.get("draft_id", "")).strip(),
                approval_id=str(payload.get("approval_id", "")).strip() or None,
                allow_external=deps.parse_bool(
                    payload.get("allow_external"), default=False
                ),
                owner=owner_for(""),
            )
            return JsonRouteResult({"sent": sent}, HTTPStatus.CREATED)
        if path == "/api/communication/calendar":
            title = str(payload.get("title", "")).strip()
            starts_at = str(payload.get("starts_at", "")).strip()
            # An event with no title and no start is not a calendar entry. An
            # empty body used to store one, with calendar_id defaulted to local.
            if not title or not starts_at:
                return JsonRouteResult(
                    {"error": "title and starts_at are required."},
                    HTTPStatus.BAD_REQUEST,
                )
            event = communication.add_calendar_event(
                title=title,
                starts_at=starts_at,
                ends_at=str(payload.get("ends_at", "")).strip(),
                project=str(payload.get("project", "default")).strip() or "default",
                owner=owner_for(),
                calendar_id=str(payload.get("calendar_id", "local")).strip() or "local",
                attendees=[str(item) for item in payload.get("attendees", [])]
                if isinstance(payload.get("attendees"), list)
                else [],
                source=str(payload.get("source", "local")).strip() or "local",
            )
            return JsonRouteResult({"event": event}, HTTPStatus.CREATED)
        if path == "/api/communication/sync":
            run = communication.sync_connector(
                str(payload.get("platform", "")).strip(),
                project=str(payload.get("project", "default")).strip() or "default",
                owner=owner_for(),
                payload=payload.get("payload")
                if isinstance(payload.get("payload"), dict)
                else {},
                allow_external=deps.parse_bool(
                    payload.get("allow_external"), default=False
                ),
            )
            return JsonRouteResult({"run": run}, HTTPStatus.CREATED)
        if path == "/api/communication/sync-resilient":
            result = communication.sync_connector_resilient(
                str(payload.get("platform", "")).strip(),
                project=str(payload.get("project", "default")).strip() or "default",
                owner=owner_for(),
                payload=payload.get("payload")
                if isinstance(payload.get("payload"), dict)
                else {},
                allow_external=deps.parse_bool(
                    payload.get("allow_external"), default=False
                ),
                max_attempts=deps.parse_int(
                    str(payload.get("max_attempts", "")), default=3
                ),
            )
            status = (
                HTTPStatus.OK
                if result.get("status") == "dead_lettered"
                else HTTPStatus.CREATED
            )
            return JsonRouteResult(result, status)
        if path in {
            "/api/communication/oauth/configure",
            "/api/communication/oauth/accounts/configure",
        }:
            client_id = str(payload.get("client_id", ""))
            auth_endpoint = str(payload.get("auth_endpoint", ""))
            token_endpoint = str(payload.get("token_endpoint", ""))
            # A stored account with no client id and no endpoints is a
            # credential record that can never authenticate, and an empty body
            # used to create one. These three are what an OAuth flow needs
            # before any of it can run.
            if (
                not client_id.strip()
                or not auth_endpoint.strip()
                or not token_endpoint.strip()
            ):
                return JsonRouteResult(
                    {
                        "error": "client_id, auth_endpoint and token_endpoint are required."
                    },
                    HTTPStatus.BAD_REQUEST,
                )
            account = communication.configure_oauth_account(
                provider=str(payload.get("provider", "generic")),
                platform=str(payload.get("platform", "email")),
                project=str(payload.get("project", "default")).strip() or "default",
                owner=owner_for(),
                label=str(payload.get("label", "")),
                client_id=client_id,
                client_secret=str(payload.get("client_secret", "")),
                auth_endpoint=auth_endpoint,
                token_endpoint=token_endpoint,
                redirect_uri=str(payload.get("redirect_uri", "")),
                scopes=[str(item) for item in payload.get("scopes", [])]
                if isinstance(payload.get("scopes"), list)
                else None,
                mailbox_policy=payload.get("mailbox_policy")
                if isinstance(payload.get("mailbox_policy"), dict)
                else None,
            )
            return JsonRouteResult({"account": account}, HTTPStatus.CREATED)
        if path == "/api/communication/oauth/authorize-url":
            auth = communication.oauth_authorization_url(
                str(payload.get("account_id", "")).strip(),
                owner=owner_for(""),
                state=str(payload.get("state", "")),
                code_challenge=str(payload.get("code_challenge", "")),
            )
            return JsonRouteResult(auth)
        if path == "/api/communication/oauth/refresh":
            refreshed = communication.refresh_oauth_token(
                str(payload.get("account_id", "")).strip(),
                owner=owner_for(""),
                allow_external=deps.parse_bool(
                    payload.get("allow_external"), default=False
                ),
                authorization_code=str(payload.get("authorization_code", "")),
                code_verifier=str(payload.get("code_verifier", "")),
            )
            return JsonRouteResult(refreshed)
        if path == "/api/communication/attachments":
            encoded = str(payload.get("content_base64", ""))
            try:
                content = base64.b64decode(encoded.encode("ascii"), validate=True)
            except (ValueError, binascii.Error):
                return bad_request("content_base64 must be valid base64.")
            attachment = communication.ingest_attachment(
                filename=str(payload.get("filename", "attachment.bin")),
                content=content,
                project=str(payload.get("project", "default")).strip() or "default",
                owner=owner_for(),
                message_id=str(payload.get("message_id", "")),
                content_type=str(
                    payload.get("content_type", "application/octet-stream")
                ),
                metadata=payload.get("metadata")
                if isinstance(payload.get("metadata"), dict)
                else {},
                create_document=deps.parse_bool(
                    payload.get("create_document"), default=True
                ),
            )
            return JsonRouteResult({"attachment": attachment}, HTTPStatus.CREATED)
    except Exception as exc:  # noqa: BLE001 - route module maps domain failures to JSON errors
        from ..domain.communications.communication import (
            CommunicationMessageNotFoundError,
        )

        if isinstance(exc, CommunicationMessageNotFoundError):
            return JsonRouteResult({"error": str(exc)}, HTTPStatus.NOT_FOUND)
        return JsonRouteResult(
            {
                "error": public_error_text(
                    exc, "The communication request could not be completed."
                )
            },
            HTTPStatus.BAD_REQUEST,
        )
    return None


def handle_delete(
    path: str, query: str, deps: CommunicationRouteDependencies
) -> JsonRouteResult | None:
    from urllib.parse import unquote, parse_qs

    if path.startswith("/api/communication/sent/"):
        message_id = unquote(path.removeprefix("/api/communication/sent/").strip("/"))
        if not message_id or "/" in message_id:
            return JsonRouteResult(
                {"error": "message_id is required."}, HTTPStatus.BAD_REQUEST
            )
        params = parse_qs(query, keep_blank_values=True)
        try:
            return JsonRouteResult(
                deps.communication.delete_sent_message(
                    message_id,
                    project=(deps.first(params, "project") or "default").strip()
                    or "default",
                    owner=deps.query_owner(params),
                )
            )
        except Exception as exc:  # noqa: BLE001
            from ..domain.communications.communication import (
                CommunicationMessageNotFoundError,
            )

            status = (
                HTTPStatus.NOT_FOUND
                if isinstance(exc, CommunicationMessageNotFoundError)
                else HTTPStatus.BAD_REQUEST
            )
            return JsonRouteResult(
                {
                    "error": public_error_text(
                        exc, "The communication request could not be completed."
                    )
                },
                status,
            )
    prefix = "/api/communication/messages/"
    if not path.startswith(prefix):
        return None
    message_id = unquote(path.removeprefix(prefix).strip("/"))
    if not message_id or "/" in message_id:
        return JsonRouteResult(
            {"error": "message_id is required."}, HTTPStatus.BAD_REQUEST
        )
    params = parse_qs(query, keep_blank_values=True)
    project = (deps.first(params, "project") or "").strip() or None
    owner = deps.query_owner(params)
    try:
        result = deps.communication.delete_message(
            message_id, project=project, owner=owner
        )
    except Exception as exc:  # noqa: BLE001
        from ..domain.communications.communication import (
            CommunicationMessageNotFoundError,
        )

        if isinstance(exc, CommunicationMessageNotFoundError):
            return JsonRouteResult({"error": str(exc)}, HTTPStatus.NOT_FOUND)
        return JsonRouteResult(
            {
                "error": public_error_text(
                    exc, "The communication request could not be completed."
                )
            },
            HTTPStatus.BAD_REQUEST,
        )
    return JsonRouteResult(result)
