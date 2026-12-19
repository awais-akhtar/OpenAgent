# Communication Hub

`CommunicationHub` (`openagent/domain/communications/communication.py`) stores messages, contacts, drafts, calendar events and send approvals in SQLite, scoped by project and owner. Only email has a live transport (IMAP polling and SMTP sending). Every other connector accepts messages and events that the caller imports; nothing polls or sends for it.

## Connectors

Nine connector records are created at startup, all disabled: `email`, `caldav`, `slack`, `discord`, `telegram`, `signal`, `teams`, `sms`, `whatsapp`. A record holds a configuration and a capability list (`inbox`, `draft`, `send`, `search`, or `calendar`, `availability` for CalDAV). Passwords in configurations are not returned by the API; OAuth tokens are stored encrypted.

Email configuration keys read by the code include `imap_host`, `imap_port`, `imap_ssl`, `imap_username`, `imap_password`, `imap_mailbox`, `imap_search`, `imap_limit` (1-100, default 25), `smtp_host`, `smtp_port`, `smtp_ssl`, `smtp_starttls`, `smtp_username`, `smtp_password`, `smtp_from` and `timeout_seconds` (default 20). Cleartext logins are refused. OAuth accounts (XOAUTH2) are supported for the `generic`, `google` and `microsoft` provider profiles, including authorisation URL construction, callback recording and token refresh. Token exchange runs only when `allow_external` is true.

## Interface

| Area | Routes |
|---|---|
| Connectors | `GET /api/communication/connectors`, `POST .../connectors/configure`, `POST .../connectors/email/verify` |
| Messages | `POST .../messages/import`, `GET .../inbox`, `POST .../messages/update`, `POST .../messages/state`, `POST .../messages/provider-trash` |
| Contacts | `GET`/`POST /api/communication/contacts` |
| Drafts | `GET`/`POST .../drafts`, `POST .../drafts/reply` |
| Sending | `POST .../send/request-approval`, `POST .../send/resolve`, `POST .../send`, `POST .../messages/{id}/send`, `GET .../approvals`, `GET .../sent` |
| Scheduled sends | `GET`/`POST .../scheduled` |
| Calendar | `GET`/`POST .../calendar` |
| Sync | `POST .../sync`, `POST .../sync-resilient`, `GET .../sync-runs`, `GET .../dead-letters` |
| OAuth | `.../oauth/providers`, `.../oauth/configure`, `.../oauth/accounts`, `.../oauth/authorize-url`, `.../oauth/refresh`, `.../oauth/callback`, `.../oauth/callbacks`, `.../oauth/mailbox-policy` |
| Other | `.../attachments`, `.../analytics`, `.../provider-certification` |

## Sending

A draft is sent only after a send approval for that draft is approved. Without one, `send` creates a pending approval and fails with an approval-required error. After approval:

- `allow_external` false: the send is recorded as `simulated_local`; nothing is transmitted.
- `allow_external` true and platform `email`: the message is sent over SMTP and recorded as `sent_external`. A draft already sent externally cannot be sent again, and concurrent sends of the same draft are rejected.
- `allow_external` true and any other platform: recorded as `queued_external`; no message leaves the machine.

`POST /api/communication/messages/{id}/send` records a send with `recorded_local` status and `delivered: false`; it never contacts a server.

## Sync

`POST /api/communication/sync` imports contacts, messages and calendar events from a payload in the request body. For `email` with `allow_external` true and no payload, it polls the configured IMAP mailbox. Each run writes a sync-run record and an audit event. `sync-resilient` additionally skips messages already imported (fingerprint of platform, thread, sender, subject and body), retries up to three attempts, and writes a dead-letter record when all attempts fail.

Message summaries and follow-up flags are rule-based: follow-up detection is a regular expression over words such as "follow up", "deadline", "waiting" and question marks.

## Limits

- No live receive or send exists for Slack, Discord, Telegram, Signal, Teams, SMS or WhatsApp.
- The hub stores calendar events from imported payloads. A separate CalDAV HTTP sync (`openagent/domain/calendar/calendar_sync.py`, providers `manual` and `caldav_http`) is a separate subsystem.
- Live IMAP, SMTP and OAuth paths are exercised against real providers only when the `OPENAGENT_CERT_*` environment variables listed by `GET .../provider-certification` are set; they are not part of the default test run.
