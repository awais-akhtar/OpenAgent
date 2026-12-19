# Provider Certification

This page covers the mail and calendar provider checks under `/api/communication/`. The default runtime contacts no Gmail, Outlook, IMAP, SMTP or CalDAV server. A live check runs only when an operator supplies credentials, sets the matching environment flag and passes `allow_external=true` on the request. Model providers are configured separately ([provider-configuration.md](provider-configuration.md)).

## Routes

| Route | Purpose |
| --- | --- |
| `GET /api/communication/provider-certification` | Presets, expected scopes, callback readiness and which live gates are enabled |
| `GET /api/communication/oauth/callback` | Receive an OAuth redirect |
| `GET /api/communication/oauth/callbacks` | List stored callbacks |
| `GET`, `POST /api/communication/attachments` | List attachments, or ingest one from `content_base64` |

An OAuth callback record stores the returned state, error, redirect URI and a SHA-256 fingerprint of the authorization code. The raw code is neither returned by the API nor written to the audit log.

## Presets

Gmail (OAuth with IMAP/SMTP), Microsoft Outlook (OAuth with IMAP/SMTP), a generic OAuth IMAP/SMTP profile, and CalDAV profiles for Fastmail, Nextcloud and Radicale.

## Live gates

| Variable | Enables |
| --- | --- |
| `OPENAGENT_CERT_GMAIL=1` | Gmail checks |
| `OPENAGENT_CERT_OUTLOOK=1` | Outlook checks |
| `OPENAGENT_CERT_IMAP=1` | Generic IMAP checks |
| `OPENAGENT_CERT_CALDAV=1` | CalDAV checks |

Without a flag and credentials the routes report configuration only. Passing a live check proves only that the operator's own OAuth application and tenant worked at that time. The repository has no recorded live run against Google or Microsoft, and it does not label a deployment as certified.

## Attachments

`POST /api/communication/attachments` stores the file under the data directory. Text-like attachments are also added to the local knowledge store, with an audit event.

## Privacy

Provider metadata, callback records and attachments stay in the data directory. Network calls to a provider need `allow_external`.
