# Local-First Data Model

OpenAgent stores its state in one SQLite database in a local data directory (`OPENAGENT_HOME`, by default `%LOCALAPPDATA%\OpenAgent\data` for the Windows desktop app). Data leaves the machine only when a configured external provider or an explicitly enabled tool is called. This page names the entities the store keeps and says what is and is not implemented. The boundary rules are in [privacy-security.md](privacy-security.md).

## Entities

- **Context event.** A durable record of something the system can remember: a note, a conversation turn, a document chunk, a task update, a calendar event, a contact interaction, an agent run, a workflow event or a connector sync. Stored in the `events` table.
- **Agent run.** The goal, selected agent, response and timestamps of one run (`agent_runs`).
- **Project.** A scope for context, files, chats, tasks, agents and workflows.
- **Memory.** Higher-level records derived from events. The memory types the code distinguishes are described in [chat-memory-and-research.md](chat-memory-and-research.md) and [knowledge-engine.md](knowledge-engine.md).

## Storage

SQLite holds events, runs and the other tables (the schema has several hundred tables). Documents and media are files under the data directory. Backups are zip archives of the database and media made by `openagent-backup` or `POST /api/backups/create`; they are not encrypted.

## Not implemented

- Multi-device synchronisation as a product feature. `POST /api/production/sync/bundles` writes an encrypted bundle record locally; no transport exists.
- An encrypted vault for general memory. Only the secret vault encrypts its contents (see [security-privacy-hardening.md](security-privacy-hardening.md)).
- Peer-to-peer or self-hosted sync infrastructure.
