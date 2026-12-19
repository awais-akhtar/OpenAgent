# Workspace and Personal Assistant Layer

This page covers four stores that keep user-authored objects in the local SQLite database: workspace items, conversation management, assistant records (tasks, goals, briefs, CRM) and the Personal OS collection. None of them calls a model provider or the network; briefs and summaries are built by rules and templates from stored records.

## Workspace items

`openagent/domain/workspace/workspace.py`, routes in `routes/workspace_routes.py`. An item has a kind, title, content and project. Kinds: `folder`, `document`, `note`, `wiki_page`, `dashboard`, `research_canvas`, `whiteboard`, `mind_map`, `template`.

| Route | Purpose |
|---|---|
| `GET /api/workspace/items` | List or search items (`project`, `q`) |
| `POST /api/workspace/items`, `POST /api/workspace/items/update` | Create, update |
| `POST /api/workspace/items/{item_id}/archive`, `.../restore`, `DELETE /api/workspace/items/{item_id}` | Archive, restore, delete |
| `POST /api/workspace/templates/instantiate` | Create an item from a `template` item with `variables` |
| `GET /api/workspace/dashboard`, `GET /api/workspace/canvas` | Summary and canvas views |

```bash
curl -X POST http://127.0.0.1:8765/api/workspace/items \
  -H "Content-Type: application/json" \
  -d "{\"kind\":\"wiki_page\",\"title\":\"Project Wiki\",\"project\":\"core\",\"content\":\"Local project knowledge.\"}"
```

## Conversation management

`GET /api/chat/search`, `GET /api/chat/export`, `GET /api/chat/replay`, `POST /api/chat/branch`, `POST /api/chat/import`. Conversations are exported as JSON and can be re-imported or branched at a message. Foldering, pinning, archiving, bulk actions and compaction are under `/api/conversations/{id}/...` (`routes/conversation_routes.py`).

```bash
curl -X POST http://127.0.0.1:8765/api/chat/branch \
  -H "Content-Type: application/json" \
  -d "{\"conversation_id\":\"CONVERSATION_ID\",\"at_message_id\":\"MESSAGE_ID\",\"title\":\"New branch\"}"
```

## Assistant records

`openagent/domain/assistant/assistant.py`, routes under `/api/assistant/`.

| Records | Routes |
|---|---|
| Profile | `POST /profile` |
| Goals | `GET`/`POST /goals`, `PATCH`/`DELETE /goals/{goal_id}` |
| Tasks | `GET`/`POST /tasks`, `POST /tasks/complete`, `PATCH`/`DELETE /tasks/{task_id}` |
| Briefs | `GET /daily-brief`, `POST /meeting/brief`, `POST /meeting/summary`, `POST /travel/plan` |
| CRM | `GET`/`POST /crm` (contact, lead and opportunity records) |
| Other | `GET /activity`, `GET /coach` (productivity summary from task and goal state) |

## Personal OS

`openagent/domain/assistant/personal_os.py`, routes under `/api/personal-os/`. Collections are scoped by project and owner.

- Presets (`/presets`): named instructions, kind and model. Kind matches `[a-z][a-z0-9_-]{0,31}`.
- Signatures (`/signatures`).
- Drafts (`/drafts`): each save adds a version, up to 200 kept (`/drafts/{id}/versions`).
- Notes (`/notes`): tags, status and due date.
- Gallery (`/gallery`): media type `image`, `audio`, `video` or `document`; favourites; image bytes at `/gallery/{id}/content`.
- Comparison (`/compare`, `/compare/start`, `/compare/vote`): two stored outputs for one prompt, vote `A`, `B` or `TIE`. The votes are stored; the page does not call models to produce the outputs.
- Export and import (`/export`, `/import`): a JSON bundle, validated before import.

## Knowledge routes used by this layer

`GET /api/knowledge/tags`, `GET /api/knowledge/timeline`, `POST /api/knowledge/hybrid-search` (lexical plus vector) and `POST /api/knowledge/synthesize`, which returns the retrieved sources with key terms and tags counted from them. It is retrieval and counting, not model-written prose.

## Workflow data actions

The workflow actions `database_query`, `spreadsheet_read`, `spreadsheet_write`, `report_generate`, `monitor_check` and `alert` are described in `docs/workflows.md`.
