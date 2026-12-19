# Chat, Memory, Voice, and Research

Chat (`openagent/domain/chat/chat.py`) stores conversations and messages per project and owner, builds the prompt context for each turn and calls the model gateway. Research, attachments and voice turns are separate services that write their results back into the same conversation records.

## Prompt context

For each turn the chat service assembles, in order: a system prompt, project memory, durable memory from earlier turns of the conversation, and recent history.

- Conversation history: up to 5000 stored messages are loaded. The latest 100 are sent in sequence. From the earlier ones, up to 48 are selected by term overlap with the current request (`_select_conversation_memory`) and added to the system prompt.
- Project memory: user messages recorded as conversation events (the last 160 events plus up to 12 context-search matches for the request) from this and other conversations in the same project, de-duplicated, at most 12 lines of 500 characters each by default. Other projects are not read.

Selection is by lexical overlap and recency, not a guarantee that every earlier statement is included. A fact that must not influence other conversations should be kept in a separate project.

## Research

`POST /api/research/run` and the session routes under `/api/research/sessions` (create, get, report, checkpoints, source graph, source notes, stream, cancel, retry, branch, archive, delete) are implemented by `domain/research/research.py` and `research_lifecycle.py`. Local evidence is searched first. Public sources are contacted only when the request sets `allow_external` true. `POST /api/chat/research-record` stores a finished research exchange as ordinary chat messages so follow-ups can refer to it. In the web interface, research is started from the composer's research tool, or from a message's web-search action, which calls `/api/research/run`; ordinary messages are not classified or routed automatically.

## Attachments

Attachments are stored by the media pipeline, which extracts text and metadata and adds readable text to the project knowledge index. PDF text is extracted with `pypdfium2`, then `pypdf`, then a crude content-stream scan; the first that yields text wins. Office extraction depends on the optional document extras. Attachment records stay linked to the conversation.

If a model answers that it cannot access an attachment that was processed, the chat service retries once with a system message pointing it to the `<attached_evidence>` block. When no text can be extracted, the response states that rather than describing the document.

Image turns go to a vision-capable model of the selected provider. For Ollama the gateway prefers an installed vision model (names matching `qwen2.5vl`, `qwen2-vl`, `qwen3-vl`, `llava`, `minicpm-v`, `moondream`, `gemma3`); the catalog default is `qwen2.5vl:3b`. Without one, only extracted metadata is available.

## Voice

Voice conversations use `/api/voice/conversations` (create, audio upload, respond, close) and the transcription and synthesis modules in `domain/voice/`. Each transcribed utterance and each reply is stored as a chat message, so voice turns share history and memory with typed ones. The web interface records with `MediaRecorder` and speaks replies with the browser's `speechSynthesis` when available.

## Conversation organisation

`/api/conversations/{id}/...` handles folders, pin, archive, bulk actions, branches and compaction; see `docs/workspace-assistant.md`.

## Data boundary

Messages, attachments, transcripts and the retrieval index stay in the configured data directory. Selecting an external model provider sends that request's prompt, including selected memory, to the provider. Research with `allow_external` sends the query text to public search endpoints; attachments are not uploaded.
