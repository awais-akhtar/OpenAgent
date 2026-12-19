# Semantic Memory, Media and Voice

This page covers four local components: typed semantic memory with small vector collections (`openagent/domain/assistant/semantic_memory.py`), media ingestion and analysis (`openagent/domain/media/media.py`), voice sessions with speech-to-text and text-to-speech (`openagent/domain/voice/`), and connector sync from a supplied payload. The examples assume the server runs on its default `127.0.0.1:8765`.

## Privacy boundary

All components compute on the local machine and store records in SQLite. No cloud OCR, vision, STT or TTS service is called. Connector sync consumes a payload the client posts; polling a live external provider uses separate connector adapters and needs explicit external approval. Saving a workflow layout writes an audit event and does not run any workflow step.

## Semantic memory

Memories have a type, title, content, tags and version history. Embeddings are the 64- or 128-dimensional `local-hash` vectors described in [Knowledge Engine](knowledge-engine.md): they capture shared tokens, not meaning.

| Route | Behaviour |
|---|---|
| `POST`, `GET /api/semantic/memories` | Create a memory; search by query. |
| `POST /api/semantic/collections`, `/vectors`, `/vector-search` | Collections of vector records and cosine search. Also rename, archive and delete routes. |
| `POST /api/semantic/rerank` | Scores each candidate as `0.6 * cosine(hash embedding) + 0.4 * lexical term overlap` and returns the top 1 to 50. The ranker is named `local-hybrid-reranker`. It is not a cross-encoder. |
| `POST /api/semantic/consolidate` | Writes a long-term memory containing counts and the 20 most frequent terms of recent memories and events. A frequency summary, not an abstractive one. |
| `GET /api/semantic/graph-analytics` | Counts entities, relationships and tags; "central entities" are the 20 with the highest degree (relationship endpoint count). Stores a snapshot. |

```bash
curl -X POST http://127.0.0.1:8765/api/semantic/memories \
  -H "Content-Type: application/json" \
  -d "{\"project\":\"core\",\"memory_type\":\"preference\",\"title\":\"Model preference\",\"content\":\"Use local models unless cloud is approved.\",\"tags\":[\"privacy\"]}"

curl -X POST http://127.0.0.1:8765/api/semantic/rerank \
  -H "Content-Type: application/json" \
  -d "{\"project\":\"core\",\"query\":\"private local memory\",\"candidates\":[{\"id\":\"a\",\"title\":\"Local\",\"content\":\"Keep memory on the local machine.\"}]}"
```

## Media

`POST /api/media/ingest` takes a local `path` or an inline `data_base64` upload (with `filename`) and can copy the file into the data directory. `POST /api/media/analyze` records an analysis.

| Type | Analysis |
|---|---|
| Text-like files | Decoded text. |
| PDF | Text extraction; kept only if a quality check passes (printable ratio 0.92 or more, letter ratio 0.20 or more, no control characters, at least three words). |
| Image | Format and dimensions from the file header. OCR through the `tesseract` executable or `pytesseract` if present (`--psm 3`, 30 s timeout, first 2,000 characters kept); with no OCR engine the text is empty. There is no image captioning or object recognition here. |
| Audio, video | Format metadata only. No transcript is made at ingest. |

## Speech-to-text

Batch transcription uses one engine, whisper.cpp, run as a short-lived CPU process per request: `whisper-cli -m <model> --mmap -ng -f <wav> -otxt` with an optional validated language (two or three letters with optional region, or `auto`). The timeout is 180 s and output is capped at 256,000 bytes. The model file must pass an NVMe storage admission check; a model on other storage is refused. Mapped model pages are released when the process exits, which does not mean zero RAM use during a run.

Configuration:

- `OPENAGENT_WHISPER_CPP_EXE`: whisper.cpp executable.
- `OPENAGENT_WHISPER_CPP_MODEL`: model file on NVMe.
- `OPENAGENT_VOSK_MODEL`: optional Vosk model directory, used only for partial results while streaming; loaded while a stream is open and released after the last stream closes.
- `ffmpeg` on `PATH`: optional, to convert non-WAV input.

The installer does not download a speech model.

Before transcription, WAV audio is converted to mono, trimmed of leading and trailing silence (threshold derived from peak and RMS, 0.18 s padding), peak-normalised with gain up to 8x, faded over 6 ms at each end, and resampled to 16 kHz by linear interpolation. Very quiet or very short (under 0.25 s) input is flagged as likely silence.

The reported `confidence` (`high`, `medium`, `low`) is a heuristic over the transcript and audio profile, not a probability from the acoustic model. The score starts at 94 for whisper.cpp, subtracts for one-word output on audio over a second, clipping above 1%, likely silence, and common hallucination phrases ("thank you for watching", "subscribe", and similar), and adds a little for longer transcripts. `high` is 82 or more, `medium` 62 or more. Treat a transcript as usable only when the status is `transcribed`, and review it before relying on it.

Routes: `POST /api/voice/stt`, `/transcribe-upload`, `/upload`, `/stream/start`, `/stream/chunk`, `/stream/finish`, `/stream/cancel`, `/translate`, plus session and persona management (`/api/voice/sessions`, `/personas`, `/transcript`).

```bash
curl -X POST http://127.0.0.1:8765/api/voice/stt \
  -H "Content-Type: application/json" \
  -d "{\"session_id\":\"SESSION_ID\",\"filename\":\"speech.wav\",\"audio_base64\":\"BASE64_WAV\",\"stt_engine\":\"whisper-cpp\",\"allow_fallback_stt\":false}"
```

## Text-to-speech and voice records

`POST /api/voice/tts` synthesises up to 5,000 characters. On Windows it drives `System.Speech` through PowerShell with an installed system voice and returns a WAV media asset with segment metadata. OpenAgent loads no TTS model of its own; on other platforms the endpoint reports TTS as unavailable. The result is checked to be a non-empty, non-silent WAV.

`POST /api/voice/clone` stores a submitted voiceprint WAV and a consent statement as a local record linked to a persona. It does not train or run a voice-cloning model; synthesis uses the system voice. A persona with a voiceprint changes metadata, not the sound of the synthesised speech.

## Connector sync

`POST /api/communication/sync` ingests a provider payload (for example `{"platform":"email","payload":{"messages":[...]}}`) into the communication store. `GET /api/communication/sync-runs` lists runs, and `POST /api/communication/sync-resilient` is the retrying variant.

## Workflow layout

`GET` and `POST /api/workflows/layout` persist canvas node positions as local metadata and write a `workflow.layout.save` audit event.
