import { type JsonRecord } from "../../../../api/client";

export function TranscriptionResult({ transcription }: { transcription: JsonRecord }) {
  return <article className="p-record-section">
    <h4>Backend transcription result</h4>
    <p className="caption">Status: {String(transcription.transcript_status ?? "unreported")} · engine: {String(transcription.stt_engine ?? "unreported")} · confidence: {String(transcription.confidence ?? "unreported")}</p>
    <p>{String(transcription.display_text ?? "No transcript text returned.")}</p>
    {typeof transcription.stt_message === "string" && transcription.stt_message && <p className="caption">{transcription.stt_message}</p>}
    {Array.isArray(transcription.warnings) && <p className="caption">{transcription.warnings.map(String).join(" · ")}</p>}
  </article>;
}
