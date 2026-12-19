import { advancedQueryKeys } from '../../../../api/queryKeys/advanced';
import { useRef, useState } from "react";
import { useMutation, useQueryClient } from "@tanstack/react-query";
import { ArrowRight, AudioLines, Plus, Mic, Play } from "lucide-react";
import { apiConnectionMessage, closeVoiceConversation, createVoiceConversation, getVoiceConversation, respondVoiceConversation, runVoiceFullConversation, sendVoiceConversationAudio, type JsonRecord, errorMessage } from "../../../../api/client";
import { readFileAsBase64 } from "../../../../api/files";
import { rowsOf, EmptyState, BackendResult } from '../../shared';

export function VoiceConversationsWorkspace({ data, query: lq }: { data?: Record<string, JsonRecord>; query: { isLoading: boolean; error: unknown } }) {
  const client = useQueryClient();
  const [selectedId, setSelectedId] = useState("");
  const [responseText, setResponseText] = useState("");
  const [audioBase64, setAudioBase64] = useState("");
  const [audioName, setAudioName] = useState("");
  const audioSelection = useRef(0);
  const [error, setError] = useState("");
  const [feedback, setFeedback] = useState("");
  const [result, setResult] = useState<unknown>(null);
  const [resultTitle, setResultTitle] = useState("");
  const conversations = rowsOf(data?.conversations, "conversations", "items");

  const run = useMutation({
    mutationFn: async ({ title, operation }: { title: string; operation: () => Promise<unknown> }) => ({ title, value: await operation() }),
    onSuccess: async ({ title, value }) => {
      setError(""); setResultTitle(title); setResult(value); setFeedback(`${title}: done.`);
      await client.invalidateQueries({ queryKey: advancedQueryKeys.route("voiceconv") });
    },
    onError: cause => { setFeedback(""); setResult(null); setError(apiConnectionMessage(cause)); },
  });
  const start = (title: string, operation: () => Promise<unknown>) => { setError(""); setFeedback(""); run.mutate({ title, operation }); };
  const busy = run.isPending;
  const resultFields = result && typeof result === "object" ? result as JsonRecord : null;
  const { audio_base64, response_audio_base64, ...resultWithoutAudio } = resultFields ?? {};
  const audio = response_audio_base64 ?? audio_base64;

  return <>
    <section className="p-card">
      <div className="p-card-heading"><h3>Voice conversations</h3><button className="btn sm primary" type="button" disabled={busy} onClick={() => start("New conversation", async () => { const created = await createVoiceConversation(); const id = created.conversation_id ?? (created.conversation as JsonRecord | undefined)?.id ?? created.id; if (typeof id === "string") setSelectedId(id); return created; })}><Plus className="icon sm" />Start conversation</button></div>
      {error && <p className="caption" role="alert">{error}</p>}{feedback && <p className="caption" role="status">{feedback}</p>}
      {lq.isLoading ? <p className="caption" role="status">Loading conversations…</p>
        : Boolean(lq.error) ? <p className="caption" role="alert">{apiConnectionMessage(lq.error)}</p>
          : conversations.length === 0 ? <EmptyState icon={AudioLines} title="No voice conversations" detail="Start a conversation to record turns and responses." />
            : <div className="p-list">{conversations.map((conversation, index) => { const id = String(conversation.id ?? conversation.conversation_id ?? ""); return <article className="p-list-row" key={id || index} aria-current={id === selectedId ? "true" : undefined}>
                <span className="square-icon sm"><AudioLines className="icon sm" aria-hidden="true" /></span>
                <div className="flex1"><strong>{id || "Conversation"}</strong><small className="muted">{String(conversation.status ?? conversation.created_at ?? "")}</small></div>
                <button className="btn sm" type="button" disabled={busy || !id} onClick={() => { setSelectedId(id); setError(""); setFeedback(""); setResult(null); }}>Select</button>
                <button className="btn sm" type="button" disabled={busy || !id} onClick={() => start("Conversation detail", async () => {
                  const detail = await getVoiceConversation(id);
                  setSelectedId(id);
                  return detail;
                })}>Open</button>
                <button className="btn sm danger" type="button" disabled={busy || !id} onClick={() => { if (window.confirm("Close this conversation?")) start("Close conversation", () => closeVoiceConversation(id)); }}>Close</button>
              </article>; })}</div>}
    </section>
    <section className="p-card">
      <div className="p-card-heading"><h3>Conversation turns</h3></div>
      <label className="demo-form-field">Conversation id<input className="input" disabled={busy} value={selectedId} onChange={event => { setSelectedId(event.target.value); setResult(null); }} /></label>
      <label className="demo-form-field">Audio file<input className="input" type="file" accept="audio/*" onChange={async event => {
        const selection = ++audioSelection.current;
        const file = event.target.files?.[0];
        setAudioBase64(""); setAudioName("");
        setError(""); setFeedback("");
        if (!file) return;
        try {
          const audio = await readFileAsBase64(file, { read: "The selected file could not be read.", encode: "The selected file could not be encoded." });
          if (selection !== audioSelection.current) return;
          setAudioBase64(audio);
          setAudioName(file.name);
        } catch (cause) {
          if (selection !== audioSelection.current) return;
          setError(errorMessage(cause, "The selected file could not be read."));
        }
      }} /></label>
      {audioName && <p className="caption">Selected audio: {audioName}</p>}
      <label className="demo-form-field">Response text<textarea className="input" rows={4} value={responseText} onChange={event => setResponseText(event.target.value)} /></label>
      <div className="row" style={{ gap: 8, flexWrap: "wrap" }}>
        <button className="btn" type="button" disabled={busy || !selectedId.trim() || !audioBase64} onClick={() => start("Send audio", () => sendVoiceConversationAudio(selectedId.trim(), { audio: audioBase64 }))}><Mic className="icon sm" />Send audio turn</button>
        <button className="btn" type="button" disabled={busy || !selectedId.trim() || !responseText.trim()} onClick={() => start("Send response", () => respondVoiceConversation(selectedId.trim(), { text: responseText.trim() }))}><ArrowRight className="icon sm" />Send response text</button>
        <button className="btn primary" type="button" disabled={busy || !selectedId.trim() || !audioBase64 || !responseText.trim()} onClick={() => start("Full conversation turn", () => runVoiceFullConversation(selectedId.trim(), { audio: audioBase64, response_text: responseText.trim() }))}><Play className="icon sm" />Run full turn</button>
      </div>
      {typeof audio === "string" && audio && (
        <audio key={audio} controls preload="none" aria-label="Conversation response audio"
          src={`data:audio/wav;base64,${audio}`} />
      )}
      <BackendResult title={resultTitle} result={resultFields ? resultWithoutAudio : result} onClose={() => setResult(null)} />
    </section>
  </>;
}
