import { advancedQueryKeys } from '../../../../api/queryKeys/advanced';
import { useEffect, useRef, useState, type CSSProperties } from 'react';
import { useMutation, useQuery, useQueryClient } from '@tanstack/react-query';
import { AlertCircle, AudioLines, Mic } from 'lucide-react';
import { enc, apiConnectionMessage, apiGetBlob as backendGetBlob, type JsonRecord, errorMessage } from '../../../../api/client';
import { readFileAsBase64 } from '../../../../api/files';
import { activeProject } from '../../../../api/projectContext';
import { asRecords } from '../../../../api/records';
import { apiGet, apiPost, EmptyState } from '../../shared';

const MAX_VOICE_UPLOAD_BYTES = 16 * 1024 * 1024;

export function VoiceWorkspace({ tab, data, query }: { tab: string; data?: Record<string, JsonRecord>; query: { isLoading: boolean; error: unknown } }) {
  const queryClient = useQueryClient();
  const [sessionId, setSessionId] = useState("");
  const [language, setLanguage] = useState("en");
  const [audioFile, setAudioFile] = useState<File | null>(null);
  const [synthesisText, setSynthesisText] = useState("");
  const [feedback, setFeedback] = useState("");
  const [latestTranscription, setLatestTranscription] = useState<JsonRecord | null>(null);
  const [latestSynthesis, setLatestSynthesis] = useState<JsonRecord | null>(null);
  const [synthesisAudioUrl, setSynthesisAudioUrl] = useState("");
  const [synthesisAudioBytes, setSynthesisAudioBytes] = useState(0);
  const [synthesisAudioLoading, setSynthesisAudioLoading] = useState(false);
  const [synthesisAudioError, setSynthesisAudioError] = useState("");
  const [isRecording, setIsRecording] = useState(false);
  const [partialTranscript, setPartialTranscript] = useState("");
  const [partialTranscriptEngine, setPartialTranscriptEngine] = useState("");
  const [recordingSeconds, setRecordingSeconds] = useState(0);
  const [recordingWaveform, setRecordingWaveform] = useState<number[]>([]);
  const [waveformLive, setWaveformLive] = useState(false);
  const captureRef = useRef<{
    recorder: MediaRecorder;
    stream: MediaStream;
    chunks: BlobPart[];
    sessionId: string;
    project: string;
    audioContext: AudioContext | null;
    analyser: AnalyserNode | null;
    clockTimer: number | null;
    waveformTimer: number | null;
    discard: boolean;
    streamId: string;
    streamSequence: number;
    streamUploadChain: Promise<void>;
    streamUploadFailed: boolean;
    partialEnabled: boolean;
    partialSampleRate: number;
    partialSequence: number;
    partialFrames: Float32Array[];
    partialFrameCount: number;
    partialUploadChain: Promise<void>;
    partialProcessor: ScriptProcessorNode | null;
    partialUploadFailed: boolean;
  } | null>(null);
  const startingRef = useRef(false);
  const mountedRef = useRef(true);
  const activeTabRef = useRef(tab);
  activeTabRef.current = tab;
  useEffect(() => { mountedRef.current = true; return () => { mountedRef.current = false; }; }, []);
  const sessions = asRecords(data?.sessions?.sessions);
  const personas = asRecords(data?.personas?.personas);
  const status = data?.status ?? {};
  const selectedSession = sessions.find((session) => String(session.id ?? "") === sessionId) ?? sessions.find((session) => session.status === "active") ?? sessions[0];
  const activeSessionId = String(selectedSession?.id ?? "");
  const project = String(selectedSession?.project ?? activeProject());
  const turnsQuery = useQuery({
    queryKey: ["voice-turns", project, activeSessionId],
    queryFn: ({ signal }) => apiGet(`/api/voice/turns?session_id=${enc(activeSessionId)}&project=${enc(project)}`, signal),
    enabled: tab === "Transcripts" && Boolean(activeSessionId),
    retry: false,
  });
  const refresh = () => queryClient.invalidateQueries({ queryKey: advancedQueryKeys.route("voice") });
  const createSession = useMutation({
    mutationFn: (targetProject: string) => apiPost("/api/voice/sessions", { project: targetProject, mode: "transcription", language: language.trim() || "en", always_listening: false }),
    onSuccess: async (result) => {
      const session = result.session as JsonRecord | undefined;
      await refresh();
      setSessionId(String(session?.id ?? ""));
      setFeedback(`Session recorded by the backend: ${String(session?.status ?? "response received")}. This does not start a microphone.`);
    },
    onError: (error) => setFeedback(apiConnectionMessage(error)),
  });
  const closeSession = useMutation({
    mutationFn: ({ id, targetProject }: { id: string; targetProject: string }) => apiPost("/api/voice/sessions/close", { session_id: id, project: targetProject }),
    onSuccess: async (result) => { await refresh(); setFeedback(`Backend session status: ${String((result.session as JsonRecord | undefined)?.status ?? "response received")}.`); },
    onError: (error) => setFeedback(apiConnectionMessage(error)),
  });
  const transcribe = useMutation({
    mutationFn: async ({ file, targetSessionId, targetProject }: { file: File; targetSessionId: string; targetProject: string }) => {
      if (!file || !targetSessionId) throw new Error("Choose an audio file and an existing voice session.");
      if (file.size > MAX_VOICE_UPLOAD_BYTES) throw new Error("Audio uploads are limited to 16 MiB. Use streamed browser recording for longer audio.");
      const audioBase64 = await readFileAsBase64(file, { read: "The selected audio file could not be read.", encode: "The selected audio file could not be read." });
      return apiPost("/api/voice/stt", { audio_base64: audioBase64, filename: file.name, project: targetProject, session_id: targetSessionId, language: language.trim() || "en", allow_fallback_stt: false });
    },
    onSuccess: async (result, variables) => {
      const transcription = result.transcription as JsonRecord | undefined;
      setLatestTranscription(transcription ?? null);
      setFeedback(`Backend transcription status: ${String(transcription?.transcript_status ?? "response received")}.`);
      setAudioFile(null);
      await refresh();
      await queryClient.invalidateQueries({ queryKey: ["voice-turns", variables.targetProject, variables.targetSessionId] });
    },
    onError: (error) => setFeedback(apiConnectionMessage(error)),
  });
  const synthesize = useMutation({
    mutationFn: (input: { project: string; sessionId: string; text: string; personaId: string }) => apiPost("/api/voice/tts", { text: input.text, project: input.project, session_id: input.sessionId, persona_id: input.personaId, voice: "local-script" }),
    onSuccess: async (result, variables) => {
      const script = result.script as JsonRecord | undefined;
      setLatestSynthesis(script ?? null);
      setFeedback(`Backend synthesis status: ${String(script?.audio_status ?? "response received")}.`);
      setSynthesisAudioError("");
      setSynthesisAudioBytes(0);
      setSynthesisAudioUrl(current => { if (current) URL.revokeObjectURL(current); return ""; });
      const audioAssetId = String(script?.audio_asset_id ?? "");
      if (audioAssetId) {
        setSynthesisAudioLoading(true);
        try {
          const assetProject = String(script?.project ?? variables.project);
          const blob = await backendGetBlob(`/api/voice/assets/${enc(audioAssetId)}/content?project=${enc(assetProject)}`);
          if (!blob.type.startsWith("audio/")) throw new Error("The backend asset is not reported as playable audio.");
          if (blob.size <= 44) throw new Error("The backend returned an empty or incomplete WAV asset.");
          const signatureBuffer = await new Promise<ArrayBuffer>((resolve, reject) => {
            const reader = new FileReader();
            reader.onload = () => reader.result instanceof ArrayBuffer ? resolve(reader.result) : reject(new Error("Could not inspect the WAV header."));
            reader.onerror = () => reject(new Error("Could not inspect the WAV header."));
            reader.readAsArrayBuffer(blob.slice(0, 4));
          });
          const signature = new Uint8Array(signatureBuffer);
          if (String.fromCharCode(...signature) !== "RIFF") throw new Error("The backend asset is not a valid WAV file.");
          if (!mountedRef.current) return;
          setSynthesisAudioBytes(blob.size);
          setSynthesisAudioUrl(URL.createObjectURL(blob));
        } catch (error) {
          setSynthesisAudioError(`Generated audio could not be loaded: ${apiConnectionMessage(error)}`);
        } finally { setSynthesisAudioLoading(false); }
      }
      setSynthesisText("");
      await refresh();
      if (variables.sessionId) await queryClient.invalidateQueries({ queryKey: ["voice-turns", variables.project, variables.sessionId] });
    },
    onError: (error) => setFeedback(apiConnectionMessage(error)),
  });
  const queryError = query.error ? apiConnectionMessage(query.error) : "";
  const turnError = turnsQuery.error ? apiConnectionMessage(turnsQuery.error) : "";
  const turns = asRecords(turnsQuery.data?.turns);
  const busy = createSession.isPending || closeSession.isPending || transcribe.isPending || synthesize.isPending;
  useEffect(() => () => { if (synthesisAudioUrl) URL.revokeObjectURL(synthesisAudioUrl); }, [synthesisAudioUrl]);
  const cancelCaptureStream = (capture: NonNullable<typeof captureRef.current>) =>
    Promise.all([capture.streamUploadChain, capture.partialUploadChain])
      .then(() => apiPost<{ status?: string; cancelled?: boolean }>("/api/voice/stream/cancel", { stream_id: capture.streamId }));
  const finishCapture = (capture: NonNullable<typeof captureRef.current>) => {
    if (capture.clockTimer !== null) window.clearInterval(capture.clockTimer);
    if (capture.waveformTimer !== null) window.clearInterval(capture.waveformTimer);
    capture.partialProcessor?.disconnect();
    if (capture.partialProcessor) capture.partialProcessor.onaudioprocess = null;
    capture.stream.getTracks().forEach(track => track.stop());
    if (capture.audioContext && capture.audioContext.state !== "closed") void capture.audioContext.close().catch(() => undefined);
    if (captureRef.current === capture) {
      captureRef.current = null;
      setIsRecording(false);
      setRecordingWaveform([]);
      setWaveformLive(false);
    }
    if (capture.discard) {
      if (capture.streamId) {
        setFeedback("Deleting the uploaded recording…");
        void cancelCaptureStream(capture)
          .then(result => setFeedback(result.cancelled ? "Recording discarded. Uploaded audio chunks were removed." : `Recording was already ${result.status ?? "being processed"}; discard could not cancel transcription.`))
          .catch(error => setFeedback(`Recording stopped locally, but uploaded audio cleanup failed: ${apiConnectionMessage(error)}`));
      } else setFeedback("Recording discarded. No audio was uploaded to the local service.");
      return;
    }
    const mimeType = capture.recorder.mimeType || "audio/webm";
    const audioBlob = new Blob(capture.chunks, { type: mimeType });
    if (!audioBlob.size) { setFeedback("The recording contained no audio data. Try recording again."); return; }
    const extension = mimeType.includes("ogg") ? "ogg" : mimeType.includes("mp4") ? "m4a" : "webm";
    const file = new File([audioBlob], `voice-recording-${new Date().toISOString().replace(/[:.]/g, "-")}.${extension}`, { type: mimeType });
    setAudioFile(file);
    // The stream finish route already persists and returns the transcript. Use
    // the batch upload only when stream setup failed or a chunk was rejected.
    if (capture.streamId) {
      setFeedback("Recording stopped. Waiting for local transcription…");
      void Promise.all([capture.streamUploadChain, capture.partialUploadChain]).then(async () => {
        if (capture.streamUploadFailed) {
          await apiPost("/api/voice/stream/cancel", { stream_id: capture.streamId }).catch(() => undefined);
          setFeedback("A recording chunk could not be uploaded. Transcribing the captured file through the local service instead…");
          transcribe.mutate({ file, targetSessionId: capture.sessionId, targetProject: capture.project });
          return;
        }
        const result = await apiPost<{
          transcription?: string; transcript_status?: string; stt_engine?: string;
          confidence?: string | number; stt_message?: string;
        }>("/api/voice/stream/finish", { stream_id: capture.streamId, speaker: "user" });
        const transcript = String(result.transcription ?? "");
        const transcriptStatus = String(result.transcript_status ?? (transcript ? "transcribed" : "unavailable"));
        setLatestTranscription({
          transcript_status: transcriptStatus,
          display_text: transcript || String(result.stt_message ?? "No transcript text returned."),
          stt_engine: String(result.stt_engine ?? "not reported"),
          confidence: result.confidence ?? "not reported",
          stt_message: String(result.stt_message ?? ""),
        });
        setFeedback(`Backend transcription status: ${transcriptStatus}.`);
        setAudioFile(null);
        await refresh();
        await queryClient.invalidateQueries({ queryKey: ["voice-turns", capture.project, capture.sessionId] });
      }).catch(error => {
        setAudioFile(file);
        setFeedback(`Local stream transcription failed: ${apiConnectionMessage(error)}. The captured recording remains available for explicit retry.`);
      });
      return;
    }
    setFeedback("Recording stopped. Sending the captured audio to the local transcription service…");
    transcribe.mutate({ file, targetSessionId: capture.sessionId, targetProject: capture.project });
  };
  useEffect(() => {
    if (tab === "Recordings") return;
    const capture = captureRef.current;
    if (!capture) return;
    capture.discard = true;
    if (capture.recorder.state === "inactive") finishCapture(capture);
    else capture.recorder.stop();
  }, [tab]);
  const startRecording = async () => {
    setFeedback("");
    if (!activeSessionId) { setFeedback("Create or select a voice session before recording."); return; }
    if (!navigator.mediaDevices?.getUserMedia || typeof MediaRecorder === "undefined") { setFeedback("This browser does not support microphone recording."); return; }
    // A second click while permission or stream setup is pending would orphan a live microphone.
    if (startingRef.current || captureRef.current) return;
    startingRef.current = true;
    let stream: MediaStream | null = null;
    let audioContext: AudioContext | null = null;
    try {
      stream = await navigator.mediaDevices.getUserMedia({ audio: { echoCancellation: true, noiseSuppression: true, autoGainControl: true } });
      if (!mountedRef.current || activeTabRef.current !== "Recordings") { stream.getTracks().forEach(track => track.stop()); return; }
      try { if (typeof AudioContext !== "undefined") audioContext = new AudioContext(); } catch { /* Recording remains usable without live analysis. */ }
      const mimeType = ["audio/webm;codecs=opus", "audio/webm", "audio/ogg;codecs=opus", "audio/mp4"].find(type => typeof MediaRecorder.isTypeSupported !== "function" || MediaRecorder.isTypeSupported(type));
      const recorder = mimeType ? new MediaRecorder(stream, { mimeType }) : new MediaRecorder(stream);
      const capture = {
        recorder, stream, chunks: [] as BlobPart[], sessionId: activeSessionId, project,
        audioContext, analyser: null as AnalyserNode | null,
        clockTimer: null as number | null, waveformTimer: null as number | null, discard: false,
        streamId: "", streamSequence: 0, streamUploadChain: Promise.resolve(), streamUploadFailed: false,
        partialEnabled: false, partialSampleRate: audioContext?.sampleRate ?? 16000,
        partialSequence: 0, partialFrames: [] as Float32Array[], partialFrameCount: 0,
        partialUploadChain: Promise.resolve(), partialProcessor: null as ScriptProcessorNode | null,
        partialUploadFailed: false,
      };
      setPartialTranscript("");
      setPartialTranscriptEngine("");
      captureRef.current = capture;
      // Open a backend stream session for incremental chunk delivery.
      try {
        const streamResult = await apiPost<{ stream_id?: string; partial_transcription?: { enabled?: boolean; engine?: string } }>("/api/voice/stream/start", {
          project: capture.project, voice_session_id: activeSessionId,
          audio_format: (mimeType ?? "audio/webm").split(";")[0]?.split("/")[1] ?? "webm",
          language: language.trim() || "en",
          enable_partial_transcription: Boolean(audioContext && typeof audioContext.createScriptProcessor === "function"),
          sample_rate: capture.partialSampleRate,
        });
        if (streamResult.stream_id) capture.streamId = streamResult.stream_id;
        capture.partialEnabled = streamResult.partial_transcription?.enabled === true && Boolean(audioContext && typeof audioContext.createScriptProcessor === "function");
        if (capture.partialEnabled) setPartialTranscriptEngine(String(streamResult.partial_transcription?.engine ?? "local STT"));
      } catch {
        // Stream session unavailable — fall back to batch upload on stop.
      }
      if (!mountedRef.current || activeTabRef.current !== "Recordings") {
        // The screen closed during setup: release the microphone and the backend stream.
        if (captureRef.current === capture) {
          capture.discard = true;
          if (capture.recorder.state === "inactive") finishCapture(capture);
          else capture.recorder.stop();
        } else if (capture.streamId) void apiPost("/api/voice/stream/cancel", { stream_id: capture.streamId }).catch(() => undefined);
        return;
      }
      recorder.ondataavailable = async event => {
        if (!event.data.size) return;
        capture.chunks.push(event.data);
        if (capture.streamId && !capture.discard) {
          capture.streamUploadChain = capture.streamUploadChain.then(async () => {
            const b64 = await readFileAsBase64(event.data, { read: "The microphone chunk could not be read.", encode: "The microphone chunk could not be read." });
            await apiPost("/api/voice/stream/chunk", { stream_id: capture.streamId, audio_base64: b64, sequence: capture.streamSequence++ });
          }).catch(() => { capture.streamUploadFailed = true; });
        }
      };
      const queuePartialPcm = (frames: Float32Array[], sampleCount: number) => {
        if (!capture.partialEnabled || !capture.streamId || !sampleCount || capture.discard) return;
        const samples = new Float32Array(sampleCount);
        let offset = 0;
        for (const frame of frames) { samples.set(frame, offset); offset += frame.length; }
        const pcm = new Int16Array(samples.length);
        for (let index = 0; index < samples.length; index++) {
          const value = Math.max(-1, Math.min(1, samples[index] ?? 0));
          pcm[index] = value < 0 ? Math.round(value * 32768) : Math.round(value * 32767);
        }
        const bytes = new Uint8Array(pcm.buffer);
        let binary = "";
        for (let index = 0; index < bytes.length; index += 0x8000) {
          binary += String.fromCharCode(...bytes.subarray(index, Math.min(index + 0x8000, bytes.length)));
        }
        const sequence = capture.partialSequence++;
        capture.partialUploadChain = capture.partialUploadChain.then(async () => {
          const result = await apiPost<JsonRecord>("/api/voice/stream/chunk", {
            stream_id: capture.streamId,
            partial_audio_base64: btoa(binary),
            partial_sequence: sequence,
          });
          if (captureRef.current === capture && String(result.partial_transcription_engine ?? "") === "vosk") {
            setPartialTranscript(String(result.partial_transcript ?? ""));
          }
        }).catch(() => { capture.partialUploadFailed = true; });
      };
      const flushPartialPcm = () => {
        if (!capture.partialEnabled || capture.discard) return;
        const frames = capture.partialFrames;
        const sampleCount = capture.partialFrameCount;
        capture.partialFrames = [];
        capture.partialFrameCount = 0;
        queuePartialPcm(frames, sampleCount);
      };
      recorder.onstop = () => {
        capture.partialProcessor?.disconnect();
        if (capture.partialProcessor) capture.partialProcessor.onaudioprocess = null;
        flushPartialPcm();
        finishCapture(capture);
      };
      recorder.onerror = () => { capture.discard = true; setFeedback("The browser could not continue recording. No audio was uploaded."); if (recorder.state !== "inactive") recorder.stop(); else finishCapture(capture); };
      recorder.start(1000);
      setRecordingSeconds(0);
      setRecordingWaveform([18, 35, 54, 32, 46, 24, 59, 42, 28, 51, 36, 62, 31, 45, 22, 53, 39, 60, 29, 47, 34, 57, 25, 44, 33, 61, 39, 50, 27, 46, 32, 55]);
      setIsRecording(true);
      setFeedback(capture.streamId
        ? "Recording from this browser microphone. Audio chunks are sent to the local service while recording; transcription starts when you stop."
        : "Recording from this browser microphone. The stream service is unavailable, so the recording stays in this browser until you stop and is then uploaded for local transcription.");
      capture.clockTimer = window.setInterval(() => setRecordingSeconds(value => value + 1), 1000);
      try {
        if (audioContext) {
          const source = audioContext.createMediaStreamSource(stream);
          capture.analyser = audioContext.createAnalyser();
          capture.analyser.fftSize = 128;
          source.connect(capture.analyser);
          if (capture.partialEnabled) {
            capture.partialProcessor = audioContext.createScriptProcessor(4096, 1, 1);
            capture.partialProcessor.onaudioprocess = event => {
              if (capture.discard) return;
              const frame = event.inputBuffer.getChannelData(0).slice();
              capture.partialFrames.push(frame);
              capture.partialFrameCount += frame.length;
              if (capture.partialFrameCount >= capture.partialSampleRate / 2) flushPartialPcm();
              event.outputBuffer.getChannelData(0).fill(0);
            };
            source.connect(capture.partialProcessor);
            capture.partialProcessor.connect(audioContext.destination);
          }
          const samples = new Uint8Array(capture.analyser.fftSize);
          capture.waveformTimer = window.setInterval(() => {
            if (!capture.analyser) return;
            capture.analyser.getByteTimeDomainData(samples);
            const levels = Array.from({ length: 32 }, (_, index) => {
              const offset = Math.floor(index * samples.length / 32);
              const amplitude = Math.abs((samples[offset] ?? 128) - 128) / 128;
              return Math.round(12 + Math.min(1, amplitude * 3) * 48);
            });
            setRecordingWaveform(levels);
            setWaveformLive(true);
          }, 90);
        }
      } catch {
        // Capture still works if audio-level visualization is unavailable.
      }
    } catch (error) {
      stream?.getTracks().forEach(track => track.stop());
      // A failure after setup (e.g. recorder.start) must release the audio context and the backend stream.
      if (audioContext && audioContext.state !== "closed") void audioContext.close().catch(() => undefined);
      const openedStreamId = captureRef.current?.streamId;
      if (openedStreamId) void apiPost("/api/voice/stream/cancel", { stream_id: openedStreamId }).catch(() => undefined);
      const reason = error instanceof DOMException && error.name === "NotAllowedError" ? "Microphone permission was denied. Allow microphone access in your browser to record." : errorMessage(error, "Microphone capture could not start.");
      captureRef.current = null;
      setFeedback(reason);
    } finally {
      startingRef.current = false;
    }
  };
  const stopRecording = (discard = false) => {
    const capture = captureRef.current;
    if (!capture) return;
    capture.discard = discard;
    if (discard) setFeedback("Discarding recording and any uploaded audio…");
    if (capture.recorder.state === "inactive") finishCapture(capture);
    else capture.recorder.stop();
  };
  useEffect(() => () => {
    const capture = captureRef.current;
    if (!capture) return;
    capture.discard = true;
    if (capture.streamId) void cancelCaptureStream(capture).catch(() => undefined);
    if (capture.clockTimer !== null) window.clearInterval(capture.clockTimer);
    if (capture.waveformTimer !== null) window.clearInterval(capture.waveformTimer);
    capture.recorder.onstop = null;
    capture.partialProcessor?.disconnect();
    if (capture.partialProcessor) capture.partialProcessor.onaudioprocess = null;
    if (capture.recorder.state !== "inactive") { try { capture.recorder.stop(); } catch { /* The device may already have stopped. */ } }
    capture.stream.getTracks().forEach(track => track.stop());
    if (capture.audioContext && capture.audioContext.state !== "closed") void capture.audioContext.close().catch(() => undefined);
    captureRef.current = null;
  }, []);

  const loadingNotice = query.isLoading && <section className="p-card" role="status"><p className="caption">Loading voice sessions and local runtime status…</p></section>;
  const feedbackNotice = feedback && <p className="caption" role={createSession.isError || closeSession.isError || transcribe.isError || synthesize.isError ? "alert" : "status"}>{feedback}</p>;
  const transcriptionResult = latestTranscription && <article className="p-record-section"><h4>Backend transcription result</h4><p className="caption">Status: {String(latestTranscription.transcript_status ?? "unreported")} · engine: {String(latestTranscription.stt_engine ?? "unreported")} · confidence: {String(latestTranscription.confidence ?? "unreported")}</p><p>{String(latestTranscription.display_text ?? "No transcript text returned.")}</p>{typeof latestTranscription.stt_message === "string" && latestTranscription.stt_message && <p className="caption">{latestTranscription.stt_message}</p>}{Array.isArray(latestTranscription.warnings) && <p className="caption">{latestTranscription.warnings.map(String).join(" · ")}</p>}</article>;

  if (tab === "Recordings") return <>
    {loadingNotice}
    <section className="p-card voice-session-card">
      {queryError && <p className="p-note voice-query-status" role="alert"><AlertCircle className="icon sm" aria-hidden="true" />{queryError}</p>}
      <div className="p-voice-hero">
        <div className="p-record-circle"><Mic className="icon xl" aria-hidden="true" /></div>
        <span className="p-eyebrow">Voice workspace</span>
        <h2>Your ideas, captured clearly.</h2>
        <p>Start a recording, then review an accurate transcript before using it in a conversation.</p>
        <div className={`p-wave${isRecording ? " is-recording" : ""}`} aria-hidden="true">{Array.from({ length: 47 }, (_, index) => {
          const measuredHeight = recordingWaveform[index % Math.max(1, recordingWaveform.length)];
          const idleHeight = 15 + (index * 19 + index * index * 3) % 66;
          return <span key={index} style={{ "--wave-height": `${isRecording && measuredHeight ? measuredHeight : idleHeight}px`, "--wave-delay": `${(index % 11) * -0.08}s` } as CSSProperties} />;
        })}</div>
        <div className="row" style={{ justifyContent: "center" }}>
          {isRecording
            ? <><button type="button" className="btn primary" onClick={() => stopRecording(false)}><AudioLines className="icon sm" aria-hidden="true" />Stop and transcribe</button><button type="button" className="btn" onClick={() => stopRecording(true)}>Discard recording</button></>
            : <><button type="button" className="btn primary" disabled={busy || !activeSessionId} title={!activeSessionId ? "Create a voice session first." : undefined} onClick={() => void startRecording()}><Mic className="icon sm" aria-hidden="true" />{busy ? "Preparing…" : "Start recording"}</button><button type="button" className="btn" disabled={busy || isRecording || !language.trim()} onClick={() => { setFeedback(""); createSession.mutate(activeProject()); }}>{createSession.isPending ? "Creating session…" : "New session"}</button></>
          }
        </div>
        {isRecording && partialTranscriptEngine && <section className="p-record-section voice-partial-transcript" role="status" aria-live="polite" aria-label={`Live transcript from ${partialTranscriptEngine}`}>
          <div className="row between"><strong>Live transcript</strong><span className="caption">{partialTranscriptEngine}</span></div>
          <p>{partialTranscript || "Listening…"}</p>
        </section>}
        <span className="voice-idle-time" aria-live="polite">{`${String(Math.floor(recordingSeconds / 60)).padStart(2, "0")}:${String(recordingSeconds % 60).padStart(2, "0")}`}</span>
        <small className="p-subtext">{waveformLive ? "Waveform shows the live microphone level." : "Waveform is a visual animation, not live microphone input."}</small>
      </div>
      {transcriptionResult}
      {feedbackNotice}
    </section>
  </>;

  return <div className="p-record-sections">
    {loadingNotice}
    <section className={`p-card${tab === "Recordings" ? " voice-session-card" : ""}`}>
      <div className="p-card-heading"><h3>{tab === "Voice settings" ? "Local voice runtime" : tab === "Transcripts" ? "Voice transcript" : "Voice sessions"}</h3><span className="p-fixture">{String(status.runtime ?? "runtime status unavailable")}</span></div>
      {queryError && <p className="p-note voice-query-status" role="alert"><AlertCircle className="icon sm" aria-hidden="true" />{queryError}</p>}
      <p className="caption">{String(status.privacy_boundary ?? "Voice data handling is reported by the backend.")}</p>
      <p className="caption"><strong>Microphone capture:</strong> {String(status.microphone_control ?? "not reported")}. Incremental audio chunks are sent via <code>/api/voice/stream/start</code> → <code>/chunk</code> → <code>/finish</code>.</p>
      <div className="p-record-section"><label className="demo-form-field">Voice session<select className="select" value={activeSessionId} onChange={(event) => setSessionId(event.target.value)} aria-label="Voice session">
        {!sessions.length && <option value="">{query.isLoading ? "Loading sessions…" : query.error ? "Sessions unavailable" : "No sessions"}</option>}{sessions.map((session, index) => <option key={String(session.id ?? index)} value={String(session.id ?? "")}>{String(session.id ?? "Session").slice(0, 12)} · {String(session.mode ?? "mode unavailable")} · {String(session.status ?? "unknown")}</option>)}
      </select></label>
      <label className="demo-form-field">Language<input className="input" value={language} onChange={(event) => setLanguage(event.target.value)} maxLength={20} /></label>
      <button type="button" className="btn" disabled={busy || !language.trim()} onClick={() => { setFeedback(""); createSession.mutate(activeProject()); }}>{createSession.isPending ? "Creating session…" : "Create transcription session"}</button>
      {selectedSession?.status === "active" && <button type="button" className="btn section-space" disabled={busy} onClick={() => { setFeedback(""); closeSession.mutate({ id: activeSessionId, targetProject: project }); }}>{closeSession.isPending ? "Closing…" : "Close session"}</button>}
      {tab === "Transcripts" && <><label className="demo-form-field section-space">Audio file<input aria-label="Choose audio file" className="input" type="file" accept="audio/*,.webm,.ogg,.wav,.mp4,.m4a" disabled={transcribe.isPending} onChange={(event) => {
        const file = event.currentTarget.files?.[0] ?? null;
        if (file && file.size > MAX_VOICE_UPLOAD_BYTES) {
          event.currentTarget.value = "";
          setAudioFile(null);
          setFeedback("Audio uploads are limited to 16 MiB. Use streamed browser recording for longer audio.");
          return;
        }
        setFeedback("");
        setAudioFile(file);
      }} /></label>{audioFile && <p className="caption">Selected: {audioFile.name} · {audioFile.size.toLocaleString()} bytes</p>}<button type="button" className="btn" disabled={!audioFile || !activeSessionId || busy} onClick={() => { if (!audioFile || !activeSessionId) return; setFeedback(""); transcribe.mutate({ file: audioFile, targetSessionId: activeSessionId, targetProject: project }); }}>{transcribe.isPending ? "Uploading and transcribing…" : "Upload and transcribe"}</button></>}
      {tab === "Transcripts" && transcriptionResult}
      </div>
      {sessions.length > 0 && <div className="p-record-sections"><h4>Backend session history</h4>{sessions.map((session, index) => <article className="p-record-section" key={String(session.id ?? index)}><strong>{String(session.mode ?? "Voice session")} · {String(session.status ?? "unknown")}</strong><p className="caption">{String(session.created_at ?? "")} · language {String(session.language ?? "unreported")} · {String(session.id ?? "")}</p></article>)}</div>}
    </section>

    {tab === "Transcripts" && <section className="p-card"><div className="p-card-heading"><h3>Session turns</h3><span className="p-fixture">{turns.length} backend turns</span></div>{turnError && <p className="caption" role="alert">{turnError}</p>}{turnsQuery.isLoading && <p className="caption" role="status">Loading turns…</p>}{!turnError && !turnsQuery.isLoading && !turns.length && <EmptyState icon={AudioLines} title="No transcript turns" detail="Choose a session or upload audio to a transcription session." />}{turns.map((turn, index) => { const metadata = turn.metadata && typeof turn.metadata === "object" ? turn.metadata as JsonRecord : {}; const stt = metadata.stt && typeof metadata.stt === "object" ? metadata.stt as JsonRecord : {}; return <article className="p-record-section" key={String(turn.id ?? index)}><div className="row between"><strong>{String(turn.speaker ?? turn.role ?? "speaker")}</strong><span className="caption">{String(turn.created_at ?? "")}</span></div><p>{String(turn.text ?? "")}</p><p className="caption">{String(turn.role ?? "turn")} · {turn.is_final === true ? "final" : "partial"}{stt.status ? ` · STT ${String(stt.status)} (${String(stt.provider ?? "engine unavailable")})` : ""}{turn.audio_asset_id ? ` · audio asset ${String(turn.audio_asset_id)}` : ""}</p></article>; })}</section>}

    {tab === "Voice settings" && <section className="p-card"><div className="p-card-heading"><h3>Local speech synthesis</h3></div><p className="caption">Generated WAV audio is stored in the local media library and can be played here. No external TTS provider is called.</p>{personas.length > 0 && <p className="caption">Available backend personas: {personas.map((persona) => String(persona.name ?? persona.id)).join(", ")}</p>}<label className="demo-form-field">Text to synthesize<textarea className="input" rows={3} value={synthesisText} onChange={(event) => setSynthesisText(event.target.value)} maxLength={5000} /></label><button type="button" className="btn primary" disabled={!synthesisText.trim() || busy} onClick={() => { setFeedback(""); synthesize.mutate({ project, sessionId: activeSessionId, text: synthesisText.trim(), personaId: String(selectedSession?.persona_id ?? "") }); }}>{synthesize.isPending ? "Generating local audio…" : "Generate local speech artifact"}</button>{latestSynthesis && <article className="p-record-section section-space"><h4>Backend synthesis artifact</h4><p className="caption">{String(latestSynthesis.audio_status ?? "status unavailable")} · {String(latestSynthesis.engine ?? "engine unavailable")} · {String(latestSynthesis.audio_mime_type ?? "type unavailable")} · asset {String(latestSynthesis.audio_asset_id ?? "ID unavailable")}</p><p className="caption">{String(latestSynthesis.privacy_boundary ?? "")}</p>{synthesisAudioLoading && <p role="status" className="caption">Loading the authenticated local WAV asset…</p>}{synthesisAudioError && <p role="alert" className="caption">{synthesisAudioError}</p>}{synthesisAudioUrl && <div className="voice-generated-audio"><audio controls preload="metadata" src={synthesisAudioUrl} aria-label="Generated local voice audio" data-audio-bytes={synthesisAudioBytes}/><a className="btn sm" href={synthesisAudioUrl} download={`openagent-voice-${String(latestSynthesis.audio_asset_id ?? "audio")}.wav`}>Download WAV</a></div>}</article>}</section>}

    {feedbackNotice}
  </div>;
}






