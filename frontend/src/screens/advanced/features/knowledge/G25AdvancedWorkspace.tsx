import { Fragment, useRef, useState, type FormEvent } from "react";
import { useMutation, useQueryClient } from "@tanstack/react-query";
import { Activity, ArrowRight, FileClock, FileText, Plus, Layers3, Network, Search as SearchIcon, Sparkles, Upload } from "lucide-react";
import { analyzeG25Document, analyzeG25Reasoning, apiConnectionMessage, createG25GraphEdge, createG25GraphNode, createG25MemorySession, createG25ReasoningChain, findG25GraphPaths, getG25Document, getG25MemoryHistory, getG25RagContext, getG25ReasoningChain, indexG25Rag, queryG25Graph, searchG25Rag, storeG25Memory, uploadG25Document, type JsonRecord, errorMessage } from "../../../../api/client";
import { asRecord } from "../../../../api/records";
import { readFileAsBase64 } from "../../../../api/files";
import { rowsOf, BackendResult, EmptyState } from '../../shared';

export function G25AdvancedWorkspace({ tab, data, query: lq }: { tab: string; data?: Record<string, JsonRecord>; query: { isLoading: boolean; error: unknown } }) {
  const client = useQueryClient();
  const activeTab = useRef(tab);
  activeTab.current = tab;
  const [error, setError] = useState("");
  const [feedback, setFeedback] = useState("");
  const [result, setResult] = useState<unknown>(null);
  const [resultTitle, setResultTitle] = useState("");
  // The last action's message and result belong to the tab it ran on.
  const [messageTab, setMessageTab] = useState(tab);
  if (messageTab !== tab) { setMessageTab(tab); setFeedback(""); setError(""); setResult(null); setResultTitle(""); }
  const [uploadName, setUploadName] = useState("");
  const [uploadContent, setUploadContent] = useState("");
  const uploadSelection = useRef(0);
  const [nodeLabel, setNodeLabel] = useState("");
  const [nodeProperties, setNodeProperties] = useState("");
  const [edgeSource, setEdgeSource] = useState("");
  const [edgeTarget, setEdgeTarget] = useState("");
  const [edgeRelationship, setEdgeRelationship] = useState("");
  const [graphQuery, setGraphQuery] = useState("");
  const [pathStart, setPathStart] = useState("");
  const [pathEnd, setPathEnd] = useState("");
  const [ragDocId, setRagDocId] = useState("");
  const [ragQuery, setRagQuery] = useState("");
  const [reasoningTopic, setReasoningTopic] = useState("");
  const [reasoningText, setReasoningText] = useState("");
  const [chainId, setChainId] = useState("");
  const [sessionId, setSessionId] = useState("");
  const [memoryRole, setMemoryRole] = useState("user");
  const [memoryContent, setMemoryContent] = useState("");

  const documents = rowsOf(data?.documents, "documents", "items");

  const run = useMutation({
    mutationFn: async ({ title, operation, startedOn }: { title: string; operation: () => Promise<unknown>; startedOn: string }) => ({ title, value: await operation(), startedOn }),
    onSuccess: async ({ title, value, startedOn }) => {
      const returned = asRecord(value);
      if (title === "Document upload" && typeof returned.document_id === "string") setRagDocId(returned.document_id);
      if (title === "Reasoning chain" && typeof returned.chain_id === "string") setChainId(returned.chain_id);
      if (title === "Create node" && typeof returned.id === "string") {
        if (!edgeSource.trim()) setEdgeSource(returned.id);
        else if (!edgeTarget.trim() && returned.id !== edgeSource) setEdgeTarget(returned.id);
      }
      if (startedOn === activeTab.current) {
        setError(""); setResultTitle(title); setResult(value); setFeedback(`${title}: done.`);
      }
      await client.invalidateQueries({ queryKey: ["advanced-screen", "g25advanced"] });
    },
    onError: (cause, variables) => {
      if (variables.startedOn !== activeTab.current) return;
      setFeedback(""); setResult(null); setError(apiConnectionMessage(cause));
    },
  });
  const start = (title: string, operation: () => Promise<unknown>) => { setError(""); setFeedback(""); run.mutate({ title, operation, startedOn: tab }); };
  const busy = run.isPending;
  const notices = <>{error && <p className="caption" role="alert">{error}</p>}{feedback && <p className="caption" role="status">{feedback}</p>}</>;

  if (tab === "Knowledge graph") return <Fragment key={tab}>
    <section className="p-card">
      <div className="p-card-heading"><h3>Knowledge graph nodes and edges</h3></div>
      <form onSubmit={(event: FormEvent) => { event.preventDefault(); let properties: JsonRecord = {}; if (nodeProperties.trim()) { try { const parsed: unknown = JSON.parse(nodeProperties); if (!parsed || typeof parsed !== "object" || Array.isArray(parsed)) throw new Error("Properties must be a JSON object."); properties = parsed as JsonRecord; } catch (cause) { setFeedback(""); setError(errorMessage(cause, "Properties must be valid JSON.")); return; } } start("Create node", () => createG25GraphNode({ label: nodeLabel.trim(), properties })); }}>
        <label className="demo-form-field">Node label<input className="input" value={nodeLabel} onChange={event => setNodeLabel(event.target.value)} required /></label>
        <label className="demo-form-field">Properties (JSON object, optional)<textarea className="input" rows={3} value={nodeProperties} onChange={event => setNodeProperties(event.target.value)} placeholder='{"source": "manual"}' /></label>
        <button className="btn primary" disabled={busy || !nodeLabel.trim()}><Plus className="icon sm" />Create node</button>
      </form>
      <form onSubmit={(event: FormEvent) => { event.preventDefault(); start("Create edge", () => createG25GraphEdge({ source_id: edgeSource.trim(), target_id: edgeTarget.trim(), relationship: edgeRelationship.trim() })); }} style={{ marginTop: 16 }}>
        <label className="demo-form-field">Source node id<input className="input" value={edgeSource} onChange={event => setEdgeSource(event.target.value)} required /></label>
        <label className="demo-form-field">Target node id<input className="input" value={edgeTarget} onChange={event => setEdgeTarget(event.target.value)} required /></label>
        <label className="demo-form-field">Relationship<input className="input" value={edgeRelationship} onChange={event => setEdgeRelationship(event.target.value)} required /></label>
        <button className="btn" disabled={busy || !edgeSource.trim() || !edgeTarget.trim() || !edgeRelationship.trim()}><Network className="icon sm" />Create edge</button>
      </form>
    </section>
    <section className="p-card">
      <div className="p-card-heading"><h3>Query the graph</h3></div>
      <form onSubmit={(event: FormEvent) => { event.preventDefault(); start("Graph query", () => queryG25Graph(graphQuery.trim())); }}>
        <label className="demo-form-field">Query<input className="input" value={graphQuery} onChange={event => setGraphQuery(event.target.value)} placeholder="Search nodes and relationships" required /></label>
        <button className="btn primary" disabled={busy || !graphQuery.trim()}><SearchIcon className="icon sm" />Run query</button>
      </form>
      <form onSubmit={(event: FormEvent) => { event.preventDefault(); start("Graph paths", () => findG25GraphPaths(pathStart.trim(), pathEnd.trim())); }} style={{ marginTop: 16 }}>
        <label className="demo-form-field">Path start label<input className="input" value={pathStart} onChange={event => setPathStart(event.target.value)} required /></label>
        <label className="demo-form-field">Path end label<input className="input" value={pathEnd} onChange={event => setPathEnd(event.target.value)} required /></label>
        <button className="btn" disabled={busy || !pathStart.trim() || !pathEnd.trim()}><ArrowRight className="icon sm" />Find paths</button>
      </form>
      {notices}
      <BackendResult title={resultTitle} result={result} onClose={() => setResult(null)} />
    </section>
  </Fragment>;

  if (tab === "RAG") return <section key={tab} className="p-card">
    <div className="p-card-heading"><h3>Retrieval index and search</h3><span className="p-fixture">Kept across restarts</span></div>
    <p className="muted small">Uploaded documents and indexed document IDs are saved locally. Search embeddings are rebuilt from the saved text after a restart.</p>
    <form onSubmit={(event: FormEvent) => { event.preventDefault(); start("Index document", () => indexG25Rag({ doc_id: ragDocId.trim() })); }}>
      <label className="demo-form-field">Document id<input className="input" list="g25-rag-documents" value={ragDocId} onChange={event => setRagDocId(event.target.value)} required /></label>
      <datalist id="g25-rag-documents">{documents.map((document, index) => <option key={String(document.id ?? index)} value={String(document.id ?? "")}>{String(document.filename ?? document.name ?? "")}</option>)}</datalist>
      <p className="caption">The backend chunks the stored document, so no text is pasted here.</p>
      <button className="btn primary" disabled={busy || !ragDocId.trim()}><Layers3 className="icon sm" />Index document</button>
    </form>
    <form onSubmit={(event: FormEvent) => { event.preventDefault(); start("Retrieval search", () => searchG25Rag({ query: ragQuery.trim() })); }} style={{ marginTop: 16 }}>
      <label className="demo-form-field">Search query<input className="input" value={ragQuery} onChange={event => setRagQuery(event.target.value)} required /></label>
      <div className="row" style={{ gap: 8 }}>
        <button className="btn primary" disabled={busy || !ragQuery.trim()}><SearchIcon className="icon sm" />Search index</button>
        <button className="btn" type="button" disabled={busy || !ragQuery.trim() || !ragDocId.trim()} onClick={() => start("Retrieval context", () => getG25RagContext(ragDocId.trim(), ragQuery.trim()))}><FileText className="icon sm" />Get document context</button>
      </div>
    </form>
    {notices}
    <BackendResult title={resultTitle} result={result} onClose={() => setResult(null)} />
  </section>;

  if (tab === "Reasoning") return <section key={tab} className="p-card">
    <div className="p-card-heading"><h3>Reasoning chains</h3><span className="p-fixture">Chains kept across restarts</span></div>
    <p className="muted small">Saved chain IDs remain available after restart. Text analysis runs on demand and is not saved as a chain.</p>
    <form onSubmit={(event: FormEvent) => { event.preventDefault(); start("Reasoning chain", () => createG25ReasoningChain({ topic: reasoningTopic.trim() })); }}>
      <label className="demo-form-field">Chain topic<input className="input" value={reasoningTopic} onChange={event => setReasoningTopic(event.target.value)} required /></label>
      <button className="btn primary" disabled={busy || !reasoningTopic.trim()}><Sparkles className="icon sm" />Create chain</button>
    </form>
    <form onSubmit={(event: FormEvent) => { event.preventDefault(); start("Reasoning analysis", () => analyzeG25Reasoning({ text: reasoningText.trim() })); }} style={{ marginTop: 16 }}>
      <label className="demo-form-field">Text to analyse<textarea className="input" rows={5} value={reasoningText} onChange={event => setReasoningText(event.target.value)} required /></label>
      <button className="btn" disabled={busy || !reasoningText.trim()}><Activity className="icon sm" />Analyse text</button>
    </form>
    <form onSubmit={(event: FormEvent) => { event.preventDefault(); start("Reasoning chain detail", () => getG25ReasoningChain(chainId.trim())); }} style={{ marginTop: 16 }}>
      <label className="demo-form-field">Chain id<input className="input" value={chainId} onChange={event => setChainId(event.target.value)} required /></label>
      <button className="btn" disabled={busy || !chainId.trim()}><SearchIcon className="icon sm" />Load chain</button>
    </form>
    {notices}
    <BackendResult title={resultTitle} result={result} onClose={() => setResult(null)} />
  </section>;

  if (tab === "Memory") return <section key={tab} className="p-card">
    <div className="p-card-heading"><h3>Semantic memory sessions</h3><span className="p-fixture">Kept across restarts</span><button className="btn sm primary" type="button" disabled={busy} onClick={() => start("Memory session", async () => { const created = await createG25MemorySession(); const id = created.session_id ?? (created.session as JsonRecord | undefined)?.id ?? created.id; if (typeof id === "string") setSessionId(id); return created; })}><Plus className="icon sm" />Create session</button></div>
    <label className="demo-form-field">Session id<input className="input" value={sessionId} onChange={event => setSessionId(event.target.value)} /></label>
    <form onSubmit={(event: FormEvent) => { event.preventDefault(); start("Store memory", () => storeG25Memory({ session_id: sessionId.trim(), role: memoryRole, content: memoryContent.trim() })); }}>
      <label className="demo-form-field">Role<select className="select" value={memoryRole} onChange={event => setMemoryRole(event.target.value)}><option value="user">user</option><option value="assistant">assistant</option><option value="system">system</option></select></label>
      <label className="demo-form-field">Content<textarea className="input" rows={4} value={memoryContent} onChange={event => setMemoryContent(event.target.value)} required /></label>
      <div className="row" style={{ gap: 8 }}>
        <button className="btn primary" disabled={busy || !sessionId.trim() || !memoryContent.trim()}><Plus className="icon sm" />Store entry</button>
        <button className="btn" type="button" disabled={busy || !sessionId.trim()} onClick={() => start("Memory history", () => getG25MemoryHistory(sessionId.trim()))}><FileClock className="icon sm" />Load history</button>
      </div>
    </form>
    {notices}
    <BackendResult title={resultTitle} result={result} onClose={() => setResult(null)} />
  </section>;

  // Documents tab (default)
  return <section key={tab} className="p-card">
    <div className="p-card-heading"><h3>Documents</h3></div>
    <form onSubmit={(event: FormEvent) => { event.preventDefault(); start("Document upload", () => uploadG25Document({ filename: uploadName.trim(), content: uploadContent })); }}>
      <label className="demo-form-field">File<input className="input" type="file" onChange={async event => {
        const selection = ++uploadSelection.current;
        const file = event.target.files?.[0];
        setUploadContent(""); setUploadName("");
        if (!file) return;
        setError(""); setFeedback("");
        try {
          const content = await readFileAsBase64(file, { read: "The selected file could not be read.", encode: "The selected file could not be encoded." });
          if (selection !== uploadSelection.current) return;
          setUploadContent(content); setUploadName(file.name);
        } catch (cause) {
          if (selection !== uploadSelection.current) return;
          setError(errorMessage(cause, "The selected file could not be read."));
        }
      }} /></label>
      <label className="demo-form-field">Filename<input className="input" value={uploadName} onChange={event => setUploadName(event.target.value)} required /></label>
      <button className="btn primary" disabled={busy || !uploadName.trim() || !uploadContent}><Upload className="icon sm" />Upload document</button>
    </form>
    {notices}
    {lq.isLoading ? <p className="caption" role="status">Loading documents…</p>
      : Boolean(lq.error) ? <p className="caption" role="alert">{apiConnectionMessage(lq.error)}</p>
        : documents.length === 0 ? <EmptyState icon={FileText} title="No documents" detail="Upload a document to index and analyse it." />
          : <div className="p-list">{documents.map((document, index) => { const id = String(document.id ?? ""); return <article className="p-list-row" key={id || index}>
              <span className="square-icon sm"><FileText className="icon sm" aria-hidden="true" /></span>
              <div className="flex1"><strong>{String(document.filename ?? document.name ?? (id || "Document"))}</strong><small className="muted">{String(document.status ?? document.created_at ?? "")}</small></div>
              <button className="btn sm" type="button" disabled={busy || !id} onClick={() => start("Document detail", () => getG25Document(id))}>Open</button>
              <button className="btn sm" type="button" disabled={busy || !id} onClick={() => start("Document analysis", () => analyzeG25Document(id))}>Analyse</button>
            </article>; })}</div>}
    <BackendResult title={resultTitle} result={result} onClose={() => setResult(null)} />
  </section>;
}
