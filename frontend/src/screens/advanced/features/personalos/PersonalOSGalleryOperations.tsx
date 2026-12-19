import { advancedQueryKeys } from '../../../../api/queryKeys/advanced';
import { useState, type FormEvent } from "react";
import { useMutation, useQueryClient } from "@tanstack/react-query";
import { FileClock, FileDown, Image, Plus, Layers3, Upload } from "lucide-react";
import { addPersonalOsGalleryAsset, apiConnectionMessage, exportPersonalOsBundle, importPersonalOsBundle, listPersonalOsCompares, setPersonalOsGalleryFavorite, startPersonalOsCompare, votePersonalOsCompare, type JsonRecord } from "../../../../api/client";
import { rowsOf } from '../../shared';

export function PersonalOSGalleryOperations({ gallery }: { gallery: JsonRecord[] }) {
  const client = useQueryClient();
  const [title, setTitle] = useState("");
  const [mediaType, setMediaType] = useState("image");
  const [sourcePath, setSourcePath] = useState("");
  const [tags, setTags] = useState("");
  const [prompt, setPrompt] = useState("");
  const [leftOutput, setLeftOutput] = useState("");
  const [rightOutput, setRightOutput] = useState("");
  const [compares, setCompares] = useState<JsonRecord[] | null>(null);
  const [importText, setImportText] = useState("");
  const [exportSummary, setExportSummary] = useState<string>("");
  const [error, setError] = useState("");
  const [feedback, setFeedback] = useState("");

  const refresh = () => client.invalidateQueries({ queryKey: advancedQueryKeys.route("personalos") });
  const run = useMutation({
    mutationFn: async ({ message, operation }: { message: string; operation: () => Promise<unknown> }) => ({ message, value: await operation() }),
    onSuccess: async ({ message }) => { setError(""); setFeedback(message); await refresh(); },
    onError: cause => { setFeedback(""); setError(apiConnectionMessage(cause)); },
  });
  const loadCompares = useMutation({
    mutationFn: () => listPersonalOsCompares(),
    onSuccess: payload => { setError(""); setFeedback(""); setCompares(rowsOf(payload, "compares", "items")); },
    onError: cause => { setCompares(null); setFeedback(""); setError(apiConnectionMessage(cause)); },
  });
  const loadExport = useMutation({
    mutationFn: () => exportPersonalOsBundle(),
    onSuccess: payload => {
      setError(""); setFeedback("");
      const counts = Object.entries(payload)
        .filter(([, value]) => Array.isArray(value))
        .map(([key, value]) => `${key}: ${(value as unknown[]).length}`);
      setExportSummary(counts.length ? counts.join(" · ") : "The backend returned no record collections.");
    },
    onError: cause => { setExportSummary(""); setFeedback(""); setError(apiConnectionMessage(cause)); },
  });
  const start = (message: string, operation: () => Promise<unknown>, onDone?: () => void) => { setError(""); setFeedback(""); run.mutate({ message, operation }, { onSuccess: () => onDone?.() }); };
  const busy = run.isPending || loadCompares.isPending || loadExport.isPending;

  return <>
    <section className="p-card">
      <div className="p-card-heading"><h3>Save a gallery item</h3></div>
      <p className="muted small">The item is stored against this project. Favourites can be switched on and off per item below.</p>
      <form onSubmit={(formEvent: FormEvent) => {
        formEvent.preventDefault();
        if (!title.trim()) return;
        start("Gallery item saved by Personal OS.", () => addPersonalOsGalleryAsset({
          title: title.trim(),
          media_type: mediaType,
          ...(sourcePath.trim() ? { source_path: sourcePath.trim() } : {}),
          ...(tags.trim() ? { tags: tags.split(",").map(part => part.trim()).filter(Boolean) } : {}),
        }), () => { setTitle(""); setSourcePath(""); setTags(""); });
      }}>
        <label className="demo-form-field">Title<input className="input" value={title} onChange={event => setTitle(event.target.value)} required maxLength={160} /></label>
        <label className="demo-form-field">Media type<select className="select" value={mediaType} onChange={event => setMediaType(event.target.value)}>
          <option value="image">image</option><option value="audio">audio</option><option value="video">video</option><option value="document">document</option>
        </select></label>
        <label className="demo-form-field">Source path (optional)<input className="input" value={sourcePath} onChange={event => setSourcePath(event.target.value)} placeholder="Local path the backend can read" /></label>
        <label className="demo-form-field">Tags, comma separated (optional)<input className="input" value={tags} onChange={event => setTags(event.target.value)} /></label>
        <button className="btn primary" type="submit" disabled={busy || !title.trim()}><Plus className="icon sm" aria-hidden="true" />Save item</button>
      </form>
    </section>

    <section className="p-card">
      <div className="p-card-heading"><h3>Favourites</h3><span className="p-fixture">{gallery.length} items</span></div>
      {!gallery.length ? <p className="caption">No gallery items to mark.</p>
        : <ul className="p-list">{gallery.map((item, index) => {
            const id = String(item.id ?? "");
            const isFavourite = item.favorite === true;
            return <li className="p-list-row" key={id || index}>
              <span className="square-icon sm"><Image className="icon sm" aria-hidden="true" /></span>
              <div className="flex1"><strong>{String(item.title ?? item.name ?? "Item")}</strong><small className="muted">{String(item.media_type ?? "item")}{id ? ` · id ${id}` : ""}</small></div>
              <span className="p-fixture">{isFavourite ? "favourite" : "not a favourite"}</span>
              <button className="btn sm" type="button" disabled={busy || !id} onClick={() => start(isFavourite ? "Removed from favourites." : "Added to favourites.", () => setPersonalOsGalleryFavorite(id, !isFavourite))}>
                {isFavourite ? "Unmark" : "Mark favourite"}
              </button>
            </li>;
          })}</ul>}
    </section>

    <section className="p-card">
      <div className="p-card-heading"><h3>Compare two outputs</h3>
        <button className="btn sm" type="button" disabled={busy} onClick={() => loadCompares.mutate()}><FileClock className="icon sm" aria-hidden="true" />{loadCompares.isPending ? "Loading…" : "Load history"}</button>
      </div>
      <form onSubmit={(formEvent: FormEvent) => {
        formEvent.preventDefault();
        if (!prompt.trim()) return;
        start("Comparison started. Vote on it from the history below.", () => startPersonalOsCompare({
          prompt: prompt.trim(), left_output: leftOutput, right_output: rightOutput,
        }), () => { setPrompt(""); setLeftOutput(""); setRightOutput(""); });
      }}>
        <label className="demo-form-field">Prompt<textarea className="input" rows={2} value={prompt} onChange={event => setPrompt(event.target.value)} required /></label>
        <label className="demo-form-field">Output A<textarea className="input" rows={2} value={leftOutput} onChange={event => setLeftOutput(event.target.value)} /></label>
        <label className="demo-form-field">Output B<textarea className="input" rows={2} value={rightOutput} onChange={event => setRightOutput(event.target.value)} /></label>
        <button className="btn primary" type="submit" disabled={busy || !prompt.trim()}><Layers3 className="icon sm" aria-hidden="true" />Start comparison</button>
      </form>
      {compares !== null && (!compares.length ? <p className="caption section-space">No comparisons recorded.</p>
        : <ul className="p-list section-space">{compares.map((entry, index) => {
            const id = String(entry.id ?? entry.compare_id ?? "");
            const vote = String(entry.vote ?? "").trim();
            return <li className="p-list-row" key={id || index}>
              <span className="square-icon sm"><Layers3 className="icon sm" aria-hidden="true" /></span>
              <div className="flex1"><strong>{String(entry.prompt ?? "Comparison")}</strong><small className="muted">{String(entry.created_at ?? "")}{id ? ` · id ${id}` : ""}</small></div>
              {vote ? <span className="p-fixture">voted {vote}</span> : <>
                <button className="btn sm" type="button" disabled={busy || !id} onClick={() => start("Vote recorded for output A.", () => votePersonalOsCompare({ session_id: id, vote: "A" }))}>Prefer A</button>
                <button className="btn sm" type="button" disabled={busy || !id} onClick={() => start("Vote recorded for output B.", () => votePersonalOsCompare({ session_id: id, vote: "B" }))}>Prefer B</button>
              </>}
            </li>;
          })}</ul>)}
    </section>

    <section className="p-card">
      <div className="p-card-heading"><h3>Bundle transfer</h3></div>
      <p className="muted small">Export reports how many records of each kind this project holds. Import merges a bundle the backend produced; it is not a replacement of what is already stored.</p>
      <div className="row" style={{ gap: 8 }}>
        <button className="btn" type="button" disabled={busy} onClick={() => loadExport.mutate()}><FileDown className="icon sm" aria-hidden="true" />{loadExport.isPending ? "Reading…" : "Read export summary"}</button>
      </div>
      {exportSummary && <p className="caption section-space" role="status">{exportSummary}</p>}
      <form className="section-space" onSubmit={(formEvent: FormEvent) => {
        formEvent.preventDefault();
        let bundle: JsonRecord;
        try {
          const parsed: unknown = JSON.parse(importText);
          if (!parsed || typeof parsed !== "object" || Array.isArray(parsed)) throw new Error("not an object");
          bundle = parsed as JsonRecord;
        } catch {
          setFeedback(""); setError("The bundle must be a JSON object, as produced by the export route.");
          return;
        }
        start("Bundle imported by Personal OS.", () => importPersonalOsBundle(bundle), () => setImportText(""));
      }}>
        <label className="demo-form-field">Bundle JSON<textarea className="input" rows={4} value={importText} onChange={event => setImportText(event.target.value)} placeholder='{"notes": [], "presets": []}' /></label>
        <button className="btn" type="submit" disabled={busy || !importText.trim()}><Upload className="icon sm" aria-hidden="true" />Import bundle</button>
      </form>
    </section>

    {error && <p className="caption" role="alert">{error}</p>}
    {feedback && <p className="caption" role="status">{feedback}</p>}
  </>;
}
