import { advancedQueryKeys } from '../../../../api/queryKeys/advanced';
import { Answered } from "../../../../components/loadState";
import { useEffect, useRef, useState, type FormEvent } from "react";
import { useMutation, useQueryClient } from "@tanstack/react-query";
import { Activity, Check, FileClock, Image, Layers3, Sparkles } from "lucide-react";
import { apiConnectionMessage, batchTagGalleryAssets, editGalleryAssetMetadata, getGalleryAssetOperations, getGalleryAssetVersions, transformGalleryAsset, type JsonRecord } from "../../../../api/client";
import { rowsOf } from '../../shared';

export function ImageStudioAdvancedControls({ assetId, assets }: { assetId: string | null; assets: JsonRecord[] }) {
  const client = useQueryClient();
  const currentAssetId = useRef(assetId);
  currentAssetId.current = assetId;
  const [filename, setFilename] = useState("");
  const [metadataTags, setMetadataTags] = useState("");
  // null until the user touches the box, so saving other fields keeps the stored favourite.
  const [favorite, setFavorite] = useState<boolean | null>(null);
  const [batchIds, setBatchIds] = useState<string[]>([]);
  const [batchTags, setBatchTags] = useState("");
  const [batchReplace, setBatchReplace] = useState(false);
  const [operation, setOperation] = useState("sharpen");
  const [degrees, setDegrees] = useState("90");
  const [scale, setScale] = useState("2");
  const [threshold, setThreshold] = useState("36");
  const [history, setHistory] = useState<{ assetId: string; operations: JsonRecord[]; versions: JsonRecord[] } | null>(null);
  const [error, setError] = useState("");
  const [feedback, setFeedback] = useState("");

  useEffect(() => {
    setFilename("");
    setMetadataTags("");
    setFavorite(null);
    setHistory(null);
    setError("");
    setFeedback("");
  }, [assetId]);

  const parseTags = (value: string) => value.split(",").map(part => part.trim()).filter(Boolean);
  const refresh = () => client.invalidateQueries({ queryKey: advancedQueryKeys.route("gallery") });
  const run = useMutation({
    mutationFn: async ({ message, operation: call }: { message: string; operation: () => Promise<unknown> }) => ({ message, value: await call() }),
    onSuccess: async ({ message }) => { setError(""); setFeedback(message); await refresh(); },
    onError: cause => { setFeedback(""); setError(apiConnectionMessage(cause)); },
  });
  const loadHistory = useMutation({
    mutationFn: async (id: string) => ({
      assetId: id,
      operations: rowsOf(await getGalleryAssetOperations(id), "operations"),
      versions: rowsOf(await getGalleryAssetVersions(id), "versions"),
    }),
    onSuccess: payload => {
      if (payload.assetId !== currentAssetId.current) return;
      setError(""); setFeedback(""); setHistory(payload);
    },
    onError: (cause, id) => {
      if (id !== currentAssetId.current) return;
      setHistory(null); setFeedback(""); setError(apiConnectionMessage(cause));
    },
  });
  const start = (message: string, call: () => Promise<unknown>) => { setError(""); setFeedback(""); run.mutate({ message, operation: call }); };
  const busy = run.isPending || loadHistory.isPending;

  const transformParams = (): JsonRecord => {
    if (operation === "rotate") return { degrees: Number(degrees) || 90 };
    if (operation === "upscale") return { scale: Number(scale) || 2 };
    if (operation === "remove-background") return { threshold: Number(threshold) || 36 };
    return {};
  };

  return <>
    <section className="p-card">
      <div className="p-card-heading"><h3>Asset metadata</h3>{assetId && <span className="p-fixture">asset {assetId}</span>}</div>
      {!assetId ? <p className="caption">Select an image in Library to edit its metadata.</p>
        : <form onSubmit={(formEvent: FormEvent) => {
            formEvent.preventDefault();
            const tags = parseTags(metadataTags);
            start("Metadata saved by the gallery service.", () => editGalleryAssetMetadata(assetId, {
              ...(filename.trim() ? { filename: filename.trim() } : {}),
              ...(metadataTags.trim() ? { tags } : {}),
              ...(favorite === null ? {} : { favorite }),
            }));
          }}>
            <label className="demo-form-field">Filename (leave empty to keep the current one)<input className="input" value={filename} onChange={event => setFilename(event.target.value)} placeholder="portrait-final.png" /></label>
            <label className="demo-form-field">Tags, comma separated (leave empty to keep the current ones)<input className="input" value={metadataTags} onChange={event => setMetadataTags(event.target.value)} placeholder="portrait, approved" /></label>
            <label className="row" style={{ gap: 8 }}><input type="checkbox" checked={favorite ?? (assets.find(asset => String(asset.id ?? "") === assetId)?.metadata as JsonRecord | undefined)?.favorite === true} onChange={event => setFavorite(event.target.checked)} />Mark as favourite</label>
            <button className="btn primary" type="submit" disabled={busy}><Check className="icon sm" aria-hidden="true" />Save metadata</button>
          </form>}
    </section>

    <section className="p-card">
      <div className="p-card-heading"><h3>Batch tagging</h3><Answered quiet><span className="p-fixture">{batchIds.length} selected</span></Answered></div>
      <p className="muted small">Tags are added to every selected asset. Replace mode discards the tags those assets already carry.</p>
      {!assets.length ? <Answered><p className="caption">No assets are loaded, so there is nothing to tag.</p></Answered>
        : <form onSubmit={(formEvent: FormEvent) => {
            formEvent.preventDefault();
            const tags = parseTags(batchTags);
            if (!batchIds.length || !tags.length) return;
            start(`Tags applied to ${batchIds.length} asset${batchIds.length === 1 ? "" : "s"}.`, () => batchTagGalleryAssets({ asset_ids: batchIds, tags, replace: batchReplace }));
          }}>
            <fieldset className="p-record-section"><legend>Assets</legend>
              {assets.slice(0, 50).map((asset, index) => {
                const id = String(asset.id ?? "");
                if (!id) return null;
                return <label className="row" style={{ gap: 8 }} key={id || index}>
                  <input type="checkbox" checked={batchIds.includes(id)} onChange={event => setBatchIds(current => event.target.checked ? [...current, id] : current.filter(value => value !== id))} />
                  {String(asset.filename ?? asset.name ?? id)}
                </label>;
              })}
            </fieldset>
            <label className="demo-form-field">Tags, comma separated<input className="input" value={batchTags} onChange={event => setBatchTags(event.target.value)} placeholder="reviewed, export" /></label>
            <label className="row" style={{ gap: 8 }}><input type="checkbox" checked={batchReplace} onChange={event => setBatchReplace(event.target.checked)} />Replace existing tags instead of adding</label>
            <button className="btn primary" type="submit" disabled={busy || !batchIds.length || !parseTags(batchTags).length}><Layers3 className="icon sm" aria-hidden="true" />Apply tags</button>
          </form>}
    </section>

    <section className="p-card">
      <div className="p-card-heading"><h3>Transform</h3></div>
      <p className="muted small">Each transform writes a new version and can be reverted with Undo. Inpainting is not offered here because it requires a mask image the backend has to receive separately.</p>
      {!assetId ? <p className="caption">Select an image in Library to transform it.</p>
        : <form onSubmit={(formEvent: FormEvent) => {
            formEvent.preventDefault();
            start(`Transform "${operation}" applied. A new version was recorded.`, () => transformGalleryAsset(assetId, { operation, params: transformParams() }));
          }}>
            <label className="demo-form-field">Operation<select className="select" value={operation} onChange={event => setOperation(event.target.value)}>
              <option value="sharpen">sharpen</option>
              <option value="denoise">denoise</option>
              <option value="restore">restore</option>
              <option value="style">style</option>
              <option value="rotate">rotate</option>
              <option value="upscale">upscale</option>
              <option value="remove-background">remove-background</option>
            </select></label>
            {operation === "rotate" && <label className="demo-form-field">Degrees<input className="input" type="number" step="90" value={degrees} onChange={event => setDegrees(event.target.value)} /></label>}
            {operation === "upscale" && <label className="demo-form-field">Scale (1–8)<input className="input" type="number" min="1" max="8" value={scale} onChange={event => setScale(event.target.value)} /></label>}
            {operation === "remove-background" && <label className="demo-form-field">Colour threshold<input className="input" type="number" min="5" max="180" value={threshold} onChange={event => setThreshold(event.target.value)} /></label>}
            <button className="btn primary" type="submit" disabled={busy}><Sparkles className="icon sm" aria-hidden="true" />Apply transform</button>
          </form>}
    </section>

    <section className="p-card">
      <div className="p-card-heading"><h3>Operation and version history</h3>
        {assetId && <button className="btn sm" type="button" disabled={busy} onClick={() => loadHistory.mutate(assetId)}><FileClock className="icon sm" aria-hidden="true" />{loadHistory.isPending ? "Loading…" : "Load history"}</button>}
      </div>
      {!assetId ? <p className="caption">Select an image in Library to read its history.</p>
        : !history || history.assetId !== assetId ? <p className="caption">Load the history to see the operations and versions the backend has recorded for this asset.</p>
          : <>
              <div className="p-record-section"><h4>Operations</h4>
                {!history.operations.length ? <Answered><p className="caption">No operations recorded.</p></Answered>
                  : <ul className="p-list">{history.operations.map((entry, index) => <li className="p-list-row" key={String(entry.id ?? index)}>
                      <span className="square-icon sm"><Activity className="icon sm" aria-hidden="true" /></span>
                      <div className="flex1"><strong>{String(entry.operation ?? entry.name ?? "Operation")}</strong><small className="muted">{String(entry.created_at ?? "")}</small></div>
                      <span className="p-fixture">{String(entry.status ?? "recorded")}</span>
                    </li>)}</ul>}
              </div>
              <div className="p-record-section section-space"><h4>Versions</h4>
                {!history.versions.length ? <Answered><p className="caption">No stored versions.</p></Answered>
                  : <ul className="p-list">{history.versions.map((entry, index) => <li className="p-list-row" key={String(entry.id ?? index)}>
                      <span className="square-icon sm"><Image className="icon sm" aria-hidden="true" /></span>
                      <div className="flex1"><strong>{versionLabel(entry)}</strong><small className="muted">{[entry.width && entry.height ? `${String(entry.width)}×${String(entry.height)}` : "", entry.sha256 ? `sha256 ${String(entry.sha256).slice(0, 12)}` : "", String(entry.created_at ?? "")].filter(Boolean).join(" · ")}</small></div>
                      {index === 0 && <span className="p-fixture">current</span>}
                    </li>)}</ul>}
              </div>
            </>}
    </section>

    {error && <p className="caption" role="alert">{error}</p>}
    {feedback && <p className="caption" role="status">{feedback}</p>}
  </>;
}

/** A version is named by what made it, not by its place in the list. */
function versionLabel(entry: JsonRecord): string {
  const operation = String(entry.operation ?? "").trim();
  const names: Record<string, string> = { original: "Original upload", upload: "Original upload", replace: "Replaced image", rotate: "Rotated", upscale: "Scaled", "remove-background": "Background removed", restore: "Restored", style: "Styled", sharpen: "Sharpened", denoise: "Denoised", inpaint: "Inpainted" };
  return names[operation] ?? (operation ? operation : String(entry.id ?? "Version"));
}
