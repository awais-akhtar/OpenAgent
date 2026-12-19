import { advancedQueryKeys } from '../../../../api/queryKeys/advanced';
import { activeProject } from '../../../../api/projectContext';
import { useState } from "react";
import { useMutation, useQueryClient } from "@tanstack/react-query";
import { Image, Upload } from "lucide-react";
import { apiConnectionMessage, type JsonRecord, errorMessage } from "../../../../api/client";
import { recordsAt } from "../../../../api/records";
import { readFileAsBase64 } from "../../../../api/files";
import { apiPost, enc, EmptyState } from '../../shared';
import { AuthImage } from "../../../../components/AuthImage";
import { ImageStudioAdvancedControls } from './ImageStudioAdvancedControls';

const MAX_GALLERY_UPLOAD_BYTES = 25 * 1024 * 1024;

export function GalleryWorkspace({ tab, data, query: lq }: { tab: string; data?: Record<string, JsonRecord>; query: { isLoading: boolean; error: unknown } }) {
  const client = useQueryClient();
  const project = activeProject();
  const [uploadFile, setUploadFile] = useState<File | null>(null);
  const [uploadError, setUploadError] = useState("");
  const [uploadedName, setUploadedName] = useState("");
  const [selectedId, setSelectedId] = useState<string | null>(null);
  const [albumName, setAlbumName] = useState("");
  const [albumDescription, setAlbumDescription] = useState("");
  const [selectedAlbumId, setSelectedAlbumId] = useState("");
  const [albumFeedback, setAlbumFeedback] = useState("");
  const [albumError, setAlbumError] = useState("");
  const [opError, setOpError] = useState("");
  const [opFeedback, setOpFeedback] = useState("");

  const imageRows = data?.images ?? data?.assets;
  const images = recordsAt<JsonRecord>(imageRows, "images", "assets");
  const albums = recordsAt<JsonRecord>(data?.albums, "albums");

  const uploadMutation = useMutation({
    mutationFn: async () => {
      if (!uploadFile) throw new Error("No file selected");
      const contentBase64 = await readFileAsBase64(uploadFile, { read: "The selected image could not be read." });
      await apiPost("/api/gallery/upload", {
        filename: uploadFile.name,
        content_type: uploadFile.type || "application/octet-stream",
        content_base64: contentBase64,
        project,
      });
      return uploadFile;
    },
    onSuccess: async (uploaded) => { setUploadedName(uploaded.name); setUploadFile(current => current === uploaded ? null : current); setUploadError(""); await client.invalidateQueries({ queryKey: advancedQueryKeys.route("gallery") }); },
    onError: (e) => setUploadError(errorMessage(e, "Upload failed")),
  });

  const runImageOperation = (id: string, op: string) => {
    if (op === "upscale") {
      return apiPost("/api/gallery/upscale", { asset_id: id, project, scale: 2 });
    }
    return apiPost(`/api/gallery/${enc(id)}/${op}`, { project });
  };

  const opMutation = useMutation({
    mutationFn: ({ id, op }: { id: string; op: string }) => runImageOperation(id, op),
    onSuccess: async (data, { op }) => { setOpError(""); setOpFeedback(imageOperationDone(op, data)); await client.invalidateQueries({ queryKey: advancedQueryKeys.route("gallery") }); },
    onError: (e) => { setOpFeedback(""); setOpError(errorMessage(e, "Operation failed")); },
  });

  const deduplicateMutation = useMutation({
    mutationFn: () => apiPost("/api/gallery/deduplicate", { project }),
    onSuccess: async () => { setOpError(""); await client.invalidateQueries({ queryKey: advancedQueryKeys.route("gallery") }); },
    onError: (e) => setOpError(errorMessage(e, "Deduplication failed")),
  });

  const createAlbumMutation = useMutation({
    mutationFn: () => apiPost("/api/gallery/albums", { name: albumName.trim(), description: albumDescription.trim(), project }),
    onSuccess: async () => {
      setAlbumName(""); setAlbumDescription(""); setAlbumError(""); setAlbumFeedback("Album created.");
      await client.invalidateQueries({ queryKey: advancedQueryKeys.route("gallery") });
    },
    onError: (error) => setAlbumError(apiConnectionMessage(error)),
  });
  const addToAlbumMutation = useMutation({
    mutationFn: () => apiPost(`/api/gallery/albums/${enc(selectedAlbumId)}/assets`, { asset_id: selectedId, project }),
    onSuccess: async () => {
      setAlbumError(""); setAlbumFeedback("Image added to the album.");
      await client.invalidateQueries({ queryKey: advancedQueryKeys.route("gallery") });
    },
    onError: (error) => setAlbumError(apiConnectionMessage(error)),
  });

  if (tab === "Upload") return <section className="p-card">
    <div className="p-card-heading"><h3>Upload images</h3></div>
    <label className="demo-form-field">Select image file<input className="input" type="file" accept="image/png,image/jpeg,image/gif,image/webp,image/bmp" onChange={e => {
      const file = e.target.files?.[0] ?? null;
      setUploadedName("");
      if (file && file.size > MAX_GALLERY_UPLOAD_BYTES) {
        e.target.value = "";
        setUploadFile(null);
        setUploadError("Images must be 25 MiB or smaller.");
        return;
      }
      setUploadFile(file);
      setUploadError("");
    }} /></label>
    {uploadFile && <p className="caption">{uploadFile.name} ({Math.round(uploadFile.size / 1024)} KB)</p>}
    {uploadError && <p className="caption" role="alert">{uploadError}</p>}{uploadedName && <p className="caption" role="status">{uploadedName} was added to the image library.</p>}
    <div className="row" style={{ gap: 8, marginTop: 12 }}>
      <button className="btn primary" type="button" disabled={!uploadFile || uploadMutation.isPending} onClick={() => uploadMutation.mutate()}><Upload className="icon sm" aria-hidden="true"/>{uploadMutation.isPending ? "Uploading…" : "Upload"}</button>
    </div>
  </section>;

  if (tab === "Albums") return <section className="p-card">
    <div className="p-card-heading"><h3>Albums</h3></div>
    <form className="p-record-section" onSubmit={(event) => { event.preventDefault(); setAlbumError(""); setAlbumFeedback(""); createAlbumMutation.mutate(); }}>
      <label className="demo-form-field">Album name<input className="input" value={albumName} onChange={(event) => setAlbumName(event.target.value)} required maxLength={120} /></label>
      <label className="demo-form-field">Description<textarea className="input" rows={2} value={albumDescription} onChange={(event) => setAlbumDescription(event.target.value)} maxLength={500} /></label>
      <button className="btn primary" disabled={!albumName.trim() || createAlbumMutation.isPending}>{createAlbumMutation.isPending ? "Creating…" : "Create album"}</button>
    </form>
    {selectedId && albums.length > 0 && <div className="row section-space" style={{ gap: 8 }}>
      <label className="sr-only" htmlFor="gallery-add-to-album">Album for selected image</label>
      <select id="gallery-add-to-album" className="select flex1" value={selectedAlbumId} onChange={(event) => setSelectedAlbumId(event.target.value)}>
        <option value="">Choose album</option>{albums.map((album, index) => <option key={String(album.id ?? index)} value={String(album.id ?? "")}>{String(album.name ?? album.title ?? "Album")}</option>)}
      </select>
      <button className="btn sm" type="button" disabled={!selectedAlbumId || addToAlbumMutation.isPending} onClick={() => { setAlbumError(""); setAlbumFeedback(""); addToAlbumMutation.mutate(); }}>{addToAlbumMutation.isPending ? "Adding…" : "Add selected image"}</button>
    </div>}
    {albumError && <p className="caption" role="alert">{albumError}</p>}{albumFeedback && <p className="caption" role="status">{albumFeedback}</p>}
    {lq.isLoading ? <p className="caption">Loading albums…</p> : albums.length === 0
      ? <EmptyState icon={Image} title="No albums" detail="Create an album to organise your images." />
      : <div className="p-list">{albums.map((album, idx) => <div className="p-list-row" key={String(album.id ?? idx)}>
          <span className="square-icon sm"><Image className="icon sm" aria-hidden="true"/></span>
          <div className="flex1"><strong>{String(album.name ?? album.title ?? "Album")}</strong><small className="muted">{String(album.asset_count ?? album.count ?? "")} images</small></div>
        </div>)}</div>}
  </section>;

  if (tab === "Operations") return <><section className="p-card">
    <div className="p-card-heading"><h3>Batch operations</h3></div>
    {opError && <p className="caption" role="alert">{opError}</p>}{opFeedback && <p className="caption" role="status">{opFeedback}</p>}
    <div className="p-list">
      <div className="p-list-row"><div className="flex1"><strong>Deduplicate library</strong><small className="muted">Remove duplicate images from the library</small></div><button className="btn sm" type="button" disabled={deduplicateMutation.isPending} onClick={() => deduplicateMutation.mutate()}>{deduplicateMutation.isPending ? "Running…" : "Run"}</button></div>
      {selectedId && <>
        <div className="p-list-row"><div className="flex1"><strong>Rotate selected</strong><small className="muted">Rotate image 90° clockwise</small></div><button className="btn sm" type="button" disabled={opMutation.isPending} onClick={() => opMutation.mutate({ id: selectedId, op: "rotate" })}>Rotate</button></div>
        <div className="p-list-row"><div className="flex1"><strong>Scale selected</strong><small className="muted">Resize to 2x resolution using interpolation</small></div><button className="btn sm" type="button" disabled={opMutation.isPending} onClick={() => opMutation.mutate({ id: selectedId, op: "upscale" })}>Scale</button></div>
        <div className="p-list-row"><div className="flex1"><strong>Undo last operation</strong><small className="muted">Revert to previous version</small></div><button className="btn sm" type="button" disabled={opMutation.isPending} onClick={() => opMutation.mutate({ id: selectedId, op: "undo" })}>Undo</button></div>
      </>}
      {!selectedId && <p className="caption">Select an image in Library to enable per-image operations.</p>}
    </div>
  </section>
  <ImageStudioAdvancedControls assetId={selectedId} assets={images} />
  </>;

  // Library tab (default)
  return <section className="p-card">
    <div className="p-card-heading"><h3>Image library</h3><span className="caption">{images.length} image{images.length !== 1 ? "s" : ""}</span></div>
    {lq.isLoading ? <p className="caption">Loading library…</p> : lq.error ? <p className="caption" role="alert">{apiConnectionMessage(lq.error)}</p> : images.length === 0
      ? <EmptyState icon={Image} title="No images" detail="Upload images to populate your library." />
      : <div className="p-gallery-grid">{images.map((img, idx) => {
          const id = String(img.id ?? idx);
          const name = String(img.name ?? img.filename ?? "Image");
          const thumb = typeof img.thumbnail_url === "string" ? img.thumbnail_url : typeof img.url === "string" ? img.url : null;
          return <button key={id} type="button" className={`p-gallery-cell ${selectedId === id ? "selected" : ""}`} onClick={() => setSelectedId(selectedId === id ? null : id)} title={name}>
            {thumb ? <AuthImage src={thumb} alt={name} className="p-gallery-thumb" placeholder={<span className="p-gallery-thumb p-gallery-placeholder"><Image className="icon" aria-hidden="true"/></span>} /> : <span className="p-gallery-thumb p-gallery-placeholder"><Image className="icon" aria-hidden="true"/></span>}
            <span className="p-gallery-label">{name}</span>
          </button>;
        })}</div>}
    {selectedId && <p className="caption" style={{ marginTop: 8 }}>Selected: {selectedId} · Go to Operations tab for edits.</p>}
  </section>;
}

function imageOperationDone(op: string, data: unknown): string {
  const body = (data && typeof data === "object" ? data : {}) as Record<string, unknown>;
  const asset = (body.asset && typeof body.asset === "object" ? body.asset : body) as Record<string, unknown>;
  const size = asset.width && asset.height ? ` Now ${String(asset.width)}×${String(asset.height)}.` : "";
  if (op === "rotate") return `Image rotated 90° clockwise. A new version was saved.${size}`;
  if (op === "upscale") return `Image scaled to 2×. A new version was saved.${size}`;
  if (op === "undo") {
    const restored = (body.restored_version && typeof body.restored_version === "object" ? body.restored_version : {}) as Record<string, unknown>;
    return `Last operation undone. Restored the ${String(restored.operation ?? "previous")} version.${size}`;
  }
  return "Done.";
}
