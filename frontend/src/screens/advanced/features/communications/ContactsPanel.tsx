import { activeProject } from '../../../../api/projectContext';
import { advancedQueryKeys } from '../../../../api/queryKeys/advanced';
import { Answered } from "../../../../components/loadState";
import { useRef, useState } from "react";
import { useMutation, useQueryClient } from "@tanstack/react-query";
import { FileDown, FileUp, Search as SearchIcon } from "lucide-react";
import { apiConnectionMessage, type JsonRecord, errorMessage } from "../../../../api/client";
import { rowsOf, apiDelete, enc, apiPatch, apiGet, apiPost, recordTitle, recordSummary } from '../../shared';
import { downloadBlob } from "../../../../api/files";

type ContactImportRecord = { name: string; email: string; notes: string };
type ContactImportPreview = { records: ContactImportRecord[]; duplicates: string[]; invalid: string[] };

function parseCsv(text: string): Record<string, string>[] {
  const rows: string[][] = [];
  let row: string[] = [];
  let cell = '';
  let quoted = false;
  for (let index = 0; index < text.length; index += 1) {
    const character = text[index];
    if (character === '"') {
      if (quoted && text[index + 1] === '"') { cell += '"'; index += 1; }
      else quoted = !quoted;
    } else if (character === ',' && !quoted) {
      row.push(cell); cell = '';
    } else if ((character === '\n' || character === '\r') && !quoted) {
      if (character === '\r' && text[index + 1] === '\n') index += 1;
      row.push(cell); rows.push(row); row = []; cell = '';
    } else cell += character;
  }
  if (quoted) throw new Error('CSV contains an unclosed quoted field.');
  if (cell.length || row.length) { row.push(cell); rows.push(row); }
  const nonempty = rows.filter(values => values.some(value => value.trim()));
  if (!nonempty.length) throw new Error('The selected CSV file is empty.');
  const headers = nonempty[0].map(header => header.trim().toLowerCase());
  if (!headers.includes('name')) throw new Error('CSV needs a Name column.');
  return nonempty.slice(1).map(values => Object.fromEntries(headers.map((header, index) => [header, values[index] ?? ''])));
}

function contactImportRows(value: unknown): unknown[] {
  if (Array.isArray(value)) return value;
  if (value && typeof value === 'object' && Array.isArray((value as Record<string, unknown>).contacts)) return (value as { contacts: unknown[] }).contacts;
  throw new Error('JSON must be a contact array or an object with a contacts array.');
}

export function ContactsPanel({ commContacts, data, search, onSearchChange, onFeedback, feedback, addIsPending, addIsError, onAdd }: { commContacts: JsonRecord[]; data?: Record<string, JsonRecord>; search: string; onSearchChange: (v: string) => void; onFeedback: (v: string) => void; feedback: string; addIsPending: boolean; addIsError: boolean; onAdd: (name: string, email: string, notes: string) => Promise<unknown> }) {
  const queryClient = useQueryClient();
  const [crmSearch, setCrmSearch] = useState("");
  const [editId, setEditId] = useState<string | null>(null);
  const [editName, setEditName] = useState("");
  const [editEmail, setEditEmail] = useState("");
  const [name, setName] = useState("");
  const [email, setEmail] = useState("");
  const [notes, setNotes] = useState("");
  const [importFile, setImportFile] = useState<File | null>(null);
  const [importPreview, setImportPreview] = useState<ContactImportPreview | null>(null);
  const [importMessage, setImportMessage] = useState("");
  const [importFailure, setImportFailure] = useState(false);
  const importInput = useRef<HTMLInputElement>(null);
  const importPreviewSequence = useRef(0);
  const crmContacts = rowsOf(data?.crm_contacts?.contacts);
  const contactEmail = (contact: JsonRecord) => String(contact.email ?? (contact.handles && typeof contact.handles === "object" ? (contact.handles as JsonRecord).email ?? "" : ""));
  const deleteMutation = useMutation({
    mutationFn: (id: string) => apiDelete(`/api/contacts/${enc(id)}?project=${encodeURIComponent(activeProject())}`),
    onSuccess: async () => { await queryClient.invalidateQueries({ queryKey: advancedQueryKeys.route("communications") }); },
    onError: (error) => onFeedback(apiConnectionMessage(error)),
  });
  const editMutation = useMutation({
    mutationFn: ({ id, body }: { id: string; body: JsonRecord }) => apiPatch(`/api/contacts/${enc(id)}`, { ...body, project: activeProject() }),
    onSuccess: async () => { setEditId(null); onFeedback("Contact updated."); await queryClient.invalidateQueries({ queryKey: advancedQueryKeys.route("communications") }); },
    onError: (error) => onFeedback(apiConnectionMessage(error)),
  });
  const exportMutation = useMutation({
    mutationFn: () => apiGet<JsonRecord>(`/api/contacts/export?project=${encodeURIComponent(activeProject())}`),
    onSuccess: (result) => {
      downloadBlob(new Blob([JSON.stringify(result, null, 2)], { type: "application/json" }), "contacts-export.json");
    },
    onError: (error) => onFeedback(apiConnectionMessage(error)),
  });
  const importMutation = useMutation({
    mutationFn: (records: ContactImportRecord[]) => apiPost<{ count?: number }>("/api/contacts/import", {
      project: activeProject(),
      contacts: records.map(record => ({ name: record.name, handles: record.email ? { email: record.email } : {}, notes: record.notes })),
    }),
    onSuccess: async result => {
      setImportMessage(`Imported ${Number(result.count ?? 0)} contact${Number(result.count ?? 0) === 1 ? "" : "s"}.`);
      setImportFailure(false);
      setImportPreview(null);
      setImportFile(null);
      if (importInput.current) importInput.current.value = "";
      await queryClient.invalidateQueries({ queryKey: advancedQueryKeys.route("communications") });
    },
    onError: error => { setImportFailure(true); setImportMessage(`Contacts were not imported: ${apiConnectionMessage(error)}`); },
  });
  const filteredComm = commContacts.filter((c) => `${recordTitle(c)} ${JSON.stringify(c.handles ?? {})}`.toLowerCase().includes(search.toLowerCase()));
  const filteredCrm = crmContacts.filter((c) => `${recordTitle(c)} ${contactEmail(c)}`.toLowerCase().includes(crmSearch.toLowerCase()));
  const previewImport = async () => {
    const sequence = ++importPreviewSequence.current;
    const file = importFile;
    setImportMessage("");
    setImportFailure(false);
    setImportPreview(null);
    if (!file) { setImportFailure(true); setImportMessage("Choose a JSON or CSV contacts file first."); return; }
    if (file.size > 2 * 1024 * 1024) { setImportFailure(true); setImportMessage("Contacts file is larger than the 2 MB limit."); return; }
    try {
      const text = await file.text();
      if (sequence !== importPreviewSequence.current) return;
      const raw = file.name.toLowerCase().endsWith(".csv") ? parseCsv(text) : contactImportRows(JSON.parse(text));
      if (raw.length > 1000) throw new Error("A file can contain at most 1,000 contact rows.");
      const existingEmails = new Set(crmContacts.map(contact => contactEmail(contact).trim().toLowerCase()).filter(Boolean));
      const seenEmails = new Set<string>();
      const records: ContactImportRecord[] = [];
      const duplicates: string[] = [];
      const invalid: string[] = [];
      raw.forEach((item, index) => {
        if (!item || typeof item !== "object" || Array.isArray(item)) { invalid.push(`Row ${index + 1}: expected a contact object.`); return; }
        const source = item as Record<string, unknown>;
        const handles = source.handles && typeof source.handles === "object" && !Array.isArray(source.handles) ? source.handles as Record<string, unknown> : {};
        const record = { name: String(source.name ?? "").trim(), email: String(source.email ?? handles.email ?? "").trim(), notes: String(source.notes ?? "").trim() };
        if (!record.name) { invalid.push(`Row ${index + 1}: name is required.`); return; }
        if (record.email && !/^[^\s@]+@[^\s@]+\.[^\s@]+$/.test(record.email)) { invalid.push(`Row ${index + 1}: email address is invalid.`); return; }
        const normalizedEmail = record.email.toLowerCase();
        if (normalizedEmail && (existingEmails.has(normalizedEmail) || seenEmails.has(normalizedEmail))) {
          duplicates.push(`${record.name}${record.email ? ` · ${record.email}` : ""}`);
          return;
        }
        if (normalizedEmail) seenEmails.add(normalizedEmail);
        records.push(record);
      });
      setImportPreview({ records, duplicates, invalid });
    } catch (error) {
      if (sequence !== importPreviewSequence.current) return;
      setImportFailure(true);
      setImportMessage(errorMessage(error, "Could not read this contacts file."));
    }
  };
  return <section className="p-card">
    <div className="p-card-heading"><h3>Contacts</h3>
      <div className="row" style={{ gap: 8 }}>
        {crmContacts.length > 0 && <button className="btn sm soft" type="button" disabled={exportMutation.isPending} onClick={() => exportMutation.mutate()}><FileDown className="icon sm"/>Export CRM</button>}
        <span className="p-fixture">{commContacts.length + crmContacts.length} total records</span>
      </div>
    </div>
    {(commContacts.length > 0 || !crmContacts.length) && <>
      <h4 className="small" style={{ marginBottom: 6 }}>Communication contacts</h4>
      <label className="search-field"><SearchIcon className="icon sm" aria-hidden="true" /><input aria-label="Search communication contacts" value={search} onChange={(e) => onSearchChange(e.target.value)} placeholder="Filter contacts…" /></label>
      {filteredComm.length ? <div className="p-record-sections">{filteredComm.map((contact, index) => <article className="p-record-section" key={String(contact.id ?? index)}><h4>{recordTitle(contact)}</h4><p className="caption">{recordSummary(contact, "communications")}</p>{typeof contact.notes === "string" && contact.notes && <p className="caption">{contact.notes}</p>}</article>)}</div> : <Answered><p className="caption">No matching communication contacts.</p></Answered>}
    </>}
    {crmContacts.length > 0 && <>
      <h4 className="small" style={{ margin: "16px 0 6px" }}>CRM contacts</h4>
      <label className="search-field"><SearchIcon className="icon sm" aria-hidden="true" /><input aria-label="Search CRM contacts" value={crmSearch} onChange={(e) => setCrmSearch(e.target.value)} placeholder="Search CRM…" /></label>
      {filteredCrm.length === 0 ? <Answered><p className="caption" role="status">No CRM contacts match your search.</p></Answered> : <div className="p-record-sections">{filteredCrm.map((contact, index) => {
        const id = String(contact.id ?? index);
        const isEditing = editId === id;
        return <article className="p-record-section" key={id}>
          {isEditing ? <>
            <input className="input" style={{ marginBottom: 4 }} value={editName} onChange={e => setEditName(e.target.value)} placeholder="Name" />
              <input className="input" style={{ marginBottom: 8 }} value={editEmail} onChange={e => setEditEmail(e.target.value)} placeholder="Email" type="email" />
            <div className="row" style={{ gap: 6 }}>
                <button className="btn sm primary" type="button" disabled={editMutation.isPending || !editName.trim()} onClick={() => editMutation.mutate({ id, body: { name: editName.trim(), handles: { ...(contact.handles && typeof contact.handles === "object" ? contact.handles as JsonRecord : {}), email: editEmail.trim() } } })}>Save</button>
              <button className="btn sm" type="button" onClick={() => setEditId(null)}>Cancel</button>
            </div>
          </> : <>
            <h4>{recordTitle(contact)}</h4>
            <p className="caption">{contactEmail(contact)} {contact.phone ? `· ${String(contact.phone)}` : ""}</p>
            <div className="row" style={{ gap: 6, marginTop: 4 }}>
              <button className="btn sm soft" type="button" onClick={() => { setEditId(id); setEditName(String(contact.name ?? "")); setEditEmail(contactEmail(contact)); }}>Edit</button>
              <button className="btn sm soft" type="button" disabled={deleteMutation.isPending} onClick={() => { if (window.confirm(`Delete CRM contact "${recordTitle(contact)}"? This removes it from the local contacts database.`)) deleteMutation.mutate(id); }}>Delete</button>
            </div>
          </>}
        </article>;
      })}</div>}
    </>}
    <details className="p-record-section section-space"><summary>Add CRM contact</summary><form onSubmit={async (event) => { event.preventDefault(); try { await onAdd(name.trim(), email.trim(), notes.trim()); setName(""); setEmail(""); setNotes(""); } catch { /* The parent exposes the backend error and preserves the form for correction/retry. */ } }}><label className="demo-form-field">Name<input className="input" value={name} onChange={(e) => setName(e.target.value)} required /></label><label className="demo-form-field">Email<input className="input" type="email" value={email} onChange={(e) => setEmail(e.target.value)} /></label><label className="demo-form-field">Notes<textarea className="input" rows={2} value={notes} onChange={(e) => setNotes(e.target.value)} /></label><button className="btn primary" disabled={addIsPending || !name.trim()}>{addIsPending ? "Saving…" : "Save contact"}</button></form></details>
    <details className="p-record-section section-space"><summary>Import contacts</summary>
      <p className="caption">Preview a JSON or CSV file before importing. Rows with missing names or invalid emails must be corrected. Existing or repeated email addresses are skipped to avoid overwriting contacts.</p>
      <label className="demo-form-field">Contacts file<input ref={importInput} className="input" type="file" accept=".json,.csv,application/json,text/csv" aria-label="Contacts import file" disabled={importMutation.isPending} onChange={event => { importPreviewSequence.current += 1; setImportFile(event.target.files?.[0] ?? null); setImportPreview(null); setImportMessage(""); setImportFailure(false); }} /></label>
      <button className="btn sm" type="button" disabled={!importFile || importMutation.isPending} onClick={() => void previewImport()}><FileUp className="icon sm"/>{importFile ? "Preview import" : "Choose a file to preview"}</button>
      {importPreview && <div className="section-space" role="region" aria-label="Contacts import preview">
        <p className="caption" role="status">{importPreview.records.length} contact{importPreview.records.length === 1 ? "" : "s"} ready to import · {importPreview.duplicates.length} duplicate email{importPreview.duplicates.length === 1 ? "" : "s"} will be skipped · {importPreview.invalid.length} invalid row{importPreview.invalid.length === 1 ? "" : "s"}.</p>
        {importPreview.duplicates.length > 0 && <details><summary>Skipped duplicate emails ({importPreview.duplicates.length})</summary><ul>{importPreview.duplicates.slice(0, 10).map((item, index) => <li key={`${item}-${index}`}>{item}</li>)}</ul></details>}
        {importPreview.invalid.length > 0 && <div role="alert"><strong>Correct the file before importing.</strong><ul>{importPreview.invalid.slice(0, 10).map((item, index) => <li key={`${item}-${index}`}>{item}</li>)}</ul></div>}
        {importPreview.records.length > 0 && importPreview.invalid.length === 0 && <div className="p-record-sections">{importPreview.records.slice(0, 5).map((item, index) => <article className="p-record-section" key={`${item.email}-${index}`}><strong>{item.name}</strong><p className="caption">{item.email || "No email"}{item.notes ? ` · ${item.notes}` : ""}</p></article>)}{importPreview.records.length > 5 && <p className="caption">And {importPreview.records.length - 5} more.</p>}</div>}
        <button className="btn primary section-space" type="button" disabled={importMutation.isPending || importPreview.invalid.length > 0 || importPreview.records.length === 0} onClick={() => importMutation.mutate(importPreview.records)}>{importMutation.isPending ? "Importing…" : `Import ${importPreview.records.length} contact${importPreview.records.length === 1 ? "" : "s"}`}</button>
      </div>}
      {importMessage && <p className="caption" role={importFailure ? "alert" : "status"}>{importMessage}</p>}
    </details>
    {feedback && <p role={addIsError || deleteMutation.isError || editMutation.isError ? "alert" : "status"} className="caption">{feedback}</p>}
  </section>;
}
