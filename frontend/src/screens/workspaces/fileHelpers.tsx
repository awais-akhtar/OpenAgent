import { activeProject } from '../../api/projectContext';
import { type ApiRow, type TabProps } from '../shared/workspaceApi';
import { TabList } from '../../components/TabList';

export const researchQueryKeys = {
  sessions: (includeArchived: boolean) => ['research', 'sessions', activeProject(), includeArchived] as const,
  report: (sessionId: string) => ['research', 'report', sessionId, activeProject()] as const,
  checkpoints: (sessionId: string) => ['research', 'checkpoints', sessionId, activeProject()] as const,
};

export function fileDisplaySize(value: unknown): string {
  if (value === null || value === undefined || value === '') return '';
  const bytes = Number(value);
  if (!Number.isFinite(bytes) || bytes < 0) return '';
  if (bytes < 1024) return `${bytes} B`;
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(bytes < 10 * 1024 ? 1 : 0)} KB`;
  if (bytes < 1024 ** 3) return `${(bytes / (1024 ** 2)).toFixed(bytes < 10 * 1024 ** 2 ? 1 : 0)} MB`;
  if (bytes < 1024 ** 4) return `${(bytes / (1024 ** 3)).toFixed(bytes < 10 * 1024 ** 3 ? 1 : 0)} GB`;
  return `${(bytes / (1024 ** 4)).toFixed(bytes < 10 * 1024 ** 4 ? 1 : 0)} TB`;
}

export function fileRelativeDate(value: unknown): string {
  if (typeof value !== 'string' || !value.trim()) return '';
  const date = new Date(value);
  if (Number.isNaN(date.valueOf())) return value;
  const days = Math.floor((Date.now() - date.valueOf()) / 86_400_000);
  if (days < 0) return 'Updated today';
  if (days === 0) return 'Updated today';
  if (days === 1) return 'Updated yesterday';
  if (days < 7) return `Updated ${days} days ago`;
  if (days < 30) return `Updated ${Math.floor(days / 7)} ${Math.floor(days / 7) === 1 ? 'week' : 'weeks'} ago`;
  return `Updated ${date.toLocaleDateString(undefined, { month: 'short', day: 'numeric', year: date.getFullYear() === new Date().getFullYear() ? undefined : 'numeric' })}`;
}

export function toDateTimeLocalInput(value: unknown): string {
  const date = value instanceof Date ? value : new Date(String(value ?? ''));
  if (!Number.isFinite(date.getTime())) return '';
  return new Date(date.getTime() - date.getTimezoneOffset() * 60_000).toISOString().slice(0, 16);
}

export function fileFormatLabel(doc: ApiRow): string {
  const format = String(doc.format ?? doc.mime_type ?? doc.type ?? 'document');
  const extension = String(doc.filename ?? doc.name ?? '').split('.').pop();
  if (extension && extension !== String(doc.filename ?? doc.name ?? '')) return extension.toUpperCase();
  if (/^markdown$/i.test(format)) return 'MD';
  if (/^spreadsheet$/i.test(format)) return 'XLS';
  if (/^presentation$/i.test(format)) return 'SLD';
  if (/^word$/i.test(format)) return 'DOC';
  const mimeShort = format.split('/').pop();
  return (mimeShort || format).replace(/^application\./, '').slice(0, 12).toUpperCase();
}

export const LEGACY_OFFICE_EXTENSIONS = new Set(['.doc', '.ppt', '.xls']);

export function assertSupportedUpload(file: File): void {
  const extension = file.name.slice(file.name.lastIndexOf('.')).toLowerCase();
  if (LEGACY_OFFICE_EXTENSIONS.has(extension)) {
    throw new Error('Legacy Office files cannot be safely extracted. Save as DOCX, PPTX or XLSX, or export as PDF, then import again.');
  }
}

export function fileToneForFormat(format: string): string {
  return /pdf/i.test(format) ? 'red' : /xls|sheet|csv/i.test(format) ? 'green' : /ppt|slide/i.test(format) ? 'orange' : /md|markdown/i.test(format) ? 'violet' : 'blue';
}

export function renderDocumentPreview(content: string) {
  const lines = content.replace(/\r\n?/g, '\n').split('\n');
  const blocks: Array<{ kind: 'heading' | 'paragraph' | 'list'; text?: string; items?: string[] }> = [];
  for (let index = 0; index < lines.length;) {
    const line = lines[index].trim();
    if (!line) { index++; continue; }
    const heading = line.match(/^(?:#{1,6}\s+|\d+[.)]\s+)(.+)$/);
    if (heading) { blocks.push({ kind: 'heading', text: line.match(/^\d+[.)]\s+/) ? line : heading[1] }); index++; continue; }
    if (/^[-*+]\s+/.test(line)) {
      const items: string[] = [];
      while (index < lines.length && /^\s*[-*+]\s+/.test(lines[index])) items.push(lines[index++].trim().replace(/^[-*+]\s+/, ''));
      blocks.push({ kind: 'list', items }); continue;
    }
    const paragraph = [line]; index++;
    while (index < lines.length && lines[index].trim() && !/^(?:#{1,6}\s+|\d+[.)]\s+|\s*[-*+]\s+)/.test(lines[index])) paragraph.push(lines[index++].trim());
    blocks.push({ kind: 'paragraph', text: paragraph.join(' ') });
  }
  return blocks.map((block, index) => block.kind === 'heading'
    ? <h3 key={`h-${index}`}>{block.text}</h3>
    : block.kind === 'list'
      ? <ul key={`l-${index}`}>{block.items?.map((item, itemIndex) => <li key={itemIndex}>{item}</li>)}</ul>
      : <p key={`p-${index}`}>{block.text}</p>);
}

export function Tabs({ items, value, onChange }: TabProps) {
  return <TabList items={items} value={value} onChange={onChange} />;
}
