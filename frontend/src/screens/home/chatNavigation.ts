import { activeProject } from '../../api/projectContext';

const storedConversationKey = 'oa-second-conversation-id';
const conversationStorageKey = () => {
  const project = activeProject();
  return project === 'default' ? storedConversationKey : `${storedConversationKey}:${project}`;
};

export function selectedConversation(): string {
  const linked = new URL(location.href).searchParams.get('conversation_id');
  if (linked) return linked;
  try { return sessionStorage.getItem(conversationStorageKey()) ?? ''; } catch { return ''; }
}

/** Keep the open conversation in the URL and session storage. */
export function rememberConversation(id: string) {
  const url = new URL(location.href);
  if (id) url.searchParams.set('conversation_id', id); else url.searchParams.delete('conversation_id');
  window.history.replaceState({}, '', url);
  try { if (id) sessionStorage.setItem(conversationStorageKey(), id); else sessionStorage.removeItem(conversationStorageKey()); } catch { /* Storage may be disabled. */ }
}

export function relativeTimestamp(value: unknown) {
  const timestamp = typeof value === 'string' ? Date.parse(value) : typeof value === 'number' ? value : Number.NaN;
  if (!Number.isFinite(timestamp)) return typeof value === 'string' ? value : '';
  const minutes = Math.max(0, Math.floor((Date.now() - timestamp) / 60_000));
  if (minutes < 1) return 'Just now';
  if (minutes < 60) return `${minutes}m ago`;
  const hours = Math.floor(minutes / 60);
  if (hours < 24) return `${hours}h ago`;
  if (hours < 48) return 'Yesterday';
  return `${Math.floor(hours / 24)}d ago`;
}
