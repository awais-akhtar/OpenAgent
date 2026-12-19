import { activeProject } from '../projectContext';
/** Shared TanStack Query keys for the application's single backend data path. */
export const chatQueryKeys = {
  conversations: () => ['chat', 'conversations', activeProject()] as const,
  history: () => ['chat', 'organized-history', activeProject()] as const,
  historySearch: (search: string, archived: boolean) => ['chat', 'organized-history', activeProject(), search, archived] as const,
  messages: (conversationId?: string) => ['chat', 'messages', ...(conversationId ? [conversationId] : [])] as const,
};
