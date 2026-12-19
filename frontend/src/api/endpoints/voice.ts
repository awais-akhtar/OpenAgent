import { apiGet, apiPost, enc } from '../transport';
import { activeProject } from '../projectContext';
import { scopeQuery } from '../scope';

// ── Voice conversations ────────────────────────────────────────────────────
export const createVoiceConversation = (project = activeProject()) =>
  apiPost('/api/voice/conversations', { project });

export const getVoiceConversation = (conversationId: string, signal?: AbortSignal) =>
  apiGet(`/api/voice/conversations/${enc(conversationId)}?${scopeQuery(activeProject())}`, signal);

export const sendVoiceConversationAudio = (conversationId: string, body: { audio: string; project?: string }) =>
  apiPost(`/api/voice/conversations/${enc(conversationId)}/audio`, { project: activeProject(), ...body });

export const respondVoiceConversation = (conversationId: string, body: { text: string; project?: string }) =>
  apiPost(`/api/voice/conversations/${enc(conversationId)}/respond`, { project: activeProject(), ...body });

export const runVoiceFullConversation = (conversationId: string, body: { audio: string; response_text: string; project?: string }) =>
  apiPost(`/api/voice/conversations/${enc(conversationId)}/full-conversation`, { project: activeProject(), ...body });

export const closeVoiceConversation = (conversationId: string, project = activeProject()) =>
  apiPost(`/api/voice/conversations/${enc(conversationId)}/close`, { project });
