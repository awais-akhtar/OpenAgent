import { apiGet, apiPost, enc, type JsonRecord } from '../transport';
import { activeProject } from '../projectContext';
import { scopeQuery } from '../scope';

// ── G25 advanced: documents, knowledge graph, RAG, reasoning, memory ───────
export const uploadG25Document = (body: { filename: string; content: string; project?: string }) =>
  apiPost('/api/g25/documents/upload', { project: activeProject(), ...body });

export const getG25Document = (documentId: string, project = activeProject(), signal?: AbortSignal) =>
  apiGet(`/api/g25/documents/${enc(documentId)}?${scopeQuery(project)}`, signal);

export const analyzeG25Document = (documentId: string, project = activeProject()) =>
  apiPost(`/api/g25/documents/${enc(documentId)}/analyze`, { project });

export const createG25GraphNode = (body: { label: string; properties?: JsonRecord; project?: string }) =>
  apiPost('/api/g25/graph/nodes', { project: activeProject(), properties: {}, ...body });

export const createG25GraphEdge = (body: { source_id: string; target_id: string; relationship: string; project?: string }) =>
  apiPost('/api/g25/graph/edges', { project: activeProject(), ...body });

export const queryG25Graph = (q: string, project?: string, owner?: string, signal?: AbortSignal) =>
  apiGet(`/api/g25/graph/query?${scopeQuery(project, owner, { q })}`, signal);

export const findG25GraphPaths = (start: string, end: string, project?: string, owner?: string, signal?: AbortSignal) =>
  apiGet(`/api/g25/graph/paths?${scopeQuery(project, owner, { start, end })}`, signal);

// The backend chunks the stored document itself, so only doc_id is sent.
export const indexG25Rag = (body: { doc_id: string; project?: string }) =>
  apiPost('/api/g25/rag/index', { project: activeProject(), ...body });

export const searchG25Rag = (body: { query: string; project?: string }) =>
  apiPost('/api/g25/rag/search', { project: activeProject(), ...body });

export const getG25RagContext = (docId: string, q: string, project?: string, owner?: string, signal?: AbortSignal) =>
  apiGet(`/api/g25/rag/context?${scopeQuery(project, owner, { doc_id: docId, q })}`, signal);

export const createG25ReasoningChain = (body: { topic: string; project?: string }) =>
  apiPost('/api/g25/reasoning/chains', { project: activeProject(), ...body });

export const analyzeG25Reasoning = (body: { text: string; project?: string }) =>
  apiPost('/api/g25/reasoning/analyze', { project: activeProject(), ...body });

export const getG25ReasoningChain = (chainId: string, project = activeProject(), signal?: AbortSignal) =>
  apiGet(`/api/g25/reasoning/chains/${enc(chainId)}?${scopeQuery(project)}`, signal);

export const createG25MemorySession = (project = activeProject()) =>
  apiPost('/api/g25/memory/sessions', { project });

export const storeG25Memory = (body: { session_id: string; role: string; content: string; project?: string }) =>
  apiPost('/api/g25/memory/store', { project: activeProject(), ...body });

export const getG25MemoryHistory = (sessionId: string, project?: string, owner?: string, signal?: AbortSignal) =>
  apiGet(`/api/g25/memory/history?${scopeQuery(project, owner, { session_id: sessionId })}`, signal);
