export type RepoStatus = 'discovered' | 'indexing' | 'indexed' | 'error'

export interface Repository {
  id: string
  name: string
  path: string
  revision: string
  status: RepoStatus
  total_files: number
  total_chunks: number
  ignored_files_count?: number
  languages?: Record<string, number>
  source_type?: string
  error?: string | null
}

export interface FileEntry {
  path: string
  extension: string
  language: string
  size_bytes: number
  line_count: number
}

export interface FileListResponse {
  repository_id: string
  files: FileEntry[]
  total: number
  ignored_files_count: number
}

export interface FileContentResponse {
  repository_id: string
  revision: string
  path: string
  language: string
  line_count: number
  content: string
}

export interface Citation {
  chunk_id: string
  file_path: string
  symbol: string | null
  lines: string
  line_start?: number
  line_end?: number
  revision_id?: string
  valid: boolean
}

export interface EvidenceItem {
  chunk_id: string
  file_path: string
  symbol_name: string | null
  symbol_type: string | null
  chunk_type: string
  line_start: number
  line_end: number
  score: number
  source_reason: string
  is_graph_expanded: boolean
  content: string
}

export interface QueryRequest {
  question: string
  repository_id: string
  k?: number
  alpha?: number
  mode?: 'hybrid' | 'vector' | 'bm25'
  fusion?: 'rrf' | 'linear'
  expand_graph?: boolean
  rerank?: boolean
  temperature?: number
  max_tokens?: number
}

export interface QueryResponse {
  answer: string
  citations: Citation[]
  chunks_used: number
  evidence: EvidenceItem[]
  query: string
  repository_id: string
  revision_id: string
  abstained: boolean
  diagnostics: Record<string, unknown>
}

export interface GraphNode {
  id: string
  chunk_type: string
  symbol_name: string | null
  symbol_type?: string | null
  file_path: string
  language?: string
  line_start: number
  line_end: number
  is_test?: boolean
}

export interface GraphEdge {
  source: string
  target: string
  edge_type: string
  edge_types?: string[]
  confidence?: number
  provenance?: string
}

export interface GraphResponse {
  repository_id: string
  total_nodes: number
  total_edges: number
  truncated: boolean
  nodes: GraphNode[]
  edges: GraphEdge[]
}

export interface GraphNodeDetail extends GraphNode {
  content?: string
  outbound: Array<{
    target: string
    symbol_name: string | null
    file_path: string
    edge_type: string
    confidence: number
  }>
  inbound: Array<{
    source: string
    symbol_name: string | null
    file_path: string
    edge_type: string
    confidence: number
  }>
  callers: string[]
  callees: string[]
}

const API_BASE = '/api/v1'

async function fetchJson<T>(endpoint: string, options?: RequestInit): Promise<T> {
  const isFormData = options?.body instanceof FormData
  const response = await fetch(`${API_BASE}${endpoint}`, {
    headers: isFormData
      ? options?.headers
      : { 'Content-Type': 'application/json', ...options?.headers },
    ...options,
  })

  if (!response.ok) {
    const error = await response.json().catch(() => ({ detail: `HTTP ${response.status}` }))
    throw new Error(error.detail || `HTTP ${response.status}`)
  }

  if (response.status === 204) {
    return undefined as T
  }
  return response.json()
}

export const listRepositories = () => fetchJson<Repository[]>('/repositories')

export const createRepository = (data: { path: string; name?: string; revision?: string }) =>
  fetchJson<Repository>('/repositories', {
    method: 'POST',
    body: JSON.stringify(data),
  })

export const uploadRepositoryZip = (file: File, name?: string) => {
  const form = new FormData()
  form.append('file', file)
  if (name) form.append('name', name)
  return fetchJson<Repository>('/repositories/upload', {
    method: 'POST',
    body: form,
  })
}

export const deleteRepository = (id: string) =>
  fetchJson<void>(`/repositories/${id}`, { method: 'DELETE' })

export const indexRepository = (id: string) =>
  fetchJson<{ message: string; repository_id: string; job_id: string }>(`/repositories/${id}/index`, {
    method: 'POST',
  })

export const getIndexStatus = (id: string) =>
  fetchJson<{ repository_id: string; status: string; total_chunks: number; error?: string }>(
    `/repositories/${id}/index/status`
  )

export const listRepositoryFiles = (id: string, language?: string, searchText?: string) => {
  const params = new URLSearchParams()
  if (language) params.set('language', language)
  if (searchText) params.set('search', searchText)
  const qs = params.toString() ? `?${params.toString()}` : ''
  return fetchJson<FileListResponse>(`/repositories/${id}/files${qs}`)
}

export const getRepositoryFile = (id: string, path: string) =>
  fetchJson<FileContentResponse>(`/repositories/${id}/file?path=${encodeURIComponent(path)}`)

export const queryRepository = (data: QueryRequest) =>
  fetchJson<QueryResponse>('/query', {
    method: 'POST',
    body: JSON.stringify(data),
  })

export const getRepositoryGraph = (
  id: string,
  opts?: { nodeId?: string; edgeTypes?: string[]; depth?: number; maxNodes?: number; search?: string }
) => {
  const params = new URLSearchParams()
  if (opts?.nodeId) params.set('node_id', opts.nodeId)
  if (opts?.edgeTypes && opts.edgeTypes.length > 0) params.set('edge_type', opts.edgeTypes.join(','))
  if (opts?.depth) params.set('depth', String(opts.depth))
  if (opts?.maxNodes) params.set('max_nodes', String(opts.maxNodes))
  if (opts?.search) params.set('search', opts.search)
  const qs = params.toString() ? `?${params.toString()}` : ''
  return fetchJson<GraphResponse>(`/repositories/${id}/graph${qs}`)
}

export interface SearchResult {
  chunk_id: string
  content: string
  file_path: string
  symbol_name: string | null
  symbol_type: string | null
  chunk_type: string
  line_start: number
  line_end: number
  score: number
  repository_id: string
  signals: Record<string, unknown>
}

export interface SearchResponse {
  results: SearchResult[]
  total: number
}

export interface RuntimeSettings {
  llm_provider: string
  llm_model: string
  llm_base_url: string
  has_api_key: boolean
  embedding_provider: string
  embedding_model: string
  embedding_device: string
}

export const getGraphNodeDetail = (repoId: string, nodeId: string) =>
  fetchJson<GraphNodeDetail>(`/repositories/${repoId}/graph/node/${encodeURIComponent(nodeId)}`)

export const searchRepository = (data: {
  query: string
  repository_id: string
  k?: number
  alpha?: number
  mode?: 'hybrid' | 'vector' | 'bm25'
  fusion?: 'rrf' | 'linear'
}) =>
  fetchJson<SearchResponse>('/search', {
    method: 'POST',
    body: JSON.stringify(data),
  })

export interface ChatTurnRecord {
  id: string
  repository_id: string
  question: string
  answer: string
  citations: Citation[]
  evidence: EvidenceItem[]
  chunks_used: number
  revision_id: string
  abstained: boolean
  created_at: string
}

export const getRuntimeSettings = () => fetchJson<RuntimeSettings>('/settings')

export interface VoiceStatus {
  available: boolean
  voice_cloning_enabled: boolean
  has_custom_voice: boolean
  custom_voice_name: string | null
  active_voice: string
  catalog_voices: string[]
  error?: string | null
}

export const listRepositoryChats = (id: string) =>
  fetchJson<ChatTurnRecord[]>(`/repositories/${id}/chats`)

export const clearRepositoryChats = (id: string) =>
  fetchJson<void>(`/repositories/${id}/chats`, { method: 'DELETE' })

export const getVoiceStatus = () => fetchJson<VoiceStatus>('/voice/status')

export const uploadVoiceReference = (file: File) => {
  const form = new FormData()
  form.append('file', file)
  return fetchJson<VoiceStatus>('/voice/reference', {
    method: 'POST',
    body: form,
  })
}

export const deleteVoiceReference = () =>
  fetchJson<void>('/voice/reference', { method: 'DELETE' })

export async function speakText(text: string, voice?: string): Promise<Blob> {
  const response = await fetch(`${API_BASE}/voice/speak`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ text, voice }),
  })
  if (!response.ok) {
    const err = await response.json().catch(() => ({ detail: `HTTP ${response.status}` }))
    throw new Error(err.detail || `HTTP ${response.status}`)
  }
  return response.blob()
}
