import type {
  FileContentResponse,
  FileListResponse,
  GraphNodeDetail,
  GraphResponse,
  QueryRequest,
  QueryResponse,
  Repository,
  SearchResponse,
} from './types'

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

export const getRepository = (id: string) => fetchJson<Repository>(`/repositories/${id}`)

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

export const listRepositoryFiles = (id: string, language?: string, search?: string) => {
  const params = new URLSearchParams()
  if (language) params.set('language', language)
  if (search) params.set('search', search)
  const qs = params.toString() ? `?${params.toString()}` : ''
  return fetchJson<FileListResponse>(`/repositories/${id}/files${qs}`)
}

export const getRepositoryFile = (id: string, path: string) =>
  fetchJson<FileContentResponse>(`/repositories/${id}/file?path=${encodeURIComponent(path)}`)

export const search = (queryText: string, repository_id?: string, k = 10) =>
  fetchJson<SearchResponse>('/search', {
    method: 'POST',
    body: JSON.stringify({ query: queryText, repository_id, k }),
  })

export const queryRepository = (data: QueryRequest) =>
  fetchJson<QueryResponse>('/query', {
    method: 'POST',
    body: JSON.stringify(data),
  })

export const query = queryRepository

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

export const getGraphNodeDetail = (repoId: string, nodeId: string) =>
  fetchJson<GraphNodeDetail>(`/repositories/${repoId}/graph/node/${encodeURIComponent(nodeId)}`)
