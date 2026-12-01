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
}

export interface SearchResponse {
  results: SearchResult[]
  total: number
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
