import { useCallback, useEffect, useState } from 'react'
import {
  createRepository,
  deleteRepository,
  getGraphNodeDetail,
  getIndexStatus,
  getRepositoryFile,
  getRepositoryGraph,
  indexRepository,
  listRepositories,
  listRepositoryFiles,
  queryRepository,
  uploadRepositoryZip,
} from './api'
import ChatPanel from './components/ChatPanel'
import GraphExplorer from './components/GraphExplorer'
import InspectorPanel from './components/InspectorPanel'
import Sidebar from './components/Sidebar'
import {
  Citation,
  FileContentResponse,
  FileEntry,
  GraphNodeDetail,
  GraphResponse,
  Repository,
} from './types'

export default function App() {
  const [repositories, setRepositories] = useState<Repository[]>([])
  const [selectedRepoId, setSelectedRepoId] = useState<string | null>(null)
  const [loadingRepos, setLoadingRepos] = useState(true)
  const [globalError, setGlobalError] = useState('')

  const [files, setFiles] = useState<FileEntry[]>([])
  const [ignoredCount, setIgnoredCount] = useState(0)
  const [loadingFiles, setLoadingFiles] = useState(false)
  const [languageFilter, setLanguageFilter] = useState('')
  const [fileSearch, setFileSearch] = useState('')

  const [activeTab, setActiveTab] = useState<'chat' | 'graph'>('chat')
  const [indexing, setIndexing] = useState(false)

  const [selectedFilePath, setSelectedFilePath] = useState<string | null>(null)
  const [fileContent, setFileContent] = useState<FileContentResponse | null>(null)
  const [highlightRange, setHighlightRange] = useState<{ start: number; end: number } | null>(null)
  const [loadingFile, setLoadingFile] = useState(false)
  const [fileError, setFileError] = useState('')

  const [graphData, setGraphData] = useState<GraphResponse | null>(null)
  const [loadingGraph, setLoadingGraph] = useState(false)
  const [graphError, setGraphError] = useState('')
  const [edgeFilters, setEdgeFilters] = useState<string[]>([
    'CONTAINS',
    'IMPORTS',
    'CALLS',
    'INHERITS',
    'TESTS',
  ])
  const [graphSearch, setGraphSearch] = useState('')
  const [focusNodeId, setFocusNodeId] = useState<string | null>(null)
  const [depth, setDepth] = useState(2)
  const [highlightedNodeId, setHighlightedNodeId] = useState<string | null>(null)
  const [selectedNodeDetail, setSelectedNodeDetail] = useState<GraphNodeDetail | null>(null)

  const selectedRepo = repositories.find((r) => r.id === selectedRepoId) ?? null

  const refreshRepos = useCallback(async (preferredId?: string) => {
    setLoadingRepos(true)
    setGlobalError('')
    try {
      const list = await listRepositories()
      setRepositories(list)
      setSelectedRepoId((prev) => {
        if (preferredId && list.some((r) => r.id === preferredId)) return preferredId
        if (prev && list.some((r) => r.id === prev)) return prev
        return list[0]?.id ?? null
      })
    } catch (err) {
      setGlobalError(err instanceof Error ? err.message : 'Failed to load repositories')
    } finally {
      setLoadingRepos(false)
    }
  }, [])

  useEffect(() => {
    refreshRepos()
  }, [refreshRepos])

  useEffect(() => {
    if (!selectedRepoId) {
      setFiles([])
      return
    }
    let cancelled = false
    setLoadingFiles(true)
    listRepositoryFiles(selectedRepoId, languageFilter || undefined, fileSearch || undefined)
      .then((res) => {
        if (!cancelled) {
          setFiles(res.files)
          setIgnoredCount(res.ignored_files_count)
        }
      })
      .catch(() => {
        if (!cancelled) setFiles([])
      })
      .finally(() => {
        if (!cancelled) setLoadingFiles(false)
      })
    return () => {
      cancelled = true
    }
  }, [selectedRepoId, languageFilter, fileSearch])

  useEffect(() => {
    if (!selectedRepoId || selectedRepo?.status !== 'indexed') {
      setGraphData(null)
      return
    }
    let cancelled = false
    setLoadingGraph(true)
    setGraphError('')
    getRepositoryGraph(selectedRepoId, {
      nodeId: focusNodeId || undefined,
      edgeTypes: edgeFilters,
      depth,
      maxNodes: 150,
      search: graphSearch || undefined,
    })
      .then((res) => {
        if (!cancelled) setGraphData(res)
      })
      .catch((err) => {
        if (!cancelled) setGraphError(err instanceof Error ? err.message : 'Failed to load graph')
      })
      .finally(() => {
        if (!cancelled) setLoadingGraph(false)
      })
    return () => {
      cancelled = true
    }
  }, [selectedRepoId, selectedRepo?.status, edgeFilters, depth, focusNodeId, graphSearch])

  const openFile = useCallback(
    async (filePath: string, range?: { start: number; end: number }) => {
      if (!selectedRepoId) return
      setSelectedFilePath(filePath)
      setHighlightRange(range ?? null)
      setLoadingFile(true)
      setFileError('')
      try {
        const res = await getRepositoryFile(selectedRepoId, filePath)
        setFileContent(res)
      } catch (err) {
        setFileError(err instanceof Error ? err.message : 'Failed to load file')
      } finally {
        setLoadingFile(false)
      }
    },
    [selectedRepoId]
  )

  const handleSelectNode = useCallback(
    async (nodeId: string) => {
      if (!selectedRepoId) return
      setHighlightedNodeId(nodeId)
      try {
        const detail = await getGraphNodeDetail(selectedRepoId, nodeId)
        setSelectedNodeDetail(detail)
        if (detail.file_path) {
          await openFile(detail.file_path, {
            start: detail.line_start || 1,
            end: detail.line_end || detail.line_start || 1,
          })
        }
      } catch {
        // Ignore transient node fetch error
      }
    },
    [selectedRepoId, openFile]
  )

  const handleCitationClick = useCallback(
    async (citation: Citation) => {
      if (!citation.valid) return
      const start = citation.line_start || 1
      const end = citation.line_end || start
      await openFile(citation.file_path, { start, end })
      setHighlightedNodeId(citation.chunk_id)
      if (selectedRepoId) {
        getGraphNodeDetail(selectedRepoId, citation.chunk_id)
          .then(setSelectedNodeDetail)
          .catch(() => {})
      }
    },
    [openFile, selectedRepoId]
  )

  const handleTriggerIndex = async (repoId: string) => {
    setIndexing(true)
    setGlobalError('')
    try {
      await indexRepository(repoId)
      const poll = async () => {
        const status = await getIndexStatus(repoId)
        if (status.status === 'indexing') {
          setTimeout(poll, 1000)
        } else {
          setIndexing(false)
          await refreshRepos(repoId)
        }
      }
      setTimeout(poll, 400)
    } catch (err) {
      setIndexing(false)
      setGlobalError(err instanceof Error ? err.message : 'Indexing failed')
    }
  }

  return (
    <div className="cg-app">
      <header className="cg-header">
        <div className="cg-brand">
          <span>CodeGraph</span>
          <span className="cg-brand-badge">CPU-first RAG + Code Graph</span>
        </div>
        <div className="cg-tabs" role="tablist">
          <button
            type="button"
            role="tab"
            aria-selected={activeTab === 'chat'}
            className={`cg-tab ${activeTab === 'chat' ? 'active' : ''}`}
            onClick={() => setActiveTab('chat')}
          >
            Chat &amp; Citations
          </button>
          <button
            type="button"
            role="tab"
            aria-selected={activeTab === 'graph'}
            className={`cg-tab ${activeTab === 'graph' ? 'active' : ''}`}
            onClick={() => setActiveTab('graph')}
          >
            Knowledge Graph
          </button>
        </div>
      </header>

      {globalError && (
        <div className="cg-alert error" style={{ margin: '8px 12px 0' }}>
          {globalError}
        </div>
      )}

      <div className="cg-workspace">
        <Sidebar
          repositories={repositories}
          selectedRepoId={selectedRepoId}
          selectedRepo={selectedRepo}
          files={files}
          ignoredCount={ignoredCount}
          selectedFilePath={selectedFilePath}
          languageFilter={languageFilter}
          fileSearch={fileSearch}
          loadingRepos={loadingRepos}
          loadingFiles={loadingFiles}
          indexing={indexing}
          onSelectRepo={(id) => {
            setSelectedRepoId(id)
            setFileContent(null)
            setSelectedNodeDetail(null)
            setFocusNodeId(null)
            setHighlightedNodeId(null)
          }}
          onAddLocalRepo={async (path, name) => {
            const created = await createRepository({ path, name })
            await refreshRepos(created.id)
          }}
          onUploadZip={async (file, name) => {
            const created = await uploadRepositoryZip(file, name)
            await refreshRepos(created.id)
          }}
          onDeleteRepo={async (id) => {
            await deleteRepository(id)
            setFileContent(null)
            setSelectedNodeDetail(null)
            await refreshRepos()
          }}
          onTriggerIndex={handleTriggerIndex}
          onSelectFile={(path) => openFile(path)}
          onLanguageFilterChange={setLanguageFilter}
          onFileSearchChange={setFileSearch}
        />

        <main className="cg-pane cg-pane-center">
          {activeTab === 'chat' ? (
            <ChatPanel
              repository={selectedRepo}
              onCitationClick={handleCitationClick}
              onQuery={queryRepository}
            />
          ) : (
            <GraphExplorer
              graphData={graphData}
              loading={loadingGraph}
              error={graphError}
              highlightedNodeId={highlightedNodeId}
              edgeFilters={edgeFilters}
              searchQuery={graphSearch}
              focusNodeId={focusNodeId}
              depth={depth}
              onEdgeFiltersChange={setEdgeFilters}
              onSearchQueryChange={setGraphSearch}
              onSelectNode={handleSelectNode}
              onFocusNode={(nid) => {
                setFocusNodeId(nid)
                if (nid) setActiveTab('graph')
              }}
              onDepthChange={setDepth}
            />
          )}
        </main>

        <InspectorPanel
          fileContent={fileContent}
          highlightRange={highlightRange}
          loadingFile={loadingFile}
          fileError={fileError}
          selectedNodeDetail={selectedNodeDetail}
          onSelectNode={handleSelectNode}
          onFocusNode={(nid) => {
            setFocusNodeId(nid)
            setActiveTab('graph')
          }}
        />
      </div>
    </div>
  )
}
