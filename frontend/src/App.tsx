import { useCallback, useEffect, useMemo, useRef, useState } from 'react'
import {
  Citation,
  clearRepositoryChats,
  createRepository,
  deleteRepository,
  FileContentResponse,
  FileEntry,
  getGraphNodeDetail,
  getIndexStatus,
  getRepositoryFile,
  getRepositoryGraph,
  getRuntimeSettings,
  GraphNodeDetail,
  GraphResponse,
  indexRepository,
  listRepositories,
  listRepositoryChats,
  listRepositoryFiles,
  queryRepository,
  Repository,
  RuntimeSettings,
  uploadRepositoryZip,
} from './api'
import Chat, { ChatTurnItem } from './components/Chat'
import CodeViewer from './components/CodeViewer'
import KnowledgeGraph from './components/KnowledgeGraph'

type TreeNode = { [name: string]: string | TreeNode }

function buildFileTree(files: FileEntry[]): TreeNode {
  const root: TreeNode = {}
  const sorted = [...files].sort((a, b) => a.path.localeCompare(b.path))
  for (const f of sorted) {
    const parts = f.path.split('/')
    let cur: TreeNode = root
    parts.forEach((seg, idx) => {
      if (idx === parts.length - 1) {
        cur[seg] = f.path
      } else {
        const next = cur[seg]
        if (!next || typeof next === 'string') {
          cur[seg] = {}
        }
        cur = cur[seg] as TreeNode
      }
    })
  }
  return root
}

function fileBadge(filePath: string): { label: string; cls: string } {
  const lower = filePath.toLowerCase()
  if (lower.endsWith('.tsx') || lower.endsWith('.jsx')) return { label: 'TSX', cls: 'alt' }
  if (lower.endsWith('.ts') || lower.endsWith('.js')) return { label: 'TS', cls: '' }
  if (lower.endsWith('.py')) return { label: 'PY', cls: '' }
  if (lower.endsWith('.md')) return { label: 'MD', cls: 'doc' }
  return { label: 'TXT', cls: 'doc' }
}

function FolderTree({
  node,
  depth,
  collapsed,
  selectedFilePath,
  lineCounts,
  onToggleDir,
  onOpenFile,
}: {
  node: TreeNode
  depth: number
  collapsed: Record<string, boolean>
  selectedFilePath: string | null
  lineCounts: Map<string, number>
  onToggleDir: (key: string) => void
  onOpenFile: (path: string) => void
}) {
  const entries = Object.entries(node).sort(([a, av], [b, bv]) => {
    const aIsFile = typeof av === 'string' ? 1 : 0
    const bIsFile = typeof bv === 'string' ? 1 : 0
    return aIsFile - bIsFile || a.localeCompare(b)
  })

  return (
    <>
      {entries.map(([name, val]) => {
        const padLeft = 6 + depth * 12
        if (typeof val === 'string') {
          const badge = fileBadge(val)
          const isSelected = selectedFilePath === val
          return (
            <button
              key={val}
              type="button"
              role="treeitem"
              aria-selected={isSelected}
              className={`cg-tree-row ${isSelected ? `sel ${badge.cls}` : ''}`}
              style={{ paddingLeft: padLeft }}
              onClick={() => onOpenFile(val)}
            >
              <span className="chev" />
              <span className={`cg-ficon ${badge.cls}`}>{badge.label}</span>
              <span style={{ overflow: 'hidden', textOverflow: 'ellipsis' }}>{name}</span>
              <span className="badge">{lineCounts.get(val) ?? ''}</span>
            </button>
          )
        }
        const dirKey = `${depth}:${name}`
        const isClosed = Boolean(collapsed[dirKey])
        return (
          <div key={dirKey} role="group">
            <button
              type="button"
              className={`cg-tree-row ${isClosed ? 'collapsed' : ''}`}
              style={{ paddingLeft: padLeft }}
              aria-expanded={!isClosed}
              onClick={() => onToggleDir(dirKey)}
            >
              <svg className="chev" width="10" height="10" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2.5">
                <path d="m6 9 6 6 6-6" />
              </svg>
              <svg width="13" height="13" viewBox="0 0 24 24" fill="currentColor" style={{ color: 'var(--dim)', flexShrink: 0 }}>
                <path d="M3 6a2 2 0 0 1 2-2h4l2 2h8a2 2 0 0 1 2 2v9a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2z" />
              </svg>
              <span style={{ overflow: 'hidden', textOverflow: 'ellipsis' }}>{name}</span>
            </button>
            {!isClosed && (
              <FolderTree
                node={val}
                depth={depth + 1}
                collapsed={collapsed}
                selectedFilePath={selectedFilePath}
                lineCounts={lineCounts}
                onToggleDir={onToggleDir}
                onOpenFile={onOpenFile}
              />
            )}
          </div>
        )
      })}
    </>
  )
}

export default function App() {
  const [theme, setTheme] = useState<'dark' | 'light'>('light')
  const [centerMode, setCenterMode] = useState<'graph' | 'chat'>('graph')
  const [showLabels, setShowLabels] = useState(true)

  const [repositories, setRepositories] = useState<Repository[]>([])
  const [selectedRepoId, setSelectedRepoId] = useState<string | null>(null)
  const [loadingRepos, setLoadingRepos] = useState(true)
  const [globalError, setGlobalError] = useState('')

  const [showRepoModal, setShowRepoModal] = useState(false)
  const [addMode, setAddMode] = useState<'zip' | 'local'>('zip')
  const [localPath, setLocalPath] = useState('')
  const [repoName, setRepoName] = useState('')
  const [dragOver, setDragOver] = useState(false)
  const [submittingRepo, setSubmittingRepo] = useState(false)
  const [formError, setFormError] = useState('')

  const [files, setFiles] = useState<FileEntry[]>([])
  const [loadingFiles, setLoadingFiles] = useState(false)
  const [collapsedDirs, setCollapsedDirs] = useState<Record<string, boolean>>({})
  const [indexing, setIndexing] = useState(false)

  const [searchText, setSearchText] = useState('')
  const [searchOpen, setSearchOpen] = useState(false)
  const [searchActiveIdx, setSearchActiveIdx] = useState(0)
  const [externalPrompt, setExternalPrompt] = useState<{ text: string; id: number } | null>(null)
  const searchInputRef = useRef<HTMLInputElement | null>(null)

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
  const [focusNodeId, setFocusNodeId] = useState<string | null>(null)
  const [depth, setDepth] = useState(2)
  const [highlightedNodeId, setHighlightedNodeId] = useState<string | null>(null)
  const [selectedNodeDetail, setSelectedNodeDetail] = useState<GraphNodeDetail | null>(null)
  const [runtimeSettings, setRuntimeSettings] = useState<RuntimeSettings | null>(null)
  const [chatTurnsByRepo, setChatTurnsByRepo] = useState<Record<string, ChatTurnItem[]>>({})

  const selectedRepo = repositories.find((r) => r.id === selectedRepoId) ?? null
  const fileTree = useMemo(() => buildFileTree(files), [files])
  const lineCounts = useMemo(
    () => new Map(files.map((f) => [f.path, f.line_count])),
    [files]
  )

  const searchMatches = useMemo(() => {
    const q = searchText.trim().toLowerCase()
    if (!q) return []
    return files.filter((f) => f.path.toLowerCase().includes(q)).slice(0, 8)
  }, [files, searchText])

  useEffect(() => {
    document.documentElement.dataset.theme = theme
  }, [theme])

  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if ((e.metaKey || e.ctrlKey) && e.key.toLowerCase() === 'k') {
        e.preventDefault()
        searchInputRef.current?.focus()
      }
    }
    window.addEventListener('keydown', onKey)
    return () => window.removeEventListener('keydown', onKey)
  }, [])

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
    getRuntimeSettings().then(setRuntimeSettings).catch(() => {})
  }, [refreshRepos])

  useEffect(() => {
    if (!selectedRepoId) {
      setFiles([])
      return
    }
    let cancelled = false
    setLoadingFiles(true)
    listRepositoryFiles(selectedRepoId)
      .then((res) => {
        if (!cancelled) setFiles(res.files)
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
  }, [selectedRepoId])

  useEffect(() => {
    if (!selectedRepoId) return
    let cancelled = false
    listRepositoryChats(selectedRepoId)
      .then((records) => {
        if (cancelled) return
        setChatTurnsByRepo((prev) => {
          const existing = prev[selectedRepoId] ?? []
          if (existing.length > 0 && records.length === 0) return prev
          const hydrated: ChatTurnItem[] = records.map((rec) => ({
            id: rec.id,
            question: rec.question,
            response: {
              answer: rec.answer,
              citations: rec.citations,
              chunks_used: rec.chunks_used,
              evidence: rec.evidence,
              query: rec.question,
              repository_id: rec.repository_id,
              revision_id: rec.revision_id,
              abstained: rec.abstained,
              diagnostics: {},
            },
          }))
          return { ...prev, [selectedRepoId]: hydrated }
        })
      })
      .catch(() => {})
    return () => {
      cancelled = true
    }
  }, [selectedRepoId])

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
  }, [selectedRepoId, selectedRepo?.status, edgeFilters, depth, focusNodeId])

  const handleTurnsChange = useCallback(
    (repoId: string, updater: (prev: ChatTurnItem[]) => ChatTurnItem[]) => {
      setChatTurnsByRepo((prev) => ({
        ...prev,
        [repoId]: updater(prev[repoId] ?? []),
      }))
    },
    []
  )

  const handleClearHistory = useCallback(async (repoId: string) => {
    setChatTurnsByRepo((prev) => ({ ...prev, [repoId]: [] }))
    await clearRepositoryChats(repoId).catch(() => {})
  }, [])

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
        const matchingModule = graphData?.nodes.find((n) => n.file_path === filePath)
        if (matchingModule) {
          setHighlightedNodeId(matchingModule.id)
          getGraphNodeDetail(selectedRepoId, matchingModule.id)
            .then(setSelectedNodeDetail)
            .catch(() => {})
        }
      } catch (err) {
        setFileError(err instanceof Error ? err.message : 'Failed to load file')
      } finally {
        setLoadingFile(false)
      }
    },
    [selectedRepoId, graphData]
  )

  const handleSelectNode = useCallback(
    async (nodeId: string) => {
      if (!selectedRepoId) return
      setHighlightedNodeId(nodeId)
      try {
        const detail = await getGraphNodeDetail(selectedRepoId, nodeId)
        setSelectedNodeDetail(detail)
        if (detail.file_path) {
          setSelectedFilePath(detail.file_path)
          setHighlightRange({
            start: detail.line_start || 1,
            end: detail.line_end || detail.line_start || 1,
          })
          setLoadingFile(true)
          const res = await getRepositoryFile(selectedRepoId, detail.file_path)
          setFileContent(res)
          setLoadingFile(false)
        }
      } catch {
        setLoadingFile(false)
      }
    },
    [selectedRepoId]
  )

  const handleCitationClick = useCallback(
    async (citation: Citation) => {
      if (!citation.valid) return
      await openFile(citation.file_path, {
        start: citation.line_start || 1,
        end: citation.line_end || citation.line_start || 1,
      })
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

  const handleLocalSubmit = async (e: React.FormEvent) => {
    e.preventDefault()
    if (!localPath.trim()) return
    setSubmittingRepo(true)
    setFormError('')
    try {
      const created = await createRepository({
        path: localPath.trim(),
        name: repoName.trim() || undefined,
      })
      setLocalPath('')
      setRepoName('')
      setShowRepoModal(false)
      await refreshRepos(created.id)
    } catch (err) {
      setFormError(err instanceof Error ? err.message : 'Failed to add repository')
    } finally {
      setSubmittingRepo(false)
    }
  }

  const uploadZipFile = async (file: File) => {
    setSubmittingRepo(true)
    setFormError('')
    try {
      const created = await uploadRepositoryZip(file, repoName.trim() || undefined)
      setRepoName('')
      setShowRepoModal(false)
      await refreshRepos(created.id)
    } catch (err) {
      setFormError(err instanceof Error ? err.message : 'ZIP upload failed')
    } finally {
      setSubmittingRepo(false)
    }
  }

  const handleSearchKeyDown = (e: React.KeyboardEvent<HTMLInputElement>) => {
    if (e.key === 'ArrowDown') {
      e.preventDefault()
      setSearchActiveIdx((i) => Math.min(i + 1, Math.max(0, searchMatches.length - 1)))
    } else if (e.key === 'ArrowUp') {
      e.preventDefault()
      setSearchActiveIdx((i) => Math.max(0, i - 1))
    } else if (e.key === 'Escape') {
      setSearchText('')
      setSearchOpen(false)
      searchInputRef.current?.blur()
    } else if (e.key === 'Enter' && searchText.trim()) {
      e.preventDefault()
      if (searchMatches[searchActiveIdx] && !searchText.includes(' ')) {
        openFile(searchMatches[searchActiveIdx].path)
        setSearchText('')
        setSearchOpen(false)
      } else {
        setCenterMode('chat')
        setExternalPrompt({ text: searchText.trim(), id: Date.now() })
        setSearchText('')
        setSearchOpen(false)
      }
    }
  }

  return (
    <div className="cg-app">
      <header className="cg-header">
        <div className="cg-brand">
          <img src="/symbol.png" alt="17" className="cg-symbol-mark" />
          <span>codegraph</span>
        </div>

        <div className="cg-crumb">
          <span>repo</span>
          <span>/</span>
          <button
            type="button"
            className="cg-repo-btn"
            onClick={() => setShowRepoModal(true)}
            title="Manage or add repositories"
          >
            <span>{selectedRepo ? selectedRepo.name : 'Select / Add'}</span>
          </button>
          <button
            type="button"
            className="cg-btn-ghost"
            onClick={() => setShowRepoModal(true)}
          >
            + Add
          </button>
        </div>

        <div className="cg-search">
          <svg className="cg-search-ico" width="13" height="13" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" aria-hidden="true">
            <circle cx="11" cy="11" r="7" />
            <path d="m20 20-3.5-3.5" />
          </svg>
          <input
            ref={searchInputRef}
            type="text"
            aria-label="Global codebase search"
            placeholder="Search files or ask a question…"
            value={searchText}
            onFocus={() => setSearchOpen(true)}
            onBlur={() => setTimeout(() => setSearchOpen(false), 120)}
            onChange={(e) => {
              setSearchText(e.target.value)
              setSearchActiveIdx(0)
              setSearchOpen(true)
            }}
            onKeyDown={handleSearchKeyDown}
          />
          <span className="cg-kbd">⌘ K</span>

          {searchOpen && searchText.trim() && (
            <div className="cg-results" role="listbox">
              {searchMatches.map((m, idx) => {
                const badge = fileBadge(m.path)
                const name = m.path.split('/').pop() || m.path
                return (
                  <button
                    key={m.path}
                    type="button"
                    role="option"
                    aria-selected={idx === searchActiveIdx}
                    className={idx === searchActiveIdx ? 'active' : ''}
                    onMouseDown={(e) => {
                      e.preventDefault()
                      openFile(m.path)
                      setSearchText('')
                      setSearchOpen(false)
                    }}
                  >
                    <span className={`cg-ficon ${badge.cls}`}>{badge.label}</span>
                    <span>{name}</span>
                    <span className="path">{m.path}</span>
                  </button>
                )
              })}
              {selectedRepo?.status === 'indexed' && (
                <button
                  type="button"
                  role="option"
                  onMouseDown={(e) => {
                    e.preventDefault()
                    setCenterMode('chat')
                    setExternalPrompt({ text: searchText.trim(), id: Date.now() })
                    setSearchText('')
                    setSearchOpen(false)
                  }}
                >
                  <span className="cg-ficon">AI</span>
                  <span>Ask AI: &ldquo;{searchText.trim()}&rdquo;</span>
                </button>
              )}
            </div>
          )}
        </div>

        <div className="cg-hdr-right">
          {selectedRepo && (
            <span className="cg-pill">
              <span className={`cg-dot ${selectedRepo.status}`} />
              rev {selectedRepo.revision.slice(0, 7)} · {selectedRepo.status}
            </span>
          )}
          <button
            type="button"
            className="cg-icon-pill"
            aria-label="Toggle theme"
            title="Toggle Graphite / Light background"
            onClick={() => setTheme((t) => (t === 'dark' ? 'light' : 'dark'))}
          >
            {theme === 'dark' ? '☀' : '☾'}
          </button>
          <img
            src="/symbol.png"
            alt="17"
            className="cg-symbol-mark cg-symbol-round"
            title={runtimeSettings?.llm_model || 'CodeGraph'}
          />
        </div>
      </header>

      <div className="cg-panes">
        <aside className="cg-aside" aria-label="File explorer">
          <div className="cg-pane-h">
            <span>Explorer</span>
            <span>{files.length} files</span>
          </div>

          {globalError && <div className="cg-alert error">{globalError}</div>}

          <div className="cg-tree" role="tree">
            {loadingRepos || loadingFiles ? (
              <div style={{ padding: 10, color: 'var(--dim)' }}>Loading…</div>
            ) : !selectedRepo ? (
              <div style={{ padding: 10, color: 'var(--muted)' }}>
                <p style={{ marginBottom: 8 }}>No repositories yet.</p>
                <button
                  type="button"
                  className="cg-btn-primary"
                  onClick={() => setShowRepoModal(true)}
                >
                  + Add Repo
                </button>
              </div>
            ) : files.length === 0 ? (
              <div style={{ padding: 10, color: 'var(--dim)' }}>No files found.</div>
            ) : (
              <FolderTree
                node={fileTree}
                depth={0}
                collapsed={collapsedDirs}
                selectedFilePath={selectedFilePath}
                lineCounts={lineCounts}
                onToggleDir={(k) =>
                  setCollapsedDirs((prev) => ({ ...prev, [k]: !prev[k] }))
                }
                onOpenFile={(p) => openFile(p)}
              />
            )}
          </div>

          <div className="cg-side-foot">
            <div className="cg-stat">
              <span>Files</span>
              <b>{selectedRepo?.total_files ?? 0}</b>
            </div>
            <div className="cg-stat">
              <span>Chunks</span>
              <b>{selectedRepo?.total_chunks ?? 0}</b>
            </div>
            <div className="cg-stat">
              <span>Relations</span>
              <b style={{ color: 'var(--cyan)' }}>{graphData?.total_edges ?? 0}</b>
            </div>
            {selectedRepo && (
              <button
                type="button"
                className="cg-btn-ghost"
                style={{ marginTop: 4 }}
                disabled={indexing || selectedRepo.status === 'indexing'}
                onClick={() => handleTriggerIndex(selectedRepo.id)}
              >
                {indexing || selectedRepo.status === 'indexing'
                  ? 'Indexing…'
                  : selectedRepo.status === 'indexed'
                    ? 'Re-index Repo'
                    : 'Index Repo'}
              </button>
            )}
          </div>
        </aside>

        <main
          className={`cg-center ${centerMode === 'graph' ? 'graph-mode' : ''}`}
          aria-label="Workspace canvas"
        >
          <div className="cg-toolbar">
            <div className="cg-tb" role="tablist" aria-label="Workspace view">
              <button
                type="button"
                role="tab"
                aria-selected={centerMode === 'graph'}
                className={centerMode === 'graph' ? 'on' : ''}
                onClick={() => setCenterMode('graph')}
              >
                Knowledge Graph
              </button>
              <button
                type="button"
                role="tab"
                aria-selected={centerMode === 'chat'}
                className={centerMode === 'chat' ? 'on' : ''}
                onClick={() => setCenterMode('chat')}
              >
                Ask AI
              </button>
            </div>

            {centerMode === 'graph' && (
              <div className="cg-minimeta">
                <b>Force layout</b>
                <br />
                drag · scroll to zoom · click node
              </div>
            )}
          </div>

          {centerMode === 'graph' ? (
            <KnowledgeGraph
              graphData={graphData}
              loading={loadingGraph}
              error={graphError}
              highlightedNodeId={highlightedNodeId}
              edgeFilters={edgeFilters}
              focusNodeId={focusNodeId}
              depth={depth}
              showLabels={showLabels}
              theme={theme}
              onEdgeFiltersChange={setEdgeFilters}
              onSelectNode={handleSelectNode}
              onFocusNode={setFocusNodeId}
              onDepthChange={setDepth}
              onToggleLabels={() => setShowLabels((v) => !v)}
            />
          ) : (
            <Chat
              repository={selectedRepo}
              turns={selectedRepo ? (chatTurnsByRepo[selectedRepo.id] ?? []) : []}
              externalPrompt={externalPrompt}
              indexing={indexing}
              onTurnsChange={handleTurnsChange}
              onClearHistory={handleClearHistory}
              onCitationClick={handleCitationClick}
              onShowInGraph={(nodeId) => {
                if (nodeId) setFocusNodeId(nodeId)
                setCenterMode('graph')
              }}
              onOpenRepoModal={() => setShowRepoModal(true)}
              onTriggerIndex={handleTriggerIndex}
              onQuery={queryRepository}
            />
          )}
        </main>

        <CodeViewer
          fileContent={fileContent}
          highlightRange={highlightRange}
          loadingFile={loadingFile}
          fileError={fileError}
          selectedNodeDetail={selectedNodeDetail}
          onSelectNode={handleSelectNode}
          onFocusNode={(nid) => {
            setFocusNodeId(nid)
            setCenterMode('graph')
          }}
        />
      </div>

      <footer className="cg-footer">
        <span className="ok">● {selectedRepo?.status === 'indexed' ? 'Graph synced' : 'Ready'}</span>
        <span>
          LLM: {runtimeSettings?.llm_model || 'configured'} · {runtimeSettings?.embedding_device || 'cpu'}
        </span>
        <span>{selectedFilePath || 'No file selected'}</span>
        <span style={{ marginLeft: 'auto' }}>UTF-8 · LF</span>
      </footer>

      {showRepoModal && (
        <div className="cg-modal-backdrop" onClick={() => setShowRepoModal(false)}>
          <div className="cg-modal" onClick={(e) => e.stopPropagation()}>
            <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center' }}>
              <strong style={{ fontFamily: 'var(--sans)', fontSize: 14 }}>Repositories</strong>
              <button type="button" className="cg-btn-ghost" onClick={() => setShowRepoModal(false)}>
                Close
              </button>
            </div>

            <div style={{ display: 'flex', gap: 6 }}>
              <button
                type="button"
                className={addMode === 'zip' ? 'cg-btn-primary' : 'cg-btn-ghost'}
                onClick={() => setAddMode('zip')}
              >
                Upload ZIP
              </button>
              <button
                type="button"
                className={addMode === 'local' ? 'cg-btn-primary' : 'cg-btn-ghost'}
                onClick={() => setAddMode('local')}
              >
                Local Folder
              </button>
            </div>

            {formError && <div className="cg-alert error">{formError}</div>}

            <input
              type="text"
              className="cg-input"
              placeholder="Optional display name"
              value={repoName}
              onChange={(e) => setRepoName(e.target.value)}
            />

            {addMode === 'zip' ? (
              <label
                className={`cg-dropzone ${dragOver ? 'over' : ''}`}
                onDragOver={(e) => {
                  e.preventDefault()
                  setDragOver(true)
                }}
                onDragLeave={() => setDragOver(false)}
                onDrop={(e) => {
                  e.preventDefault()
                  setDragOver(false)
                  const f = e.dataTransfer.files?.[0]
                  if (f) uploadZipFile(f)
                }}
              >
                <strong>{submittingRepo ? 'Uploading…' : 'Drop a .zip archive here'}</strong>
                <span style={{ color: 'var(--muted)' }}>or click to select a repository ZIP</span>
                <input
                  type="file"
                  accept=".zip"
                  disabled={submittingRepo}
                  onChange={(e) => {
                    const f = e.target.files?.[0]
                    if (f) uploadZipFile(f)
                    e.target.value = ''
                  }}
                  style={{ display: 'none' }}
                />
              </label>
            ) : (
              <form onSubmit={handleLocalSubmit} style={{ display: 'flex', gap: 8 }}>
                <input
                  type="text"
                  className="cg-input"
                  placeholder="/path/to/local/repository"
                  value={localPath}
                  onChange={(e) => setLocalPath(e.target.value)}
                />
                <button
                  type="submit"
                  className="cg-btn-primary"
                  disabled={submittingRepo || !localPath.trim()}
                >
                  {submittingRepo ? 'Adding…' : 'Add'}
                </button>
              </form>
            )}

            {repositories.length > 0 && (
              <div style={{ display: 'flex', flexDirection: 'column', gap: 6 }}>
                <div style={{ color: 'var(--muted)', fontSize: 11 }}>Saved Repositories</div>
                {repositories.map((repo) => (
                  <div
                    key={repo.id}
                    className={`cg-repo-item ${repo.id === selectedRepoId ? 'active' : ''}`}
                  >
                    <button
                      type="button"
                      style={{ textAlign: 'left', flex: 1 }}
                      onClick={() => {
                        setSelectedRepoId(repo.id)
                        setFileContent(null)
                        setSelectedNodeDetail(null)
                        setShowRepoModal(false)
                      }}
                    >
                      <div style={{ fontWeight: 600 }}>{repo.name}</div>
                      <div style={{ fontSize: 10.5, color: 'var(--muted)' }}>
                        {repo.status} · {repo.total_files} files · {repo.total_chunks} chunks
                      </div>
                    </button>
                    <button
                      type="button"
                      className="cg-btn-ghost"
                      onClick={() => handleTriggerIndex(repo.id)}
                    >
                      Index
                    </button>
                    <button
                      type="button"
                      className="cg-btn-ghost"
                      style={{ color: 'var(--danger)' }}
                      onClick={async () => {
                        await deleteRepository(repo.id)
                        setFileContent(null)
                        setSelectedNodeDetail(null)
                        await refreshRepos()
                      }}
                    >
                      Delete
                    </button>
                  </div>
                ))}
              </div>
            )}
          </div>
        </div>
      )}
    </div>
  )
}
