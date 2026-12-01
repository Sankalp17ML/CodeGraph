import { useEffect, useRef, useState } from 'react'
import { GraphNode, GraphResponse } from '../types'

interface GraphExplorerProps {
  graphData: GraphResponse | null
  loading: boolean
  error: string
  highlightedNodeId: string | null
  edgeFilters: string[]
  searchQuery: string
  focusNodeId: string | null
  depth: number
  onEdgeFiltersChange: (types: string[]) => void
  onSearchQueryChange: (q: string) => void
  onSelectNode: (nodeId: string) => void
  onFocusNode: (nodeId: string | null) => void
  onDepthChange: (d: number) => void
}

const ALL_EDGE_TYPES = ['CONTAINS', 'IMPORTS', 'CALLS', 'INHERITS', 'TESTS']

const NODE_COLORS: Record<string, string> = {
  module: '#38bdf8',
  class: '#a78bfa',
  function: '#34d399',
  method: '#fbbf24',
  documentation: '#f472b6',
  fallback: '#94a3b8',
}

const EDGE_COLORS: Record<string, string> = {
  CONTAINS: '#475569',
  IMPORTS: '#38bdf8',
  CALLS: '#34d399',
  INHERITS: '#a78bfa',
  TESTS: '#f472b6',
}

export default function GraphExplorer({
  graphData,
  loading,
  error,
  highlightedNodeId,
  edgeFilters,
  searchQuery,
  focusNodeId,
  depth,
  onEdgeFiltersChange,
  onSearchQueryChange,
  onSelectNode,
  onFocusNode,
  onDepthChange,
}: GraphExplorerProps) {
  const [viewMode, setViewMode] = useState<'3d' | '2d'>('3d')
  const [webglError, setWebglError] = useState(false)
  const containerRef = useRef<HTMLDivElement | null>(null)

  useEffect(() => {
    if (viewMode !== '3d' || !graphData || !containerRef.current) return
    let disposed = false
    let graphInstance: { _destructor?: () => void } | null = null

    const init3D = async () => {
      try {
        const mod = await import('3d-force-graph')
        if (disposed || !containerRef.current) return
        const ForceGraph3D = mod.default
        containerRef.current.innerHTML = ''
        const nodes = graphData.nodes.map((n) => ({ ...n }))
        const links = graphData.edges.map((e) => ({ ...e }))

        const fg = new ForceGraph3D(containerRef.current)
          .width(containerRef.current.clientWidth || 640)
          .height(450)
          .backgroundColor('#090e1a')
          .graphData({ nodes, links })
          .nodeLabel((node: object) => {
            const n = node as GraphNode
            return `${n.symbol_name || n.file_path} (${n.chunk_type})`
          })
          .nodeColor((node: object) => {
            const n = node as GraphNode
            if (n.id === highlightedNodeId || n.id === focusNodeId) return '#ffffff'
            return NODE_COLORS[n.chunk_type] || '#94a3b8'
          })
          .nodeVal((node: object) => {
            const n = node as GraphNode
            return n.id === highlightedNodeId ? 10 : n.chunk_type === 'module' ? 6 : 3
          })
          .linkColor((link: object) => {
            const e = link as { edge_type?: string }
            return EDGE_COLORS[e.edge_type || ''] || '#64748b'
          })
          .linkDirectionalArrowLength(3.5)
          .linkDirectionalArrowRelPos(1)
          .onNodeClick((node: object) => {
            const n = node as GraphNode
            onSelectNode(n.id)
          })

        graphInstance = fg as unknown as { _destructor?: () => void }
        setWebglError(false)
      } catch {
        if (!disposed) {
          setWebglError(true)
          setViewMode('2d')
        }
      }
    }

    init3D()
    return () => {
      disposed = true
      if (graphInstance?._destructor) {
        graphInstance._destructor()
      }
    }
  }, [viewMode, graphData, highlightedNodeId, focusNodeId, onSelectNode])

  const toggleEdgeType = (edgeType: string) => {
    if (edgeFilters.includes(edgeType)) {
      onEdgeFiltersChange(edgeFilters.filter((t) => t !== edgeType))
    } else {
      onEdgeFiltersChange([...edgeFilters, edgeType])
    }
  }

  return (
    <div className="cg-scroll">
      <div className="cg-card">
        <div className="cg-row" style={{ justifyContent: 'space-between', flexWrap: 'wrap', marginBottom: 8 }}>
          <div className="cg-row">
            <button
              type="button"
              className={`cg-tab ${viewMode === '3d' ? 'active' : ''}`}
              onClick={() => setViewMode('3d')}
            >
              3D Graph
            </button>
            <button
              type="button"
              className={`cg-tab ${viewMode === '2d' ? 'active' : ''}`}
              onClick={() => setViewMode('2d')}
            >
              2D / List Fallback
            </button>
          </div>
          <div className="cg-row">
            <label style={{ fontSize: 12, color: 'var(--muted)' }}>
              Depth:
              <select
                aria-label="Graph expansion depth"
                className="cg-select"
                style={{ width: 'auto', marginLeft: 6 }}
                value={depth}
                onChange={(e) => onDepthChange(Number(e.target.value))}
              >
                <option value={1}>1 hop</option>
                <option value={2}>2 hops</option>
                <option value={3}>3 hops</option>
              </select>
            </label>
            {focusNodeId && (
              <button
                type="button"
                className="cg-btn cg-btn-secondary"
                onClick={() => onFocusNode(null)}
              >
                Clear Focus
              </button>
            )}
          </div>
        </div>

        <div className="cg-row" style={{ marginBottom: 8 }}>
          <input
            type="text"
            aria-label="Search graph nodes"
            className="cg-input"
            placeholder="Focus symbol or file name…"
            value={searchQuery}
            onChange={(e) => onSearchQueryChange(e.target.value)}
          />
        </div>

        <div className="cg-row" style={{ flexWrap: 'wrap' }}>
          {ALL_EDGE_TYPES.map((etype) => (
            <label
              key={etype}
              className="cg-pill"
              style={{ cursor: 'pointer', borderColor: EDGE_COLORS[etype] }}
            >
              <input
                type="checkbox"
                checked={edgeFilters.includes(etype)}
                onChange={() => toggleEdgeType(etype)}
              />
              {etype}
            </label>
          ))}
        </div>
      </div>

      {webglError && (
        <div className="cg-alert info">
          WebGL is unavailable in this environment; showing the 2D / List graph view.
        </div>
      )}

      {error && <div className="cg-alert error">{error}</div>}
      {loading && <p style={{ color: 'var(--muted)', fontSize: 13 }}>Loading code graph…</p>}

      {graphData && !loading && (
        <>
          <div style={{ fontSize: 12, color: 'var(--muted)', marginBottom: 8 }}>
            Showing {graphData.nodes.length} of {graphData.total_nodes} nodes ·{' '}
            {graphData.edges.length} edges
            {graphData.truncated ? ' (filtered/capped for readability)' : ''}
          </div>

          {viewMode === '3d' ? (
            <div ref={containerRef} className="cg-graph-canvas" data-testid="graph-3d-canvas" />
          ) : (
            <div className="cg-card" data-testid="graph-2d-fallback">
              <span className="cg-label">Nodes ({graphData.nodes.length})</span>
              <div style={{ display: 'grid', gap: 6, marginBottom: 12 }}>
                {graphData.nodes.map((node) => (
                  <div
                    key={node.id}
                    className="cg-row"
                    style={{
                      justifyContent: 'space-between',
                      padding: '6px 8px',
                      borderRadius: 6,
                      border:
                        node.id === highlightedNodeId
                          ? '1px solid var(--accent)'
                          : '1px solid var(--border)',
                    }}
                  >
                    <button
                      type="button"
                      style={{
                        background: 'none',
                        border: 'none',
                        textAlign: 'left',
                        cursor: 'pointer',
                        flex: 1,
                      }}
                      onClick={() => onSelectNode(node.id)}
                    >
                      <strong>{node.symbol_name || node.file_path}</strong>{' '}
                      <span className="cg-pill">{node.chunk_type}</span>
                      <div style={{ fontSize: 11, color: 'var(--muted)' }}>
                        {node.file_path}:{node.line_start}-{node.line_end}
                      </div>
                    </button>
                    <button
                      type="button"
                      className="cg-btn cg-btn-secondary"
                      style={{ padding: '4px 8px', fontSize: 11 }}
                      onClick={() => onFocusNode(node.id)}
                    >
                      Focus
                    </button>
                  </div>
                ))}
              </div>
            </div>
          )}
        </>
      )}
    </div>
  )
}
