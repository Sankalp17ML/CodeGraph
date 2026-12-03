import { useState } from 'react'
import { FileContentResponse, GraphNodeDetail } from '../api'

interface CodeViewerProps {
  fileContent: FileContentResponse | null
  highlightRange: { start: number; end: number } | null
  loadingFile: boolean
  fileError: string
  selectedNodeDetail: GraphNodeDetail | null
  onSelectNode: (nodeId: string) => void
  onFocusNode: (nodeId: string) => void
}

function fileBadge(filePath: string): { label: string; alt: boolean } {
  const lower = filePath.toLowerCase()
  if (lower.endsWith('.tsx') || lower.endsWith('.jsx')) return { label: 'TSX', alt: true }
  if (lower.endsWith('.ts') || lower.endsWith('.js')) return { label: 'TS', alt: false }
  if (lower.endsWith('.py')) return { label: 'PY', alt: false }
  if (lower.endsWith('.md')) return { label: 'MD', alt: true }
  return { label: 'TXT', alt: false }
}

export default function CodeViewer({
  fileContent,
  highlightRange,
  loadingFile,
  fileError,
  selectedNodeDetail,
  onSelectNode,
  onFocusNode,
}: CodeViewerProps) {
  const [tab, setTab] = useState<'code' | 'deps'>('code')
  const lines = fileContent ? fileContent.content.split('\n') : []
  const fileName = fileContent ? fileContent.path.split('/').pop() || fileContent.path : 'No file selected'
  const badge = fileContent ? fileBadge(fileContent.path) : { label: '—', alt: false }

  const outCount = selectedNodeDetail?.outbound.length ?? 0
  const inCount = selectedNodeDetail?.inbound.length ?? 0

  return (
    <section className="cg-right" aria-label="File details">
      <div className="cg-file-h">
        <div className="cg-file-title">
          <span className={`cg-ficon ${badge.alt ? 'alt' : ''}`}>{badge.label}</span>
          <span>{fileName}</span>
          {selectedNodeDetail && (
            <button
              type="button"
              className="cg-btn-ghost"
              style={{ marginLeft: 'auto' }}
              onClick={() => onFocusNode(selectedNodeDetail.id)}
            >
              Focus
            </button>
          )}
        </div>
        <div className="cg-file-path">
          {fileContent ? (
            <>
              {fileContent.path}
              {highlightRange ? ` · L${highlightRange.start}-${highlightRange.end}` : ''}
            </>
          ) : (
            'Click a file in Explorer or a node in the graph'
          )}
        </div>

        <div className="cg-metrics">
          <div className="cg-metric">
            <div className="k">Lines</div>
            <div className="v">{fileContent ? fileContent.line_count : 0}</div>
          </div>
          <div className="cg-metric">
            <div className="k">Imports / Out</div>
            <div className="v" style={{ color: 'var(--cyan)' }}>
              {outCount}
            </div>
          </div>
          <div className="cg-metric">
            <div className="k">Used by / In</div>
            <div className="v" style={{ color: 'var(--purple)' }}>
              {inCount}
            </div>
          </div>
        </div>
      </div>

      <div className="cg-tabs" role="tablist">
        <button
          type="button"
          role="tab"
          aria-selected={tab === 'code'}
          className={tab === 'code' ? 'on' : ''}
          onClick={() => setTab('code')}
        >
          Preview
        </button>
        <button
          type="button"
          role="tab"
          aria-selected={tab === 'deps'}
          className={tab === 'deps' ? 'on' : ''}
          onClick={() => setTab('deps')}
        >
          Dependencies ({outCount + inCount})
        </button>
      </div>

      {tab === 'code' ? (
        <div className="cg-scroll">
          {fileError && <div className="cg-alert error">{fileError}</div>}
          {loadingFile && (
            <div style={{ padding: 14, color: 'var(--muted)' }}>Loading source…</div>
          )}
          {fileContent && !loadingFile ? (
            <div className="cg-code-view" data-testid="source-viewer">
              {lines.map((lineText, idx) => {
                const lineNum = idx + 1
                const highlighted =
                  highlightRange !== null &&
                  lineNum >= highlightRange.start &&
                  lineNum <= highlightRange.end
                return (
                  <div
                    key={lineNum}
                    className={`cg-code-line ${highlighted ? 'highlight' : ''}`}
                  >
                    <span className="cg-line-num">{lineNum}</span>
                    <span>{lineText || ' '}</span>
                  </div>
                )
              })}
            </div>
          ) : (
            !loadingFile && (
              <div style={{ padding: 14, color: 'var(--dim)' }}>
                Select a file, citation, or graph node to preview source code.
              </div>
            )
          )}
        </div>
      ) : (
        <div className="cg-scroll" data-testid="node-inspector">
          <div className="cg-deps">
            {!selectedNodeDetail ? (
              <div style={{ padding: 8, color: 'var(--dim)' }}>
                Select a symbol or node in the graph to inspect inbound &amp; outbound edges.
              </div>
            ) : (
              <>
                <div className="cg-dep-h">
                  <span>Outbound</span>
                  <span>{selectedNodeDetail.outbound.length}</span>
                </div>
                {selectedNodeDetail.outbound.length === 0 ? (
                  <div style={{ padding: '4px 6px', color: 'var(--dim)' }}>
                    No outbound calls or imports.
                  </div>
                ) : (
                  selectedNodeDetail.outbound.map((edge, idx) => (
                    <button
                      key={`${edge.target}-${idx}`}
                      type="button"
                      className="cg-dep"
                      onClick={() => onSelectNode(edge.target)}
                    >
                      <span className="cg-ficon">{edge.edge_type.slice(0, 3)}</span>
                      <span style={{ minWidth: 0, flex: 1 }}>
                        <div>{edge.symbol_name || edge.file_path}</div>
                        <div className="p">{edge.file_path}</div>
                        <div className="cg-bar">
                          <i style={{ width: `${Math.round(edge.confidence * 100)}%` }} />
                        </div>
                      </span>
                      <span className="arrow">→</span>
                    </button>
                  ))
                )}

                <div className="cg-dep-h">
                  <span>Inbound</span>
                  <span>{selectedNodeDetail.inbound.length}</span>
                </div>
                {selectedNodeDetail.inbound.length === 0 ? (
                  <div style={{ padding: '4px 6px', color: 'var(--dim)' }}>
                    Entry point — no callers or dependents in current scope.
                  </div>
                ) : (
                  selectedNodeDetail.inbound.map((edge, idx) => (
                    <button
                      key={`${edge.source}-${idx}`}
                      type="button"
                      className="cg-dep"
                      onClick={() => onSelectNode(edge.source)}
                    >
                      <span className="cg-ficon alt">{edge.edge_type.slice(0, 3)}</span>
                      <span style={{ minWidth: 0, flex: 1 }}>
                        <div>{edge.symbol_name || edge.file_path}</div>
                        <div className="p">{edge.file_path}</div>
                        <div className="cg-bar">
                          <i style={{ width: `${Math.round(edge.confidence * 100)}%` }} />
                        </div>
                      </span>
                      <span className="arrow">←</span>
                    </button>
                  ))
                )}
              </>
            )}
          </div>
        </div>
      )}
    </section>
  )
}
