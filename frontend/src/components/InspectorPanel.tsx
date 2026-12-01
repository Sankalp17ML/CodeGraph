import { FileContentResponse, GraphNodeDetail } from '../types'

interface InspectorPanelProps {
  fileContent: FileContentResponse | null
  highlightRange: { start: number; end: number } | null
  loadingFile: boolean
  fileError: string
  selectedNodeDetail: GraphNodeDetail | null
  onSelectNode: (nodeId: string) => void
  onFocusNode: (nodeId: string) => void
}

export default function InspectorPanel({
  fileContent,
  highlightRange,
  loadingFile,
  fileError,
  selectedNodeDetail,
  onSelectNode,
  onFocusNode,
}: InspectorPanelProps) {
  const lines = fileContent ? fileContent.content.split('\n') : []

  return (
    <aside className="cg-pane" aria-label="Source and Relationship Inspector">
      <div className="cg-section">
        <span className="cg-label" style={{ marginBottom: 4 }}>
          Inspector &amp; Source Viewer
        </span>
        {fileContent ? (
          <div style={{ fontSize: 12, color: 'var(--muted)' }}>
            <code>{fileContent.path}</code> · {fileContent.language} · {fileContent.line_count} lines
            {highlightRange ? ` (highlight L${highlightRange.start}-${highlightRange.end})` : ''}
          </div>
        ) : (
          <div style={{ fontSize: 12, color: 'var(--muted)' }}>
            Select a file, citation, or graph node to inspect source and relationships.
          </div>
        )}
      </div>

      <div className="cg-scroll">
        {fileError && <div className="cg-alert error">{fileError}</div>}
        {loadingFile && <p style={{ fontSize: 13, color: 'var(--muted)' }}>Loading source…</p>}

        {fileContent && !loadingFile && (
          <div className="cg-code-view" style={{ marginBottom: 12 }} data-testid="source-viewer">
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
        )}

        {selectedNodeDetail && (
          <div className="cg-card" data-testid="node-inspector">
            <div className="cg-row" style={{ justifyContent: 'space-between', marginBottom: 6 }}>
              <strong style={{ fontSize: 14 }}>
                {selectedNodeDetail.symbol_name || selectedNodeDetail.file_path}
              </strong>
              <button
                type="button"
                className="cg-btn cg-btn-secondary"
                style={{ padding: '4px 8px', fontSize: 11 }}
                onClick={() => onFocusNode(selectedNodeDetail.id)}
              >
                Focus in Graph
              </button>
            </div>
            <div style={{ fontSize: 12, color: 'var(--muted)', marginBottom: 8 }}>
              {selectedNodeDetail.chunk_type} · {selectedNodeDetail.file_path}:
              {selectedNodeDetail.line_start}-{selectedNodeDetail.line_end}
            </div>

            {selectedNodeDetail.outbound.length > 0 && (
              <div style={{ marginBottom: 8 }}>
                <span className="cg-label">Outbound ({selectedNodeDetail.outbound.length})</span>
                {selectedNodeDetail.outbound.map((edge, idx) => (
                  <button
                    key={`${edge.target}-${idx}`}
                    type="button"
                    className="cg-file-item"
                    onClick={() => onSelectNode(edge.target)}
                  >
                    <span>
                      <span className="cg-pill">{edge.edge_type}</span>{' '}
                      {edge.symbol_name || edge.file_path}
                    </span>
                    <span style={{ color: 'var(--muted)' }}>
                      {(edge.confidence * 100).toFixed(0)}%
                    </span>
                  </button>
                ))}
              </div>
            )}

            {selectedNodeDetail.inbound.length > 0 && (
              <div>
                <span className="cg-label">Inbound ({selectedNodeDetail.inbound.length})</span>
                {selectedNodeDetail.inbound.map((edge, idx) => (
                  <button
                    key={`${edge.source}-${idx}`}
                    type="button"
                    className="cg-file-item"
                    onClick={() => onSelectNode(edge.source)}
                  >
                    <span>
                      <span className="cg-pill">{edge.edge_type}</span>{' '}
                      {edge.symbol_name || edge.file_path}
                    </span>
                    <span style={{ color: 'var(--muted)' }}>
                      {(edge.confidence * 100).toFixed(0)}%
                    </span>
                  </button>
                ))}
              </div>
            )}
          </div>
        )}
      </div>
    </aside>
  )
}
