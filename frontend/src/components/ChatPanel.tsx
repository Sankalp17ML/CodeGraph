import { useState } from 'react'
import { Citation, QueryRequest, QueryResponse, Repository } from '../types'

interface ChatPanelProps {
  repository: Repository | null
  onCitationClick: (citation: Citation) => void
  onQuery: (req: QueryRequest) => Promise<QueryResponse>
}

export default function ChatPanel({ repository, onCitationClick, onQuery }: ChatPanelProps) {
  const [question, setQuestion] = useState('')
  const [mode, setMode] = useState<'hybrid' | 'vector' | 'bm25'>('hybrid')
  const [expandGraph, setExpandGraph] = useState(true)
  const [loading, setLoading] = useState(false)
  const [error, setError] = useState('')
  const [response, setResponse] = useState<QueryResponse | null>(null)

  const handleSubmit = async (e: React.FormEvent) => {
    e.preventDefault()
    if (!repository || !question.trim()) return

    setLoading(true)
    setError('')
    try {
      const res = await onQuery({
        question: question.trim(),
        repository_id: repository.id,
        k: 8,
        alpha: 0.5,
        mode,
        fusion: 'rrf',
        expand_graph: expandGraph,
        rerank: true,
      })
      setResponse(res)
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Query failed')
    } finally {
      setLoading(false)
    }
  }

  if (!repository) {
    return (
      <div className="cg-scroll">
        <div className="cg-alert info">
          Add or select a repository in the left sidebar to begin asking questions.
        </div>
      </div>
    )
  }

  if (repository.status !== 'indexed') {
    return (
      <div className="cg-scroll">
        <div className="cg-alert info">
          Repository <strong>{repository.name}</strong> has status{' '}
          <code>{repository.status}</code>. Click <strong>Index Repo</strong> in the sidebar before
          asking questions.
        </div>
      </div>
    )
  }

  return (
    <div className="cg-scroll">
      <form onSubmit={handleSubmit} className="cg-card">
        <span className="cg-label">Ask {repository.name}</span>
        <textarea
          aria-label="Ask codebase question"
          className="cg-textarea"
          rows={3}
          placeholder="e.g. Where is user authentication implemented? What calls hash_password?"
          value={question}
          onChange={(e) => setQuestion(e.target.value)}
          disabled={loading}
          style={{ marginBottom: 8 }}
        />
        <div className="cg-row" style={{ justifyContent: 'space-between', flexWrap: 'wrap' }}>
          <div className="cg-row">
            <select
              aria-label="Retrieval mode"
              className="cg-select"
              style={{ width: 'auto' }}
              value={mode}
              onChange={(e) => setMode(e.target.value as 'hybrid' | 'vector' | 'bm25')}
            >
              <option value="hybrid">Hybrid (RRF)</option>
              <option value="vector">Vector only</option>
              <option value="bm25">BM25 only</option>
            </select>
            <label className="cg-row" style={{ fontSize: 12, color: 'var(--muted)' }}>
              <input
                type="checkbox"
                checked={expandGraph}
                onChange={(e) => setExpandGraph(e.target.checked)}
              />
              Graph expansion
            </label>
          </div>
          <button type="submit" className="cg-btn" disabled={loading || !question.trim()}>
            {loading ? 'Analyzing…' : 'Ask'}
          </button>
        </div>
      </form>

      {error && (
        <div className="cg-alert error" role="alert">
          {error}
        </div>
      )}

      {!response && !loading && (
        <div className="cg-card" style={{ color: 'var(--muted)', fontSize: 13 }}>
          Answers are grounded in retrieved source chunks and verified against revision{' '}
          <code>{repository.revision}</code>. Click any citation to open its file, line span, and
          graph node.
        </div>
      )}

      {response && (
        <>
          <div className="cg-card">
            <div className="cg-row" style={{ justifyContent: 'space-between', marginBottom: 8 }}>
              <span className="cg-label" style={{ marginBottom: 0 }}>
                Grounded Answer
              </span>
              <div className="cg-row">
                {response.abstained && <span className="cg-pill warn">Insufficient Evidence</span>}
                <span className="cg-pill">{response.chunks_used} chunks</span>
              </div>
            </div>
            <div style={{ whiteSpace: 'pre-wrap', lineHeight: 1.55, fontSize: 14 }}>
              {response.answer}
            </div>
          </div>

          {response.citations.length > 0 && (
            <div className="cg-card">
              <span className="cg-label">
                Citations ({response.citations.filter((c) => c.valid).length} verified)
              </span>
              {response.citations.map((c, idx) => (
                <button
                  key={`${c.chunk_id}-${idx}`}
                  type="button"
                  className="cg-citation-btn"
                  disabled={!c.valid}
                  onClick={() => onCitationClick(c)}
                >
                  <div className="cg-row" style={{ justifyContent: 'space-between' }}>
                    <strong style={{ fontSize: 13, color: 'var(--accent)' }}>
                      {c.file_path}
                    </strong>
                    <span className={c.valid ? 'cg-pill ok' : 'cg-pill err'}>
                      {c.valid ? `L${c.lines}` : 'Invalid'}
                    </span>
                  </div>
                  {c.symbol && (
                    <div style={{ fontSize: 12, color: 'var(--muted)', marginTop: 3 }}>
                      Symbol: <code>{c.symbol}</code>
                    </div>
                  )}
                </button>
              ))}
            </div>
          )}

          {response.evidence.length > 0 && (
            <div className="cg-card">
              <span className="cg-label">Retrieval Evidence &amp; Selection Reasons</span>
              {response.evidence.map((ev) => (
                <div
                  key={ev.chunk_id}
                  style={{
                    borderTop: '1px solid var(--border)',
                    paddingTop: 8,
                    marginTop: 8,
                    fontSize: 12,
                  }}
                >
                  <div className="cg-row" style={{ justifyContent: 'space-between' }}>
                    <span>
                      <code>{ev.file_path}</code>{' '}
                      {ev.symbol_name ? `(${ev.symbol_name})` : ''}
                    </span>
                    <span className={ev.is_graph_expanded ? 'cg-pill warn' : 'cg-pill ok'}>
                      {ev.is_graph_expanded ? 'Graph' : 'Direct'} · {ev.score.toFixed(3)}
                    </span>
                  </div>
                  <div style={{ color: 'var(--muted)', marginTop: 3 }}>{ev.source_reason}</div>
                </div>
              ))}
            </div>
          )}
        </>
      )}
    </div>
  )
}
