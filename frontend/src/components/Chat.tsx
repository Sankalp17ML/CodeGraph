import { useCallback, useEffect, useRef, useState } from 'react'
import {
  Citation,
  deleteVoiceReference,
  getVoiceStatus,
  QueryRequest,
  QueryResponse,
  Repository,
  speakText,
  uploadVoiceReference,
  VoiceStatus,
} from '../api'

export interface ChatTurnItem {
  id: string
  question: string
  response?: QueryResponse
  error?: string
}

interface ChatProps {
  repository: Repository | null
  turns: ChatTurnItem[]
  externalPrompt?: { text: string; id: number } | null
  indexing: boolean
  onTurnsChange: (repoId: string, updater: (prev: ChatTurnItem[]) => ChatTurnItem[]) => void
  onClearHistory: (repoId: string) => void
  onCitationClick: (citation: Citation) => void
  onShowInGraph: (nodeId?: string) => void
  onOpenRepoModal: () => void
  onTriggerIndex: (repoId: string) => void
  onQuery: (req: QueryRequest) => Promise<QueryResponse>
}

const SUGGESTIONS = [
  'Where is the main entry point?',
  'How does authentication work?',
  'Which modules import the most others?',
  'What tests cover the core logic?',
]

function renderInline(line: string) {
  return line.split(/(`[^`]+`|\*\*[^*]+\*\*)/g).map((seg, idx) => {
    if (seg.startsWith('`') && seg.endsWith('`') && seg.length > 2) {
      return <code key={idx}>{seg.slice(1, -1)}</code>
    }
    if (seg.startsWith('**') && seg.endsWith('**') && seg.length > 4) {
      return <strong key={idx}>{seg.slice(2, -2)}</strong>
    }
    return seg
  })
}

function toReadableSpeechText(answer: string): string {
  return answer
    .replace(/\[citation:\s*[^\]]+\]/gi, '')
    .replace(/```[a-z]*\n?([\s\S]*?)```/gi, ' code snippet omitted. ')
    .replace(/^#{1,6}\s+/gm, '')
    .replace(/[*_`]/g, '')
    .replace(/\s+/g, ' ')
    .trim()
}

function renderFormattedAnswer(text: string) {
  return text.split(/```[a-z]*\n?/i).map((part, i) =>
    i % 2 === 1 ? (
      <pre key={i} className="cg-answer-code">
        {part.trimEnd()}
      </pre>
    ) : (
      <div key={i}>
        {part.split('\n').map((line, lineIdx) => {
          const headingMatch = line.match(/^#{1,4}\s+(.*)$/)
          if (headingMatch) {
            return (
              <div key={lineIdx} className="cg-answer-heading">
                {renderInline(headingMatch[1])}
              </div>
            )
          }
          if (!line.trim()) return <div key={lineIdx} style={{ height: 5 }} />
          return (
            <p key={lineIdx} className="cg-answer-text">
              {renderInline(line)}
            </p>
          )
        })}
      </div>
    )
  )
}

export default function Chat({
  repository,
  turns,
  externalPrompt,
  indexing,
  onTurnsChange,
  onClearHistory,
  onCitationClick,
  onShowInGraph,
  onOpenRepoModal,
  onTriggerIndex,
  onQuery,
}: ChatProps) {
  const [question, setQuestion] = useState('')
  const [mode, setMode] = useState<'hybrid' | 'vector' | 'bm25'>('hybrid')
  const [expandGraph, setExpandGraph] = useState(true)
  const [autoRead, setAutoRead] = useState(false)
  const [speakingTurnId, setSpeakingTurnId] = useState<string | null>(null)
  const [synthesizingTurnId, setSynthesizingTurnId] = useState<string | null>(null)
  const [voiceStatus, setVoiceStatus] = useState<VoiceStatus | null>(null)
  const [selectedVoice, setSelectedVoice] = useState<string>('browser')
  const [uploadingVoice, setUploadingVoice] = useState(false)
  const [voiceNotice, setVoiceNotice] = useState('')
  const [loading, setLoading] = useState(false)

  const loadingRef = useRef(false)
  const lastExternalIdRef = useRef<number | null>(null)
  const bottomRef = useRef<HTMLDivElement | null>(null)
  const audioRef = useRef<HTMLAudioElement | null>(null)
  const audioUrlRef = useRef<string | null>(null)

  const browserSpeechSupported =
    typeof window !== 'undefined' &&
    'speechSynthesis' in window &&
    typeof SpeechSynthesisUtterance !== 'undefined'

  const canReadAloud = browserSpeechSupported || Boolean(voiceStatus?.available)

  useEffect(() => {
    let cancelled = false
    getVoiceStatus()
      .then((status) => {
        if (cancelled) return
        setVoiceStatus(status)
        if (status.available) {
          setSelectedVoice(status.has_custom_voice && status.voice_cloning_enabled ? 'custom' : status.active_voice)
        }
        if (status.error) setVoiceNotice(status.error)
      })
      .catch(() => {})
    return () => {
      cancelled = true
    }
  }, [])

  const stopSpeech = useCallback(() => {
    if (typeof window !== 'undefined' && 'speechSynthesis' in window) {
      window.speechSynthesis.cancel()
    }
    if (audioRef.current) {
      audioRef.current.pause()
      audioRef.current = null
    }
    if (audioUrlRef.current) {
      URL.revokeObjectURL(audioUrlRef.current)
      audioUrlRef.current = null
    }
    setSpeakingTurnId(null)
    setSynthesizingTurnId(null)
  }, [])

  const toggleSpeakTurn = useCallback(
    async (turnId: string, answer: string) => {
      const alreadySpeaking = speakingTurnId === turnId || synthesizingTurnId === turnId
      stopSpeech()
      if (alreadySpeaking) return

      const spoken = toReadableSpeechText(answer)
      if (!spoken) return

      setVoiceNotice('')
      if (selectedVoice !== 'browser' && voiceStatus?.available) {
        setSynthesizingTurnId(turnId)
        try {
          const blob = await speakText(spoken, selectedVoice)
          const url = URL.createObjectURL(blob)
          audioUrlRef.current = url
          const audio = new Audio(url)
          audioRef.current = audio
          audio.onended = () => stopSpeech()
          audio.onerror = () => stopSpeech()
          setSynthesizingTurnId(null)
          setSpeakingTurnId(turnId)
          await audio.play()
        } catch (err) {
          stopSpeech()
          setVoiceNotice(err instanceof Error ? err.message : 'Voice synthesis failed')
        }
        return
      }

      if (!browserSpeechSupported) return
      const utterance = new SpeechSynthesisUtterance(spoken)
      utterance.onend = () => setSpeakingTurnId((cur) => (cur === turnId ? null : cur))
      utterance.onerror = () => setSpeakingTurnId((cur) => (cur === turnId ? null : cur))
      setSpeakingTurnId(turnId)
      window.speechSynthesis.speak(utterance)
    },
    [browserSpeechSupported, selectedVoice, speakingTurnId, synthesizingTurnId, stopSpeech, voiceStatus?.available]
  )

  useEffect(() => {
    return () => stopSpeech()
  }, [stopSpeech])

  const handleVoiceUpload = async (e: React.ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0]
    e.target.value = ''
    if (!file) return
    setUploadingVoice(true)
    setVoiceNotice('')
    try {
      const status = await uploadVoiceReference(file)
      setVoiceStatus(status)
      if (status.has_custom_voice && status.voice_cloning_enabled) {
        setSelectedVoice('custom')
        setVoiceNotice(`Custom voice loaded: ${status.custom_voice_name || file.name}`)
      } else if (status.error) {
        setVoiceNotice(status.error)
      }
    } catch (err) {
      setVoiceNotice(err instanceof Error ? err.message : 'Voice upload failed')
    } finally {
      setUploadingVoice(false)
    }
  }

  const submitQuestion = useCallback(
    async (rawText: string) => {
      const text = rawText.trim()
      if (!repository || repository.status !== 'indexed' || !text || loadingRef.current) return

      const repoId = repository.id
      const turnId = `${Date.now()}-${Math.random().toString(36).slice(2, 7)}`
      onTurnsChange(repoId, (prev) => [...prev, { id: turnId, question: text }])
      setQuestion('')
      loadingRef.current = true
      setLoading(true)
      try {
        const res = await onQuery({
          question: text,
          repository_id: repoId,
          k: 8,
          alpha: 0.5,
          mode,
          fusion: 'rrf',
          expand_graph: expandGraph,
          rerank: true,
        })
        onTurnsChange(repoId, (prev) =>
          prev.map((t) => (t.id === turnId ? { ...t, response: res } : t))
        )
        if (autoRead) {
          void toggleSpeakTurn(turnId, res.answer)
        }
      } catch (err) {
        const msg = err instanceof Error ? err.message : 'Query failed'
        onTurnsChange(repoId, (prev) =>
          prev.map((t) => (t.id === turnId ? { ...t, error: msg } : t))
        )
      } finally {
        loadingRef.current = false
        setLoading(false)
      }
    },
    [repository, onTurnsChange, onQuery, mode, expandGraph, autoRead, toggleSpeakTurn]
  )

  useEffect(() => {
    if (!externalPrompt || !externalPrompt.text.trim()) return
    if (lastExternalIdRef.current === externalPrompt.id) return
    lastExternalIdRef.current = externalPrompt.id
    void submitQuestion(externalPrompt.text)
  }, [externalPrompt, submitQuestion])

  useEffect(() => {
    bottomRef.current?.scrollIntoView?.({ behavior: 'smooth', block: 'end' })
  }, [turns, loading])

  if (!repository) {
    return (
      <div className="cg-chat-shell">
        <div className="cg-empty-box">
          <h3>No repository loaded</h3>
          <p>Add a local repository path or upload a ZIP archive to index code and ask questions.</p>
          <button type="button" className="cg-btn-primary" onClick={onOpenRepoModal}>
            + Add Repository
          </button>
        </div>
      </div>
    )
  }

  if (repository.status !== 'indexed') {
    return (
      <div className="cg-chat-shell">
        <div className="cg-empty-box">
          <h3>{repository.name}</h3>
          <p>
            Status: <code>{repository.status}</code> · {repository.total_files} files discovered.
            Index the repository before asking codebase questions.
          </p>
          <button
            type="button"
            className="cg-btn-primary"
            disabled={indexing || repository.status === 'indexing'}
            onClick={() => onTriggerIndex(repository.id)}
          >
            {indexing || repository.status === 'indexing' ? 'Indexing…' : 'Index Repository'}
          </button>
        </div>
      </div>
    )
  }

  return (
    <div className="cg-chat-shell">
      {voiceNotice && (
        <div className="cg-alert info" style={{ margin: 0 }}>
          {voiceNotice}
        </div>
      )}

      <div className="cg-chat-feed">
        {turns.length === 0 && !loading && (
          <div className="cg-ai-card">
            <div style={{ color: 'var(--muted)' }}>
              Ask a grounded question about <strong>{repository.name}</strong> (rev{' '}
              <code>{repository.revision.slice(0, 8)}</code>):
            </div>
            <div className="cg-cite-row">
              {SUGGESTIONS.map((s) => (
                <button key={s} type="button" className="cg-btn-ghost" onClick={() => setQuestion(s)}>
                  {s}
                </button>
              ))}
            </div>
          </div>
        )}

        {turns.map((turn) => {
          const validCitations = turn.response?.citations.filter((c) => c.valid) ?? []
          const primary = validCitations[0]
          const isSpeaking = speakingTurnId === turn.id
          const isSynth = synthesizingTurnId === turn.id
          return (
            <div key={turn.id} style={{ display: 'flex', flexDirection: 'column', gap: 8 }}>
              <div className="cg-user-msg">{turn.question}</div>
              {turn.error && <div className="cg-alert error">{turn.error}</div>}
              {!turn.response && !turn.error && (
                <div className="cg-ai-card" style={{ color: 'var(--muted)' }}>
                  Retrieving context and generating grounded answer…
                </div>
              )}
              {turn.response && (
                <div className="cg-ai-card">
                  <div className="cg-answer">{renderFormattedAnswer(turn.response.answer)}</div>
                  {turn.response.citations.length > 0 && (
                    <div className="cg-cite-row">
                      {turn.response.citations.map((c, idx) => (
                        <button
                          key={`${c.chunk_id}-${idx}`}
                          type="button"
                          className="cg-cite-pill"
                          disabled={!c.valid}
                          onClick={() => onCitationClick(c)}
                        >
                          <span>{c.file_path}</span>
                          {c.valid && <span className="cg-cite-lines">L{c.lines}</span>}
                        </button>
                      ))}
                    </div>
                  )}
                  <div style={{ display: 'flex', alignItems: 'center', gap: 8, flexWrap: 'wrap' }}>
                    <span className="cg-pill">
                      {turn.response.abstained ? 'Insufficient evidence' : `${turn.response.chunks_used} chunks verified`}
                    </span>
                    <button
                      type="button"
                      className="cg-btn-ghost"
                      onClick={() => onShowInGraph(primary?.chunk_id)}
                    >
                      Show in Graph
                    </button>
                    {primary && (
                      <button
                        type="button"
                        className="cg-btn-ghost"
                        onClick={() => onCitationClick(primary)}
                      >
                        View Code
                      </button>
                    )}
                    {canReadAloud && (
                      <button
                        type="button"
                        className="cg-btn-ghost"
                        onClick={() => void toggleSpeakTurn(turn.id, turn.response!.answer)}
                      >
                        {isSynth ? 'Generating Voice…' : isSpeaking ? 'Stop Reading' : 'Read Aloud'}
                      </button>
                    )}
                  </div>
                </div>
              )}
            </div>
          )
        })}
        <div ref={bottomRef} />
      </div>

      <div style={{ display: 'flex', alignItems: 'center', gap: 8, flexWrap: 'wrap', fontSize: 11 }}>
        <span style={{ color: 'var(--muted)' }}>Read Aloud Voice:</span>
        <select
          aria-label="Read aloud voice"
          className="cg-btn-ghost"
          value={selectedVoice}
          onChange={(e) => setSelectedVoice(e.target.value)}
        >
          <option value="browser">Browser Default</option>
          {voiceStatus?.has_custom_voice && (
            <option value="custom">
              Custom ({voiceStatus.custom_voice_name || 'uploaded audio'})
            </option>
          )}
          {(voiceStatus?.catalog_voices ?? []).map((v) => (
            <option key={v} value={v}>
              Pocket TTS · {v}
            </option>
          ))}
        </select>

        {voiceStatus?.available && (
          <label className="cg-btn-ghost" style={{ cursor: 'pointer' }}>
            {uploadingVoice ? 'Decoding…' : 'Upload Voice (.mp3/.wav)'}
            <input
              type="file"
              accept=".mp3,.wav,.ogg,.flac,.m4a,.webm"
              onChange={handleVoiceUpload}
              disabled={uploadingVoice}
              style={{ display: 'none' }}
            />
          </label>
        )}

        {voiceStatus?.has_custom_voice && (
          <button
            type="button"
            className="cg-btn-ghost"
            onClick={async () => {
              await deleteVoiceReference().catch(() => {})
              const st = await getVoiceStatus().catch(() => null)
              if (st) {
                setVoiceStatus(st)
                setSelectedVoice(st.active_voice)
              }
              setVoiceNotice('')
            }}
          >
            Remove Custom
          </button>
        )}

        {canReadAloud && (
          <label style={{ display: 'inline-flex', alignItems: 'center', gap: 4, color: 'var(--muted)', marginLeft: 'auto' }}>
            <input
              type="checkbox"
              checked={autoRead}
              onChange={(e) => setAutoRead(e.target.checked)}
            />
            Auto-read
          </label>
        )}
      </div>

      <form
        onSubmit={(e) => {
          e.preventDefault()
          void submitQuestion(question)
        }}
        className="cg-composer"
      >
        <select
          aria-label="Retrieval mode"
          className="cg-btn-ghost"
          value={mode}
          onChange={(e) => setMode(e.target.value as 'hybrid' | 'vector' | 'bm25')}
        >
          <option value="hybrid">Hybrid</option>
          <option value="vector">Vector</option>
          <option value="bm25">BM25</option>
        </select>
        <label style={{ display: 'inline-flex', alignItems: 'center', gap: 4, color: 'var(--muted)' }}>
          <input
            type="checkbox"
            checked={expandGraph}
            onChange={(e) => setExpandGraph(e.target.checked)}
          />
          Graph
        </label>
        <input
          aria-label="Ask codebase question"
          placeholder="Ask anything about your codebase..."
          value={question}
          onChange={(e) => setQuestion(e.target.value)}
          disabled={loading}
        />
        {turns.length > 0 && (
          <button
            type="button"
            className="cg-btn-ghost"
            onClick={() => {
              stopSpeech()
              onClearHistory(repository.id)
            }}
            disabled={loading}
            title="Clear chat history for this repository"
          >
            Clear
          </button>
        )}
        <button
          type="submit"
          className="cg-btn-primary"
          disabled={loading || !question.trim()}
        >
          Ask
        </button>
      </form>
    </div>
  )
}
