import { useState } from 'react'
import { FileEntry, Repository } from '../types'

interface SidebarProps {
  repositories: Repository[]
  selectedRepoId: string | null
  selectedRepo: Repository | null
  files: FileEntry[]
  ignoredCount: number
  selectedFilePath: string | null
  languageFilter: string
  fileSearch: string
  loadingRepos: boolean
  loadingFiles: boolean
  indexing: boolean
  onSelectRepo: (id: string) => void
  onAddLocalRepo: (path: string, name?: string) => Promise<void>
  onUploadZip: (file: File, name?: string) => Promise<void>
  onDeleteRepo: (id: string) => Promise<void>
  onTriggerIndex: (id: string) => Promise<void>
  onSelectFile: (path: string) => void
  onLanguageFilterChange: (lang: string) => void
  onFileSearchChange: (q: string) => void
}

function statusPillClass(status: string): string {
  if (status === 'indexed') return 'cg-pill ok'
  if (status === 'indexing') return 'cg-pill warn'
  if (status === 'error') return 'cg-pill err'
  return 'cg-pill'
}

export default function Sidebar({
  repositories,
  selectedRepoId,
  selectedRepo,
  files,
  ignoredCount,
  selectedFilePath,
  languageFilter,
  fileSearch,
  loadingRepos,
  loadingFiles,
  indexing,
  onSelectRepo,
  onAddLocalRepo,
  onUploadZip,
  onDeleteRepo,
  onTriggerIndex,
  onSelectFile,
  onLanguageFilterChange,
  onFileSearchChange,
}: SidebarProps) {
  const [showAdd, setShowAdd] = useState(false)
  const [localPath, setLocalPath] = useState('')
  const [repoName, setRepoName] = useState('')
  const [submitting, setSubmitting] = useState(false)
  const [formError, setFormError] = useState('')

  const handleLocalSubmit = async (e: React.FormEvent) => {
    e.preventDefault()
    if (!localPath.trim()) return
    setSubmitting(true)
    setFormError('')
    try {
      await onAddLocalRepo(localPath.trim(), repoName.trim() || undefined)
      setLocalPath('')
      setRepoName('')
      setShowAdd(false)
    } catch (err) {
      setFormError(err instanceof Error ? err.message : 'Failed to add repository')
    } finally {
      setSubmitting(false)
    }
  }

  const handleZipChange = async (e: React.ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0]
    if (!file) return
    setSubmitting(true)
    setFormError('')
    try {
      await onUploadZip(file, repoName.trim() || undefined)
      setRepoName('')
      setShowAdd(false)
    } catch (err) {
      setFormError(err instanceof Error ? err.message : 'ZIP upload failed')
    } finally {
      setSubmitting(false)
      e.target.value = ''
    }
  }

  const languages = selectedRepo?.languages ? Object.keys(selectedRepo.languages).sort() : []

  return (
    <aside className="cg-pane" aria-label="Repository Sidebar">
      <div className="cg-section">
        <div className="cg-row" style={{ justifyContent: 'space-between', marginBottom: 8 }}>
          <span className="cg-label" style={{ marginBottom: 0 }}>
            Repositories ({repositories.length})
          </span>
          <button
            type="button"
            className="cg-btn cg-btn-secondary"
            style={{ padding: '4px 8px', fontSize: 12 }}
            onClick={() => setShowAdd((v) => !v)}
          >
            {showAdd ? 'Close' : '+ Add Repo'}
          </button>
        </div>

        {loadingRepos ? (
          <p style={{ fontSize: 12, color: 'var(--muted)' }}>Loading repositories…</p>
        ) : repositories.length === 0 ? (
          <p style={{ fontSize: 12, color: 'var(--muted)' }}>
            No repositories yet. Add a local folder or upload a ZIP archive.
          </p>
        ) : (
          <select
            aria-label="Select repository"
            className="cg-select"
            value={selectedRepoId ?? ''}
            onChange={(e) => onSelectRepo(e.target.value)}
          >
            {repositories.map((repo) => (
              <option key={repo.id} value={repo.id}>
                {repo.name} ({repo.status})
              </option>
            ))}
          </select>
        )}

        {showAdd && (
          <form onSubmit={handleLocalSubmit} style={{ marginTop: 10 }}>
            {formError && <div className="cg-alert error">{formError}</div>}
            <input
              type="text"
              className="cg-input"
              placeholder="Optional display name"
              value={repoName}
              onChange={(e) => setRepoName(e.target.value)}
              style={{ marginBottom: 6 }}
            />
            <input
              type="text"
              className="cg-input"
              placeholder="/path/to/local/repo"
              value={localPath}
              onChange={(e) => setLocalPath(e.target.value)}
              style={{ marginBottom: 6 }}
            />
            <div className="cg-row" style={{ justifyContent: 'space-between' }}>
              <button type="submit" className="cg-btn" disabled={submitting || !localPath.trim()}>
                {submitting ? 'Adding…' : 'Add Path'}
              </button>
              <label className="cg-btn cg-btn-secondary" style={{ cursor: 'pointer' }}>
                Upload ZIP
                <input
                  type="file"
                  accept=".zip"
                  onChange={handleZipChange}
                  disabled={submitting}
                  style={{ display: 'none' }}
                />
              </label>
            </div>
          </form>
        )}
      </div>

      {selectedRepo && (
        <div className="cg-section">
          <div className="cg-row" style={{ justifyContent: 'space-between', marginBottom: 6 }}>
            <span className={statusPillClass(selectedRepo.status)}>{selectedRepo.status}</span>
            <span className="cg-pill">rev: {selectedRepo.revision.slice(0, 8)}</span>
          </div>
          <div style={{ fontSize: 12, color: 'var(--muted)', marginBottom: 8 }}>
            {selectedRepo.total_files} files · {selectedRepo.total_chunks} chunks ·{' '}
            {selectedRepo.ignored_files_count ?? ignoredCount} ignored
          </div>
          {selectedRepo.error && <div className="cg-alert error">{selectedRepo.error}</div>}
          <div className="cg-row">
            <button
              type="button"
              className="cg-btn"
              style={{ flex: 1 }}
              disabled={indexing || selectedRepo.status === 'indexing'}
              onClick={() => onTriggerIndex(selectedRepo.id)}
            >
              {indexing || selectedRepo.status === 'indexing'
                ? 'Indexing…'
                : selectedRepo.status === 'indexed'
                  ? 'Re-index'
                  : 'Index Repo'}
            </button>
            <button
              type="button"
              className="cg-btn cg-btn-danger"
              onClick={() => onDeleteRepo(selectedRepo.id)}
              title="Delete repository and all derived indexes"
            >
              Delete
            </button>
          </div>
        </div>
      )}

      <div className="cg-section">
        <span className="cg-label">File Explorer</span>
        <input
          type="text"
          aria-label="Filter files"
          className="cg-input"
          placeholder="Search files…"
          value={fileSearch}
          onChange={(e) => onFileSearchChange(e.target.value)}
          style={{ marginBottom: 6 }}
        />
        <select
          aria-label="Filter by language"
          className="cg-select"
          value={languageFilter}
          onChange={(e) => onLanguageFilterChange(e.target.value)}
        >
          <option value="">All languages</option>
          {languages.map((lang) => (
            <option key={lang} value={lang}>
              {lang} ({selectedRepo?.languages?.[lang]})
            </option>
          ))}
        </select>
      </div>

      <div className="cg-scroll">
        {!selectedRepo ? (
          <p style={{ fontSize: 12, color: 'var(--muted)' }}>Select a repository to browse files.</p>
        ) : loadingFiles ? (
          <p style={{ fontSize: 12, color: 'var(--muted)' }}>Loading file tree…</p>
        ) : files.length === 0 ? (
          <p style={{ fontSize: 12, color: 'var(--muted)' }}>No matching files found.</p>
        ) : (
          files.map((file) => (
            <button
              key={file.path}
              type="button"
              className={`cg-file-item ${selectedFilePath === file.path ? 'active' : ''}`}
              onClick={() => onSelectFile(file.path)}
            >
              <span style={{ overflow: 'hidden', textOverflow: 'ellipsis', whiteSpace: 'nowrap' }}>
                {file.path}
              </span>
              <span style={{ color: 'var(--muted)', flexShrink: 0 }}>{file.line_count}L</span>
            </button>
          ))
        )}
      </div>
    </aside>
  )
}
