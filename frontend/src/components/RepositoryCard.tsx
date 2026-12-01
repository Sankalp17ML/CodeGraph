import { useState } from 'react'
import { Link } from 'react-router-dom'
import StatusBadge from './StatusBadge'
import { Repository } from '../types'
import { indexRepository, deleteRepository, getIndexStatus } from '../api'

interface RepositoryCardProps {
  repo: Repository
  onRefresh: () => void
}

type RepoStatus = 'discovered' | 'indexing' | 'indexed' | 'error'

export default function RepositoryCard({ repo, onRefresh }: RepositoryCardProps) {
  const [indexing, setIndexing] = useState(false)
  const [status, setStatus] = useState<RepoStatus>(repo.status)
  const [chunks, setChunks] = useState(repo.total_chunks)

  const handleIndex = async () => {
    setIndexing(true)
    try {
      await indexRepository(repo.id)
      pollStatus()
    } catch (err) {
      alert(`Failed to start indexing: ${err}`)
      setIndexing(false)
    }
  }

  const pollStatus = async () => {
    try {
      const s = await getIndexStatus(repo.id)
      setStatus(s.status as RepoStatus)
      setChunks(s.total_chunks)
      if (s.status === 'indexing') {
        setTimeout(pollStatus, 2000)
      } else {
        setIndexing(false)
        onRefresh()
      }
    } catch {
      setIndexing(false)
    }
  }

  const handleDelete = async () => {
    if (!confirm(`Delete "${repo.name}"? This cannot be undone.`)) return
    try {
      await deleteRepository(repo.id)
      onRefresh()
    } catch (err) {
      alert(`Failed to delete: ${err}`)
    }
  }

  const canIndex = status === 'discovered' || status === 'error'
  const isIndexed = status === 'indexed'

  return (
    <div className="bg-white rounded-lg shadow p-4 border border-gray-100">
      <div className="flex items-start justify-between">
        <div className="flex-1">
          <Link to={`/repo/${repo.id}`} className="block">
            <h3 className="text-lg font-semibold text-gray-900">{repo.name}</h3>
            <p className="text-sm text-gray-500 truncate mt-1">{repo.path}</p>
          </Link>
        </div>
        <StatusBadge status={status} />
      </div>

      <div className="mt-3 flex flex-wrap gap-4 text-sm text-gray-600">
        <span>Files: <span className="font-medium">{repo.total_files}</span></span>
        <span>Chunks: <span className="font-medium">{chunks}</span></span>
        <span>Revision: <span className="font-medium font-mono">{repo.revision}</span></span>
      </div>

      {repo.languages && (
        <div className="mt-2 flex flex-wrap gap-1">
          {Object.entries(repo.languages).map(([lang, count]) => (
            <span key={lang} className="px-2 py-0.5 bg-gray-100 rounded text-xs text-gray-700">
              {lang}: {count}
            </span>
          ))}
        </div>
      )}

      <div className="mt-4 flex gap-2">
        <button
          onClick={handleIndex}
          disabled={!canIndex || indexing}
          className="px-3 py-1.5 text-sm font-medium text-white bg-indigo-600 rounded hover:bg-indigo-700 disabled:opacity-50 disabled:cursor-not-allowed"
        >
          {indexing ? 'Indexing...' : canIndex ? 'Index' : 'Re-index'}
        </button>

        {isIndexed && (
          <Link
            to={`/query/${repo.id}`}
            className="px-3 py-1.5 text-sm font-medium text-white bg-purple-600 rounded hover:bg-purple-700"
          >
            Ask Question
          </Link>
        )}

        <Link
          to={`/repo/${repo.id}`}
          className="px-3 py-1.5 text-sm font-medium text-gray-700 bg-gray-100 rounded hover:bg-gray-200"
        >
          Details
        </Link>

        <button
          onClick={handleDelete}
          className="px-3 py-1.5 text-sm font-medium text-red-600 bg-red-50 rounded hover:bg-red-100"
        >
          Delete
        </button>
      </div>

      {repo.error && (
        <div className="mt-3 p-2 bg-red-50 text-red-700 text-sm rounded">
          Error: {repo.error}
        </div>
      )}
    </div>
  )
}
