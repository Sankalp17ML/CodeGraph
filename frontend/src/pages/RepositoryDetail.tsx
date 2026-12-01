import { useEffect, useState } from 'react'
import { useParams, Link } from 'react-router-dom'
import { getRepository, getIndexStatus, indexRepository } from '../api'
import { Repository } from '../types'
import StatusBadge from '../components/StatusBadge'

type RepoStatus = 'discovered' | 'indexing' | 'indexed' | 'error'

export default function RepositoryDetail() {
  const { id } = useParams<{ id: string }>()
  const [repo, setRepo] = useState<Repository | null>(null)
  const [loading, setLoading] = useState(true)
  const [indexing, setIndexing] = useState(false)

  useEffect(() => {
    if (!id) return
    loadRepo()
  }, [id])

  const loadRepo = async () => {
    try {
      const data = await getRepository(id!)
      setRepo(data)
    } catch {
      setRepo(null)
    } finally {
      setLoading(false)
    }
  }

  const handleIndex = async () => {
    if (!repo) return
    setIndexing(true)
    try {
      await indexRepository(repo.id)
      pollStatus()
    } catch (err) {
      alert(`Failed: ${err}`)
      setIndexing(false)
    }
  }

  const pollStatus = async () => {
    if (!id) return
    try {
      const s = await getIndexStatus(id)
      setRepo(prev => prev ? { 
        ...prev, 
        status: s.status as RepoStatus, 
        total_chunks: s.total_chunks 
      } : null)
      if (s.status === 'indexing') {
        setTimeout(pollStatus, 2000)
      } else {
        setIndexing(false)
      }
    } catch {
      setIndexing(false)
    }
  }

  if (loading) return <div className="max-w-3xl mx-auto px-4 py-8 text-center text-gray-500">Loading…</div>
  if (!repo) return <div className="max-w-3xl mx-auto px-4 py-8 text-center text-red-500">Repository not found</div>

  const canIndex = repo.status === 'discovered' || repo.status === 'error'

  return (
    <div className="max-w-3xl mx-auto px-4 py-8">
      <Link to="/" className="inline-flex items-center text-sm text-gray-500 hover:text-gray-700 mb-6">
        ← Back to repositories
      </Link>

      <div className="bg-white rounded-lg shadow p-6 border border-gray-100">
        <div className="flex items-start justify-between mb-6">
          <div>
            <h1 className="text-2xl font-bold text-gray-900">{repo.name}</h1>
            <p className="text-gray-500 mt-1 font-mono text-sm">{repo.path}</p>
          </div>
          <StatusBadge status={repo.status} />
        </div>

        <div className="grid grid-cols-2 md:grid-cols-4 gap-4 mb-6">
          <div className="p-3 bg-gray-50 rounded">
            <p className="text-xs text-gray-500">Files</p>
            <p className="text-2xl font-bold text-gray-900">{repo.total_files}</p>
          </div>
          <div className="p-3 bg-gray-50 rounded">
            <p className="text-xs text-gray-500">Chunks</p>
            <p className="text-2xl font-bold text-gray-900">{repo.total_chunks}</p>
          </div>
          <div className="p-3 bg-gray-50 rounded">
            <p className="text-xs text-gray-500">Revision</p>
            <p className="text-lg font-bold text-gray-900 font-mono">{repo.revision}</p>
          </div>
          <div className="p-3 bg-gray-50 rounded">
            <p className="text-xs text-gray-500">Status</p>
            <p className="text-lg font-bold text-gray-900 capitalize">{repo.status}</p>
          </div>
        </div>

        {repo.languages && (
          <div className="mb-6">
            <h3 className="text-sm font-medium text-gray-700 mb-2">Languages</h3>
            <div className="flex flex-wrap gap-2">
              {Object.entries(repo.languages).map(([lang, count]) => (
                <span key={lang} className="px-3 py-1 bg-indigo-50 text-indigo-700 rounded text-sm">
                  {lang}: {count}
                </span>
              ))}
            </div>
          </div>
        )}

        <div className="flex gap-3">
          <button
            onClick={handleIndex}
            disabled={!canIndex || indexing}
            className="px-4 py-2 text-sm font-medium text-white bg-indigo-600 rounded hover:bg-indigo-700 disabled:opacity-50"
          >
            {indexing ? 'Indexing…' : canIndex ? 'Index Repository' : 'Re-index'}
          </button>

          {repo.status === 'indexed' && (
            <Link
              to={`/query/${repo.id}`}
              className="px-4 py-2 text-sm font-medium text-white bg-purple-600 rounded hover:bg-purple-700"
            >
              Ask Questions
            </Link>
          )}
        </div>

        {repo.error && (
          <div className="mt-4 p-3 bg-red-50 text-red-700 rounded text-sm">
            Error: {repo.error}
          </div>
        )}
      </div>
    </div>
  )
}
