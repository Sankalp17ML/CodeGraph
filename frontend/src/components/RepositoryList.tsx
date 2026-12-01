import { useState } from 'react'
import RepositoryCard from './RepositoryCard'
import { listRepositories, createRepository } from '../api'
import { Repository } from '../types'

export default function RepositoryList() {
  const [repos, setRepos] = useState<Repository[]>([])
  const [loading, setLoading] = useState(true)
  const [showAdd, setShowAdd] = useState(false)
  const [newRepo, setNewRepo] = useState({ path: '', name: '' })
  const [error, setError] = useState('')

  const loadRepos = async () => {
    try {
      const data = await listRepositories()
      setRepos(data)
    } catch (err) {
      setError('Failed to load repositories')
    } finally {
      setLoading(false)
    }
  }

  const handleAdd = async (e: React.FormEvent) => {
    e.preventDefault()
    setError('')
    try {
      await createRepository({ path: newRepo.path, name: newRepo.name || undefined })
      setShowAdd(false)
      setNewRepo({ path: '', name: '' })
      loadRepos()
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Failed to add repository')
    }
  }

  return (
    <div className="max-w-6xl mx-auto px-4 py-8">
      <div className="flex items-center justify-between mb-6">
        <h1 className="text-2xl font-bold text-gray-900">Repositories</h1>
        <button
          onClick={() => setShowAdd(true)}
          className="px-4 py-2 text-sm font-medium text-white bg-indigo-600 rounded hover:bg-indigo-700"
        >
          + Add Repository
        </button>
      </div>

      {error && (
        <div className="mb-4 p-3 bg-red-50 text-red-700 rounded text-sm" role="alert">
          {error}
        </div>
      )}

      {showAdd && (
        <div className="mb-6 p-4 bg-white rounded-lg shadow border border-gray-100">
          <h2 className="text-lg font-medium mb-3">Add Repository</h2>
          <form onSubmit={handleAdd} className="space-y-3">
            <div>
              <label className="block text-sm font-medium text-gray-700 mb-1">
                Path (absolute)
              </label>
              <input
                type="text"
                value={newRepo.path}
                onChange={(e) => setNewRepo({ ...newRepo, path: e.target.value })}
                placeholder="/home/user/my-project"
                required
                className="w-full px-3 py-2 border border-gray-300 rounded focus:ring-2 focus:ring-indigo-500 focus:border-indigo-500"
              />
            </div>
            <div>
              <label className="block text-sm font-medium text-gray-700 mb-1">
                Name (optional)
              </label>
              <input
                type="text"
                value={newRepo.name}
                onChange={(e) => setNewRepo({ ...newRepo, name: e.target.value })}
                placeholder="My Project"
                className="w-full px-3 py-2 border border-gray-300 rounded focus:ring-2 focus:ring-indigo-500 focus:border-indigo-500"
              />
            </div>
            <div className="flex gap-2">
              <button type="submit" className="px-4 py-2 text-sm font-medium text-white bg-indigo-600 rounded hover:bg-indigo-700">
                Add
              </button>
              <button
                type="button"
                onClick={() => setShowAdd(false)}
                className="px-4 py-2 text-sm font-medium text-gray-700 bg-gray-100 rounded hover:bg-gray-200"
              >
                Cancel
              </button>
            </div>
          </form>
        </div>
      )}

      {loading ? (
        <div className="text-center py-8 text-gray-500">Loading...</div>
      ) : repos.length === 0 ? (
        <div className="text-center py-12">
          <p className="text-gray-500 mb-4">No repositories yet</p>
          <button
            onClick={() => setShowAdd(true)}
            className="px-4 py-2 text-sm font-medium text-white bg-indigo-600 rounded hover:bg-indigo-700"
          >
            Add Your First Repository
          </button>
        </div>
      ) : (
        <div className="grid gap-4 md:grid-cols-2 lg:grid-cols-3">
          {repos.map((repo) => (
            <RepositoryCard key={repo.id} repo={repo} onRefresh={loadRepos} />
          ))}
        </div>
      )}
    </div>
  )
}
