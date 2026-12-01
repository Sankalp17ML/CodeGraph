import { useEffect, useState } from 'react'
import { useParams, Link } from 'react-router-dom'
import { getRepository } from '../api'
import { Repository } from '../types'
import QueryInterface from '../components/QueryInterface'

export default function QueryPage() {
  const { id } = useParams<{ id: string }>()
  const [repo, setRepo] = useState<Repository | null>(null)
  const [loading, setLoading] = useState(true)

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

  if (loading) return <div className="max-w-3xl mx-auto px-4 py-8 text-center text-gray-500">Loading…</div>
  if (!repo) return <div className="max-w-3xl mx-auto px-4 py-8 text-center text-red-500">Repository not found</div>
  if (repo.status !== 'indexed') {
    return (
      <div className="max-w-3xl mx-auto px-4 py-8 text-center">
        <p className="text-gray-500 mb-4">Repository must be indexed first</p>
        <Link to={`/repo/${repo.id}`} className="text-indigo-600 hover:underline">
          Go to repository
        </Link>
      </div>
    )
  }

  return <QueryInterface repositoryId={repo.id} repositoryName={repo.name} />
}
