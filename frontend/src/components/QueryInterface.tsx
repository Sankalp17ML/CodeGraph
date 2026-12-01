import { useState } from 'react'
import { query } from '../api'
import { QueryRequest, QueryResponse } from '../types'
import CitationList from './CitationList'

interface QueryInterfaceProps {
  repositoryId: string
  repositoryName: string
}

export default function QueryInterface({ repositoryId, repositoryName }: QueryInterfaceProps) {
  const [question, setQuestion] = useState('')
  const [response, setResponse] = useState<QueryResponse | null>(null)
  const [loading, setLoading] = useState(false)
  const [error, setError] = useState('')

  const handleSubmit = async (e: React.FormEvent) => {
    e.preventDefault()
    if (!question.trim()) return

    setLoading(true)
    setError('')
    setResponse(null)

    try {
      const data: QueryRequest = {
        question: question.trim(),
        repository_id: repositoryId,
        k: 10,
        alpha: 0.5,
        temperature: 0.1,
        max_tokens: 2048,
      }
      const result = await query(data)
      setResponse(result)
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Query failed')
    } finally {
      setLoading(false)
    }
  }

  return (
    <div className="max-w-3xl mx-auto">
      <div className="mb-6">
        <h2 className="text-xl font-semibold text-gray-900">Ask {repositoryName}</h2>
        <p className="text-gray-500 text-sm mt-1">Get answers grounded in your codebase with citations</p>
      </div>

      <form onSubmit={handleSubmit} className="mb-6">
        <div className="flex gap-2">
          <textarea
            value={question}
            onChange={(e) => setQuestion(e.target.value)}
            placeholder="How does authentication work? What does the retry function do? ..."
            rows={3}
            className="flex-1 px-4 py-3 border border-gray-300 rounded-lg focus:ring-2 focus:ring-indigo-500 focus:border-indigo-500 resize-none"
            disabled={loading}
          />
          <button
            type="submit"
            disabled={loading || !question.trim()}
            className="px-6 py-3 text-white bg-indigo-600 rounded-lg hover:bg-indigo-700 disabled:opacity-50 disabled:cursor-not-allowed whitespace-nowrap"
          >
            {loading ? 'Thinking…' : 'Ask'}
          </button>
        </div>
      </form>

      {error && (
        <div className="mb-4 p-3 bg-red-50 text-red-700 rounded text-sm" role="alert">
          {error}
        </div>
      )}

      {response && (
        <div className="bg-white rounded-lg border border-gray-200 p-6">
          <div className="prose max-w-none text-gray-800">
            {response.answer.split('\n').map((para, i) => (
              <p key={i} className="mb-4">{para}</p>
            ))}
          </div>

          <CitationList citations={response.citations} />

          <div className="mt-4 pt-4 border-t border-gray-200 text-sm text-gray-500 flex justify-between">
            <span>Used {response.chunks_used} chunks</span>
            <span>Repository: {repositoryName}</span>
          </div>
        </div>
      )}
    </div>
  )
}
