import { Citation } from '../types'

interface CitationListProps {
  citations: Citation[]
}

export default function CitationList({ citations }: CitationListProps) {
  if (citations.length === 0) return null

  return (
    <div className="mt-6 pt-4 border-t border-gray-200">
      <h4 className="font-medium text-gray-900 mb-3">Citations ({citations.filter(c => c.valid).length})</h4>
      <div className="space-y-2">
        {citations.map((citation, i) => (
          <div
            key={`${citation.chunk_id}-${i}`}
            className={`p-3 rounded border text-sm ${
              citation.valid
                ? 'bg-green-50 border-green-200'
                : 'bg-red-50 border-red-200'
            }`}
          >
            <div className="flex items-center justify-between">
              <div className="flex-1 min-w-0">
                <p className="font-mono text-indigo-600 truncate">
                  {citation.file_path}
                </p>
                <div className="flex items-center gap-2 mt-1 text-xs text-gray-500">
                  {citation.symbol && (
                    <span className="px-1.5 py-0.5 bg-gray-200 rounded">{citation.symbol}</span>
                  )}
                  <span>{citation.lines}</span>
                  <span className="px-1.5 py-0.5 rounded text-xs font-medium ${
                    citation.valid ? 'bg-green-100 text-green-700' : 'bg-red-100 text-red-700'
                  }">
                    {citation.valid ? 'Valid' : 'Invalid'}
                  </span>
                </div>
              </div>
              <span className="text-xs text-gray-400 font-mono ml-2">
                {citation.chunk_id.slice(0, 12)}…
              </span>
            </div>
          </div>
        ))}
      </div>
    </div>
  )
}
