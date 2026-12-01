import { SearchResult } from '../types'

interface SearchResultsProps {
  results: SearchResult[]
  query: string
}

export default function SearchResults({ results, query }: SearchResultsProps) {
  if (results.length === 0) {
    return (
      <div className="text-center py-8 text-gray-500">
        No results for "{query}"
      </div>
    )
  }

  return (
    <div className="space-y-3">
      <h3 className="text-lg font-medium text-gray-900">
        {results.length} result{results.length !== 1 ? 's' : ''} for "{query}"
      </h3>
      {results.map((result) => (
        <div key={result.chunk_id} className="bg-white rounded-lg border border-gray-200 p-4 hover:border-indigo-300 transition-colors">
          <div className="flex items-start justify-between">
            <div className="flex-1 min-w-0">
              <div className="flex items-center gap-2 text-sm mb-2">
                <span className="px-2 py-0.5 bg-gray-100 rounded text-xs font-medium text-gray-700">
                  {result.chunk_type}
                </span>
                {result.symbol_name && (
                  <span className="font-mono text-indigo-600">{result.symbol_name}</span>
                )}
                {result.symbol_type && (
                  <span className="text-gray-500 text-xs">({result.symbol_type})</span>
                )}
              </div>
              <p className="text-sm text-gray-600 truncate font-mono">{result.file_path}</p>
              <p className="text-xs text-gray-400 mt-1">
                Lines {result.line_start}–{result.line_end} • Score: {result.score.toFixed(3)}
              </p>
            </div>
            <span className="px-2 py-1 bg-indigo-50 text-indigo-700 rounded text-sm font-mono">
              {result.score.toFixed(3)}
            </span>
          </div>
          <details className="mt-3">
            <summary className="text-xs text-gray-500 hover:text-gray-700 cursor-pointer">
              Show code
            </summary>
            <pre className="mt-2 p-3 bg-gray-50 rounded overflow-x-auto text-xs text-gray-800 max-h-48">
              <code>{result.content}</code>
            </pre>
          </details>
        </div>
      ))}
    </div>
  )
}
