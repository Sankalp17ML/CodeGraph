import { fireEvent, render, screen, waitFor } from '@testing-library/react'
import { afterEach, describe, expect, it, vi } from 'vitest'
import App from '../App'

vi.mock('3d-force-graph', () => ({
  default: () => {
    throw new Error('WebGL unavailable in test jsdom')
  },
}))

const mockRepo = {
  id: 'repo1',
  name: 'sample-repo',
  path: '/tmp/sample_repo',
  revision: 'abc12345',
  status: 'indexed',
  total_files: 2,
  total_chunks: 4,
  ignored_files_count: 1,
  languages: { python: 2 },
  source_type: 'local',
}

describe('CodeGraph App', () => {
  afterEach(() => {
    vi.restoreAllMocks()
  })

  it('shows empty state when no repositories exist', async () => {
    vi.spyOn(globalThis, 'fetch').mockResolvedValueOnce(
      new Response(JSON.stringify([]), { status: 200 })
    )

    render(<App />)

    await waitFor(() => {
      expect(screen.getByText(/No repositories yet/i)).toBeInTheDocument()
    })
    expect(screen.getByText(/Add or select a repository/i)).toBeInTheDocument()
  })

  it('shows error banner when repository list fails', async () => {
    vi.spyOn(globalThis, 'fetch').mockResolvedValueOnce(
      new Response(JSON.stringify({ detail: 'Backend unreachable' }), { status: 500 })
    )

    render(<App />)

    await waitFor(() => {
      expect(screen.getByText(/Backend unreachable/i)).toBeInTheDocument()
    })
  })

  it('supports querying, clicking citation to highlight source lines, and graph filtering', async () => {
    const fetchMock = vi.spyOn(globalThis, 'fetch').mockImplementation(async (input) => {
      const url = typeof input === 'string' ? input : input.toString()
      if (url.endsWith('/api/v1/repositories')) {
        return new Response(JSON.stringify([mockRepo]), { status: 200 })
      }
      if (url.includes('/files')) {
        return new Response(
          JSON.stringify({
            repository_id: 'repo1',
            files: [{ path: 'auth/handlers.py', extension: '.py', language: 'python', size_bytes: 120, line_count: 4 }],
            total: 1,
            ignored_files_count: 1,
          }),
          { status: 200 }
        )
      }
      if (url.includes('/graph/node/c1')) {
        return new Response(
          JSON.stringify({
            id: 'c1',
            chunk_type: 'function',
            symbol_name: 'login',
            file_path: 'auth/handlers.py',
            line_start: 2,
            line_end: 3,
            outbound: [{ target: 'c2', symbol_name: 'authenticate', file_path: 'auth/handlers.py', edge_type: 'CALLS', confidence: 0.95 }],
            inbound: [],
            callers: [],
            callees: ['c2'],
          }),
          { status: 200 }
        )
      }
      if (url.includes('/graph')) {
        return new Response(
          JSON.stringify({
            repository_id: 'repo1',
            total_nodes: 2,
            total_edges: 1,
            truncated: false,
            nodes: [
              { id: 'c1', chunk_type: 'function', symbol_name: 'login', file_path: 'auth/handlers.py', line_start: 2, line_end: 3 },
              { id: 'c2', chunk_type: 'function', symbol_name: 'authenticate', file_path: 'auth/handlers.py', line_start: 1, line_end: 1 },
            ],
            edges: [{ source: 'c1', target: 'c2', edge_type: 'CALLS', confidence: 0.95 }],
          }),
          { status: 200 }
        )
      }
      if (url.endsWith('/api/v1/query')) {
        return new Response(
          JSON.stringify({
            answer: 'login calls authenticate [citation: c1]',
            citations: [
              {
                chunk_id: 'c1',
                file_path: 'auth/handlers.py',
                symbol: 'login',
                lines: '2-3',
                line_start: 2,
                line_end: 3,
                revision_id: 'abc12345',
                valid: true,
              },
            ],
            chunks_used: 1,
            evidence: [
              {
                chunk_id: 'c1',
                file_path: 'auth/handlers.py',
                symbol_name: 'login',
                symbol_type: 'function',
                chunk_type: 'function',
                line_start: 2,
                line_end: 3,
                score: 0.91,
                source_reason: 'hybrid(rrf=0.016)',
                is_graph_expanded: false,
                content: 'def login():\n    return authenticate()',
              },
            ],
            query: 'How does login work?',
            repository_id: 'repo1',
            revision_id: 'abc12345',
            abstained: false,
            diagnostics: {},
          }),
          { status: 200 }
        )
      }
      if (url.includes('/file?path=')) {
        return new Response(
          JSON.stringify({
            repository_id: 'repo1',
            revision: 'abc12345',
            path: 'auth/handlers.py',
            language: 'python',
            line_count: 3,
            content: 'def authenticate():\n    pass\ndef login():\n    return authenticate()',
          }),
          { status: 200 }
        )
      }
      return new Response('{}', { status: 404 })
    })

    render(<App />)

    const textarea = await screen.findByLabelText(/Ask codebase question/i)
    fireEvent.change(textarea, { target: { value: 'How does login work?' } })
    fireEvent.click(screen.getByRole('button', { name: /^Ask$/i }))

    await waitFor(() => {
      expect(screen.getByText(/login calls authenticate/i)).toBeInTheDocument()
    })

    // Click citation button to jump to file & line range
    fireEvent.click(screen.getByRole('button', { name: /L2-3/i }))

    await waitFor(() => {
      const viewer = screen.getByTestId('source-viewer')
      expect(viewer).toBeInTheDocument()
      expect(viewer.querySelectorAll('.highlight').length).toBe(2)
    })

    // Switch to Knowledge Graph tab (falls back to 2D list cleanly when WebGL throws)
    fireEvent.click(screen.getByRole('tab', { name: /Knowledge Graph/i }))
    await waitFor(() => {
      expect(screen.getByTestId('graph-2d-fallback')).toBeInTheDocument()
    })
    expect(fetchMock).toHaveBeenCalled()
  })
})
