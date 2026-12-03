import '@testing-library/jest-dom/vitest'
import { fireEvent, render, screen, waitFor } from '@testing-library/react'
import { afterEach, describe, expect, it, vi } from 'vitest'
import App from './App'

vi.mock('3d-force-graph', () => ({
  default: function MockForceGraph3D() {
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
    vi.spyOn(globalThis, 'fetch').mockImplementation(async (input) => {
      const url = typeof input === 'string' ? input : input.toString()
      if (url.endsWith('/api/v1/settings')) {
        return new Response(
          JSON.stringify({
            llm_provider: 'nvidia_nim',
            llm_model: 'poolside/laguna-xs-2.1',
            llm_base_url: 'https://integrate.api.nvidia.com/v1',
            has_api_key: true,
            embedding_provider: 'sentence_transformer',
            embedding_model: 'sentence-transformers/all-MiniLM-L6-v2',
            embedding_device: 'cpu',
          }),
          { status: 200 }
        )
      }
      return new Response(JSON.stringify([]), { status: 200 })
    })

    render(<App />)

    await waitFor(() => {
      expect(screen.getByText(/No repositories yet/i)).toBeInTheDocument()
    })
  })

  it('shows error banner when repository list fails', async () => {
    vi.spyOn(globalThis, 'fetch').mockImplementation(async (input) => {
      const url = typeof input === 'string' ? input : input.toString()
      if (url.endsWith('/api/v1/settings')) {
        return new Response('{}', { status: 200 })
      }
      return new Response(JSON.stringify({ detail: 'Backend unreachable' }), { status: 500 })
    })

    render(<App />)

    await waitFor(() => {
      expect(screen.getByText(/Backend unreachable/i)).toBeInTheDocument()
    })
  })

  it('renders graph view, switches to Ask AI without looping, and highlights cited source lines', async () => {
    const fetchMock = vi.spyOn(globalThis, 'fetch').mockImplementation(async (input) => {
      const url = typeof input === 'string' ? input : input.toString()
      if (url.endsWith('/api/v1/settings')) {
        return new Response(
          JSON.stringify({
            llm_provider: 'nvidia_nim',
            llm_model: 'poolside/laguna-xs-2.1',
            llm_base_url: 'https://integrate.api.nvidia.com/v1',
            has_api_key: true,
            embedding_provider: 'sentence_transformer',
            embedding_model: 'sentence-transformers/all-MiniLM-L6-v2',
            embedding_device: 'cpu',
          }),
          { status: 200 }
        )
      }
      if (url.endsWith('/api/v1/voice/status')) {
        return new Response(
          JSON.stringify({
            available: false,
            voice_cloning_enabled: false,
            has_custom_voice: false,
            custom_voice_name: null,
            active_voice: 'browser',
            catalog_voices: [],
          }),
          { status: 200 }
        )
      }
      if (url.endsWith('/api/v1/repositories')) {
        return new Response(JSON.stringify([mockRepo]), { status: 200 })
      }
      if (url.endsWith('/chats')) {
        return new Response(
          JSON.stringify([
            {
              id: 'prev1',
              repository_id: 'repo1',
              question: 'Previous saved question?',
              answer: 'Previous saved answer.',
              citations: [],
              evidence: [],
              chunks_used: 1,
              revision_id: 'abc12345',
              abstained: false,
              created_at: '2026-12-01T00:00:00',
            },
          ]),
          { status: 200 }
        )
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
            evidence: [],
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

    await waitFor(() => {
      expect(screen.getByTestId('graph-2d-fallback')).toBeInTheDocument()
    })

    // Switch to Ask AI tab and confirm previous saved chat + new Q&A persist across tab switches
    fireEvent.click(screen.getByRole('tab', { name: /Ask AI/i }))
    expect(await screen.findByText(/Previous saved question\?/i)).toBeInTheDocument()
    expect(screen.getByText(/Previous saved answer\./i)).toBeInTheDocument()

    const input = await screen.findByLabelText(/Ask codebase question/i)
    fireEvent.change(input, { target: { value: 'How does login work?' } })
    fireEvent.click(screen.getByRole('button', { name: /^Ask$/i }))

    await waitFor(() => {
      expect(screen.getByText(/login calls authenticate/i)).toBeInTheDocument()
    })

    // Read Aloud strips citation tags cleanly via speechSynthesis when supported
    const speakMock = vi.fn()
    const cancelMock = vi.fn()
    Object.defineProperty(window, 'speechSynthesis', {
      configurable: true,
      value: { speak: speakMock, cancel: cancelMock },
    })
    // eslint-disable-next-line @typescript-eslint/no-explicit-any
    ;(globalThis as any).SpeechSynthesisUtterance = function MockUtterance(this: { text: string }, text: string) {
      this.text = text
    }

    // Switch away to Knowledge Graph and back to Ask AI -> turns remain intact
    fireEvent.click(screen.getByRole('tab', { name: /Knowledge Graph/i }))
    fireEvent.click(screen.getByRole('tab', { name: /Ask AI/i }))
    expect(screen.getByText(/Previous saved question\?/i)).toBeInTheDocument()
    expect(screen.getByText(/login calls authenticate/i)).toBeInTheDocument()

    const readButtons = screen.getAllByRole('button', { name: /Read Aloud/i })
    fireEvent.click(readButtons[1])
    expect(speakMock).toHaveBeenCalledTimes(1)
    expect(speakMock.mock.calls[0][0].text).toBe('login calls authenticate')

    // Click citation pill to highlight source lines in Right panel Preview
    fireEvent.click(screen.getByRole('button', { name: /L2-3/i }))
    await waitFor(() => {
      const viewer = screen.getByTestId('source-viewer')
      expect(viewer).toBeInTheDocument()
      expect(viewer.querySelectorAll('.highlight').length).toBe(2)
    })

    // Ask via top search bar and verify only 2 total /query calls (no loop)
    const topSearch = screen.getByLabelText(/Global codebase search/i)
    fireEvent.change(topSearch, { target: { value: 'where is login defined?' } })
    fireEvent.keyDown(topSearch, { key: 'Enter' })

    await waitFor(() => {
      const queryCalls = fetchMock.mock.calls.filter(([u]) =>
        (typeof u === 'string' ? u : u.toString()).endsWith('/api/v1/query')
      )
      expect(queryCalls).toHaveLength(2)
    })
  })
})
