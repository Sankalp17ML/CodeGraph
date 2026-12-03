import { useEffect, useMemo, useRef, useState } from 'react'
import * as THREE from 'three'
import { GraphEdge, GraphNode, GraphResponse } from '../api'

interface KnowledgeGraphProps {
  graphData: GraphResponse | null
  loading: boolean
  error: string
  highlightedNodeId: string | null
  edgeFilters: string[]
  focusNodeId: string | null
  depth: number
  showLabels: boolean
  theme: 'dark' | 'light'
  onEdgeFiltersChange: (types: string[]) => void
  onSelectNode: (nodeId: string) => void
  onFocusNode: (nodeId: string | null) => void
  onDepthChange: (d: number) => void
  onToggleLabels: () => void
}

const ALL_EDGE_TYPES = ['CONTAINS', 'IMPORTS', 'CALLS', 'INHERITS', 'TESTS']

const NODE_COLORS: Record<string, string> = {
  module: '#dc2626',
  class: '#991b1b',
  function: '#3f3f46',
  method: '#ef4444',
  documentation: '#71717a',
  fallback: '#a1a1aa',
}

const EDGE_COLORS: Record<string, string> = {
  CONTAINS: '#cbd5e1',
  IMPORTS: '#dc2626',
  CALLS: '#52525b',
  INHERITS: '#b91c1c',
  TESTS: '#f87171',
}

const spriteCache = new Map<string, THREE.Texture>()
function nodeSpriteTexture(color: string): THREE.Texture {
  const hit = spriteCache.get(color)
  if (hit) return hit
  const c = document.createElement('canvas')
  c.width = c.height = 128
  const g = c.getContext('2d')!
  const grad = g.createRadialGradient(64, 64, 3, 64, 64, 60)
  grad.addColorStop(0, '#ffffff')
  grad.addColorStop(0.28, color)
  grad.addColorStop(0.55, color + '55')
  grad.addColorStop(1, color + '00')
  g.fillStyle = grad
  g.fillRect(0, 0, 128, 128)
  const tex = new THREE.CanvasTexture(c)
  spriteCache.set(color, tex)
  return tex
}

const textSpriteCache = new Map<string, { tex: THREE.Texture; aspect: number }>()

function formatNodeDisplayName(node: { chunk_type?: string; symbol_name?: string | null; file_path: string }): string {
  const fileName = node.file_path.split('/').pop() || node.file_path
  if (!node.symbol_name || node.chunk_type === 'module' || node.chunk_type === 'documentation' || node.chunk_type === 'fallback') {
    return fileName
  }
  return `${fileName} · ${node.symbol_name}`
}

function makeTextSprite(label: string, isLight: boolean, active: boolean): THREE.Sprite {
  const clipped = label.length > 26 ? label.slice(0, 25) + '…' : label
  const key = `${clipped}|${isLight ? 'L' : 'D'}|${active ? 'A' : 'N'}`
  let entry = textSpriteCache.get(key)
  if (!entry) {
    const c = document.createElement('canvas')
    const ctx = c.getContext('2d')!
    const font = '600 22px "JetBrains Mono", monospace'
    ctx.font = font
    const metrics = ctx.measureText(clipped)
    const padX = 14
    const w = Math.max(64, Math.ceil(metrics.width) + padX * 2)
    const h = 38
    c.width = w
    c.height = h
    ctx.font = font
    ctx.textAlign = 'center'
    ctx.textBaseline = 'middle'

    ctx.fillStyle = active
      ? '#dc2626'
      : isLight
        ? 'rgba(255, 255, 255, 0.9)'
        : 'rgba(25, 27, 32, 0.9)'
    ctx.strokeStyle = active ? '#991b1b' : isLight ? '#cbd2d9' : '#3b404d'
    ctx.lineWidth = 2
    ctx.beginPath()
    if (typeof ctx.roundRect === 'function') {
      ctx.roundRect(2, 2, w - 4, h - 4, 8)
    } else {
      ctx.rect(2, 2, w - 4, h - 4)
    }
    ctx.fill()
    ctx.stroke()

    ctx.fillStyle = active ? '#ffffff' : isLight ? '#18181b' : '#f4f4f5'
    ctx.fillText(clipped, w / 2, h / 2 + 1)

    const tex = new THREE.CanvasTexture(c)
    tex.needsUpdate = true
    entry = { tex, aspect: w / h }
    textSpriteCache.set(key, entry)
  }

  const mat = new THREE.SpriteMaterial({
    map: entry.tex,
    transparent: true,
    depthWrite: false,
  })
  const sprite = new THREE.Sprite(mat)
  const height = 6.2
  sprite.scale.set(height * entry.aspect, height, 1)
  return sprite
}

function makeNodeObject(
  node: { chunk_type?: string; symbol_name?: string | null; file_path: string },
  size: number,
  active: boolean,
  showLabel: boolean,
  isLight: boolean
): THREE.Object3D {
  const group = new THREE.Group()
  const type = node.chunk_type || 'fallback'
  const color = active ? '#b91c1c' : NODE_COLORS[type] || NODE_COLORS.fallback
  const mat = new THREE.SpriteMaterial({
    map: nodeSpriteTexture(color),
    transparent: true,
    depthWrite: false,
    blending: THREE.NormalBlending,
  })
  const dot = new THREE.Sprite(mat)
  dot.scale.set(size * 5, size * 5, 1)
  group.add(dot)

  if (showLabel || active) {
    const labelSprite = makeTextSprite(formatNodeDisplayName(node), isLight, active)
    labelSprite.position.set(0, -(size * 2.4 + 4.5), 0)
    group.add(labelSprite)
  }
  return group
}

interface LayoutNode extends GraphNode {
  x: number
  y: number
  vx: number
  vy: number
}

function Graph2DCanvas({
  nodes,
  edges,
  highlightedNodeId,
  focusNodeId,
  showLabels,
  theme,
  zoomScale,
  layoutNonce,
  onSelectNode,
}: {
  nodes: GraphNode[]
  edges: GraphEdge[]
  highlightedNodeId: string | null
  focusNodeId: string | null
  showLabels: boolean
  theme: 'dark' | 'light'
  zoomScale: number
  layoutNonce: number
  onSelectNode: (id: string) => void
}) {
  const canvasRef = useRef<HTMLCanvasElement | null>(null)
  const positionsRef = useRef<LayoutNode[]>([])

  const layout = useMemo(() => {
    const width = 760
    const height = 520
    const cx = width / 2
    const cy = height / 2
    const count = Math.max(1, nodes.length)

    const simNodes: LayoutNode[] = nodes.map((n, idx) => {
      const angle = (2 * Math.PI * idx) / count + layoutNonce * 0.4
      const radius = idx === 0 && count > 3 ? 0 : Math.min(width, height) * 0.34
      return {
        ...n,
        x: cx + Math.cos(angle) * radius,
        y: cy + Math.sin(angle) * radius,
        vx: 0,
        vy: 0,
      }
    })

    const byId = new Map(simNodes.map((n) => [n.id, n]))
    for (let iter = 0; iter < 65; iter++) {
      for (let i = 0; i < simNodes.length; i++) {
        for (let j = i + 1; j < simNodes.length; j++) {
          const a = simNodes[i]
          const b = simNodes[j]
          const dx = b.x - a.x
          const dy = b.y - a.y
          const dist2 = dx * dx + dy * dy + 1
          const force = 900 / dist2
          a.vx -= dx * force
          a.vy -= dy * force
          b.vx += dx * force
          b.vy += dy * force
        }
      }
      for (const e of edges) {
        const s = byId.get(e.source)
        const t = byId.get(e.target)
        if (!s || !t) continue
        const dx = t.x - s.x
        const dy = t.y - s.y
        s.vx += dx * 0.015
        s.vy += dy * 0.015
        t.vx -= dx * 0.015
        t.vy -= dy * 0.015
      }
      for (const n of simNodes) {
        n.vx += (cx - n.x) * 0.012
        n.vy += (cy - n.y) * 0.012
        n.x = Math.max(40, Math.min(width - 40, n.x + n.vx * 0.14))
        n.y = Math.max(30, Math.min(height - 30, n.y + n.vy * 0.14))
        n.vx *= 0.65
        n.vy *= 0.65
      }
    }
    return { simNodes, width, height }
  }, [nodes, edges, layoutNonce])

  useEffect(() => {
    positionsRef.current = layout.simNodes
    const canvas = canvasRef.current
    if (!canvas) return
    const ctx = canvas.getContext('2d')
    if (!ctx) return

    const { width, height, simNodes } = layout
    const dpr = window.devicePixelRatio || 1
    canvas.width = width * dpr
    canvas.height = height * dpr
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0)

    const isLight = theme === 'light'
    ctx.fillStyle = isLight ? '#eef0f3' : '#121316'
    ctx.fillRect(0, 0, width, height)

    ctx.save()
    ctx.translate(width / 2, height / 2)
    ctx.scale(zoomScale, zoomScale)
    ctx.translate(-width / 2, -height / 2)

    const byId = new Map(simNodes.map((n) => [n.id, n]))
    const activeId = highlightedNodeId || focusNodeId
    const connected = new Set<string>()
    if (activeId) {
      connected.add(activeId)
      for (const e of edges) {
        if (e.source === activeId) connected.add(e.target)
        if (e.target === activeId) connected.add(e.source)
      }
    }

    for (const e of edges) {
      const s = byId.get(e.source)
      const t = byId.get(e.target)
      if (!s || !t) continue
      const isHighlighted = activeId && (e.source === activeId || e.target === activeId)
      ctx.strokeStyle = EDGE_COLORS[e.edge_type] || '#dc2626'
      ctx.globalAlpha = activeId ? (isHighlighted ? 0.95 : 0.14) : e.edge_type === 'CONTAINS' ? 0.35 : 0.72
      ctx.lineWidth = isHighlighted ? 1.8 : 1.1
      ctx.beginPath()
      ctx.moveTo(s.x, s.y)
      ctx.lineTo(t.x, t.y)
      ctx.stroke()
    }
    ctx.globalAlpha = 1

    ctx.font = '10.5px "JetBrains Mono", monospace'
    for (const n of simNodes) {
      const isSelected = n.id === highlightedNodeId || n.id === focusNodeId
      const faded = activeId !== null && !connected.has(n.id)
      ctx.globalAlpha = faded ? 0.22 : 1
      const r = isSelected ? 9 : n.chunk_type === 'module' ? 7 : 5
      const nodeColor = NODE_COLORS[n.chunk_type] || '#dc2626'

      ctx.beginPath()
      ctx.arc(n.x, n.y, r + 4, 0, Math.PI * 2)
      ctx.fillStyle = nodeColor + '26'
      ctx.fill()

      ctx.beginPath()
      ctx.arc(n.x, n.y, r, 0, Math.PI * 2)
      ctx.fillStyle = nodeColor
      ctx.fill()

      if (isSelected) {
        ctx.strokeStyle = isLight ? '#0f172a' : '#ffffff'
        ctx.lineWidth = 1.6
        ctx.stroke()
      }

      if (showLabels || isSelected) {
        const label = formatNodeDisplayName(n).slice(0, 26)
        const textW = ctx.measureText(label).width
        const lx = n.x + r + 5
        const ly = n.y - 7
        ctx.fillStyle = isSelected
          ? '#dc2626'
          : isLight
            ? 'rgba(255, 255, 255, 0.88)'
            : 'rgba(25, 27, 32, 0.88)'
        ctx.fillRect(lx - 3, ly, textW + 6, 15)
        ctx.fillStyle = isSelected ? '#ffffff' : isLight ? '#18181b' : '#f4f4f5'
        ctx.fillText(label, lx, n.y + 4)
      }
    }
    ctx.restore()
  }, [layout, edges, highlightedNodeId, focusNodeId, showLabels, theme, zoomScale])

  const handleClick = (e: React.MouseEvent<HTMLCanvasElement>) => {
    const canvas = canvasRef.current
    if (!canvas) return
    const rect = canvas.getBoundingClientRect()
    const rawX = ((e.clientX - rect.left) * layout.width) / rect.width
    const rawY = ((e.clientY - rect.top) * layout.height) / rect.height
    const mx = (rawX - layout.width / 2) / zoomScale + layout.width / 2
    const my = (rawY - layout.height / 2) / zoomScale + layout.height / 2

    let best: LayoutNode | null = null
    let bestDist = 24 / zoomScale
    for (const n of positionsRef.current) {
      const d = Math.hypot(n.x - mx, n.y - my)
      if (d < bestDist) {
        bestDist = d
        best = n
      }
    }
    if (best) onSelectNode(best.id)
  }

  return (
    <canvas
      ref={canvasRef}
      onClick={handleClick}
      data-testid="graph-2d-fallback"
      style={{ width: '100%', height: '100%', display: 'block', cursor: 'pointer' }}
    />
  )
}

export default function KnowledgeGraph({
  graphData,
  loading,
  error,
  highlightedNodeId,
  edgeFilters,
  focusNodeId,
  depth,
  showLabels,
  theme,
  onEdgeFiltersChange,
  onSelectNode,
  onFocusNode,
  onDepthChange,
  onToggleLabels,
}: KnowledgeGraphProps) {
  const [viewMode, setViewMode] = useState<'3d' | '2d'>('3d')
  const [webglError, setWebglError] = useState('')
  const [zoomScale, setZoomScale] = useState(1)
  const [layoutNonce, setLayoutNonce] = useState(0)
  const containerRef = useRef<HTMLDivElement | null>(null)
  // eslint-disable-next-line @typescript-eslint/no-explicit-any
  const fgRef = useRef<any>(null)

  const latest = useRef({ highlightedNodeId, focusNodeId, showLabels, theme, onSelectNode })
  latest.current = { highlightedNodeId, focusNodeId, showLabels, theme, onSelectNode }
  const refreshRef = useRef<(() => void) | null>(null)

  useEffect(() => {
    if (viewMode !== '3d' || loading || !graphData || !containerRef.current) return
    let disposed = false
    let graphInstance: { _destructor?: () => void } | null = null
    let observer: ResizeObserver | null = null

    const init3D = async () => {
      try {
        const mod = await import('3d-force-graph')
        const el = containerRef.current
        if (disposed || !el) return
        el.innerHTML = ''
        const nodes = graphData.nodes.map((n) => ({ ...n }))
        const links = graphData.edges.map((e) => ({ ...e }))
        // eslint-disable-next-line @typescript-eslint/no-explicit-any
        const buildNodeObj = (n: any) => {
          const active =
            n.id === latest.current.highlightedNodeId || n.id === latest.current.focusNodeId
          return makeNodeObject(
            n,
            active ? 5.2 : n.chunk_type === 'module' ? 4 : 2.6,
            active,
            latest.current.showLabels,
            latest.current.theme === 'light'
          )
        }

        const bg = theme === 'light' ? '#eef0f3' : '#121316'
        const fg = new mod.default(el)
          .width(el.clientWidth || 640)
          .height(el.clientHeight || 480)
          .backgroundColor(bg)
          .showNavInfo(false)
          .graphData({ nodes, links })
          .nodeThreeObject(buildNodeObj)
          // eslint-disable-next-line @typescript-eslint/no-explicit-any
          .nodeLabel((n: any) => `<div style="padding:6px 10px;border-radius:6px;background:#ffffff;color:#18181b;border:1px solid #cbd2d9;font:11.5px 'JetBrains Mono',monospace">${n.symbol_name || n.file_path}<br/><span style="color:#dc2626">${n.chunk_type}</span></div>`)
          // eslint-disable-next-line @typescript-eslint/no-explicit-any
          .linkColor((l: any) => EDGE_COLORS[l.edge_type] || '#dc2626')
          .linkOpacity(0.72)
          // eslint-disable-next-line @typescript-eslint/no-explicit-any
          .linkWidth((l: any) => (l.edge_type === 'CONTAINS' ? 0.5 : 1.1))
          .linkDirectionalArrowLength(3.2)
          .linkDirectionalArrowRelPos(1)
          // eslint-disable-next-line @typescript-eslint/no-explicit-any
          .linkDirectionalParticles((l: any) => (l.edge_type === 'CONTAINS' ? 0 : 2))
          .linkDirectionalParticleWidth(1.5)
          .linkDirectionalParticleSpeed(0.005)
          // eslint-disable-next-line @typescript-eslint/no-explicit-any
          .onNodeClick((n: any) => {
            latest.current.onSelectNode(n.id)
            const dist = Math.hypot(n.x || 0, n.y || 0, n.z || 0) || 1
            const r = 1 + 90 / dist
            fg.cameraPosition({ x: (n.x || 0) * r, y: (n.y || 0) * r, z: (n.z || 0) * r }, n, 900)
          })

        fgRef.current = fg
        refreshRef.current = () => fg.nodeThreeObject(buildNodeObj)
        if (typeof ResizeObserver !== 'undefined') {
          observer = new ResizeObserver(() => {
            if (el.clientWidth > 0 && el.clientHeight > 0) {
              fg.width(el.clientWidth).height(el.clientHeight)
            }
          })
          observer.observe(el)
        }
        graphInstance = fg as unknown as { _destructor?: () => void }
        setWebglError('')
      } catch (err) {
        if (!disposed) {
          const msg = err instanceof Error ? err.message : String(err)
          console.error('3D graph initialization failed:', err)
          setWebglError(msg || 'WebGL context creation failed')
          setViewMode('2d')
        }
      }
    }

    init3D()
    return () => {
      disposed = true
      observer?.disconnect()
      refreshRef.current = null
      fgRef.current = null
      graphInstance?._destructor?.()
    }
  }, [viewMode, loading, graphData, theme, layoutNonce])

  useEffect(() => {
    refreshRef.current?.()
  }, [highlightedNodeId, focusNodeId, showLabels, theme])

  const toggleEdgeType = (edgeType: string) => {
    if (edgeFilters.includes(edgeType)) {
      onEdgeFiltersChange(edgeFilters.filter((t) => t !== edgeType))
    } else {
      onEdgeFiltersChange([...edgeFilters, edgeType])
    }
  }

  return (
    <div className="cg-graph-stage">
      {error && (
        <div className="cg-alert error" style={{ position: 'relative', zIndex: 6, marginTop: 56 }}>
          {error}
        </div>
      )}
      {webglError && (
        <div className="cg-alert info" style={{ position: 'relative', zIndex: 6, marginTop: 56 }}>
          3D WebGL renderer unavailable ({webglError}); showing interactive 2D graph.
        </div>
      )}

      {loading ? (
        <div style={{ display: 'grid', placeItems: 'center', height: '100%', color: 'var(--muted)' }}>
          Loading knowledge graph…
        </div>
      ) : !graphData || graphData.nodes.length === 0 ? (
        <div style={{ display: 'grid', placeItems: 'center', height: '100%', color: 'var(--dim)', padding: 24, textAlign: 'center' }}>
          No graph nodes found. Add and index a repository to explore the dependency graph.
        </div>
      ) : viewMode === '3d' ? (
        <div ref={containerRef} className="cg-graph-canvas" />
      ) : (
        <Graph2DCanvas
          nodes={graphData.nodes}
          edges={graphData.edges}
          highlightedNodeId={highlightedNodeId}
          focusNodeId={focusNodeId}
          showLabels={showLabels}
          theme={theme}
          zoomScale={zoomScale}
          layoutNonce={layoutNonce}
          onSelectNode={onSelectNode}
        />
      )}

      {/* Floating bottom-left legend */}
      <div className="cg-legend">
        <span><i className="cg-lg" style={{ background: '#dc2626' }} />module</span>
        <span><i className="cg-lg" style={{ background: '#991b1b' }} />class</span>
        <span><i className="cg-lg" style={{ background: '#3f3f46' }} />function</span>
        <span><i className="cg-lg" style={{ background: '#ef4444' }} />method</span>
      </div>

      {/* Floating bottom-right controls */}
      <div className="cg-edge-bar">
        <div className="cg-tb">
          <button type="button" onClick={() => setZoomScale((z) => Math.min(2.4, z * 1.2))} aria-label="Zoom in">+</button>
          <button type="button" onClick={() => setZoomScale((z) => Math.max(0.5, z / 1.2))} aria-label="Zoom out">−</button>
          <button type="button" onClick={() => { setZoomScale(1); fgRef.current?.zoomToFit?.(400) }}>Fit</button>
        </div>
        <div className="cg-tb">
          <button type="button" className={viewMode === '3d' ? 'on' : ''} onClick={() => { setWebglError(''); setViewMode('3d') }}>3D</button>
          <button type="button" className={viewMode === '2d' ? 'on' : ''} onClick={() => setViewMode('2d')}>2D</button>
          <button type="button" className={showLabels ? 'on' : ''} onClick={onToggleLabels}>Labels</button>
          <button type="button" onClick={() => setLayoutNonce((n) => n + 1)}>Re-layout</button>
        </div>
        <select
          aria-label="Graph expansion depth"
          className="cg-edge-chip on"
          value={depth}
          onChange={(e) => onDepthChange(Number(e.target.value))}
        >
          <option value={1}>1 hop</option>
          <option value={2}>2 hops</option>
          <option value={3}>3 hops</option>
        </select>
        {focusNodeId && (
          <button type="button" className="cg-edge-chip on" onClick={() => onFocusNode(null)}>
            Reset focus
          </button>
        )}
        {ALL_EDGE_TYPES.map((edgeType) => (
          <button
            key={edgeType}
            type="button"
            className={`cg-edge-chip ${edgeFilters.includes(edgeType) ? 'on' : ''}`}
            onClick={() => toggleEdgeType(edgeType)}
          >
            {edgeType}
          </button>
        ))}
      </div>
    </div>
  )
}
