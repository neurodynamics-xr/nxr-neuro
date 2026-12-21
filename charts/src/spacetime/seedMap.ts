/**
 * THE SEED MAP: a field on M x M (a cross-spectrum at one frequency and time cell) read at one seed vertex, drawn on M as maps. The session reads the
 * row (`seed_row`: coherence and lag of every vertex with the seed, and the power) and the phase current's vectors (`edge_vectors`, the sharp of the
 * near-diagonal imaginary part on the edges); this module draws what they made and moves the seed when a vertex is clicked.
 *
 *   coherence   |C(x, seed)| / sqrt(C(x, x) C(seed, seed)), 0 to 1, viridis
 *   lag         arg C(x, seed) / (2 pi f): the vertex's phase relative to the seed, in time; positive: ahead. Diverging, symmetric about 0 (wrapped, not unwrapped)
 *   power       C(x, x), the diagonal
 *   flow        the phase current: LIC coloured by its magnitude over the whole range (cividis, never clipped) with a black arrow at every vertex, its length by the magnitude
 * The seed is marked on every map. Clicking a vertex of a map calls `onSeed(vertex)`; the host asks the session for the new row and calls `drawSeedMap` again
 * (the previous drawables are removed with `clear()`).
 */
import type { Axes } from '../Axes'
import type { Drawable } from '../Drawable'
import type { Surface } from '../Surface'
import type { Limits } from '../limits'
import type { Field, Manifold } from '../objects/core'
import { attribute, facesOf, positionsOf, toFloat32 } from '../objects/fromManifold'
import { createVertexPicker } from '../selection/vertexPicker'
import { placementOf } from '../objects/fromManifold'
import type { MeshPlacement } from '../placement/meshPlacement'

export interface SeedMapInput {
  /** the surface the maps lie on (M) */
  surface: Manifold
  seed: number
  coherence: Field
  lag: Field
  power?: Field
  /** the phase current at the vertices (vector3, [n x 3]) */
  vectors?: Field
}

export interface SeedMapAxes {
  coherence: Axes
  lag: Axes
  power?: Axes
  /** the phase current's axes: a 3-D axes looked at from above (the LIC is a screen-space pass over the whole viewport, which a 2-D axes' margins would offset) */
  flow?: Axes
}

export interface SeedMapOptions {
  /** the lag's range in its unit (default: symmetric about 0 over the largest magnitude) */
  lagLimits?: Limits
  /** a seed marker's colour (CSS) */
  markerColor?: string
  /** called with the vertex a click lands on */
  onSeed?: (vertex: number) => void
}

export interface SeedMap {
  readonly seed: number
  readonly coherence: Surface
  readonly lag: Surface
  readonly power: Surface | null
  readonly flow: Drawable[]
  readonly lagLimits: Limits
  readonly drawables: readonly Drawable[]
  /** remove every drawable and the click handlers */
  clear(): void
}

const valuesOf = (f: Field): Float32Array => toFloat32((f as unknown as { values: ArrayLike<number | bigint> }).values)
const unitOf = (f: Field): string => String((f as unknown as { properties?: () => { unit?: string } }).properties?.()?.unit ?? '')

export function drawSeedMap(axes: SeedMapAxes, input: SeedMapInput, options: SeedMapOptions = {}): SeedMap {
  const { surface, seed } = input
  const n = Number(attribute(surface, 'n_vertices'))
  if (!(seed >= 0 && seed < n)) throw new Error(`drawSeedMap: the seed ${seed} is not a vertex of ${surface.name} (0 to ${n - 1})`)
  for (const f of [input.coherence, input.lag, ...(input.power ? [input.power] : [])]) {
    if (valuesOf(f).length !== n) throw new Error(`drawSeedMap: ${f.name} holds ${valuesOf(f).length} values, the surface has ${n} vertices`)
  }
  const drawables: Drawable[] = []
  const positions = positionsOf(surface), faces = facesOf(surface)
  const lag = valuesOf(input.lag)
  let peak = 0
  for (const v of lag) if (Number.isFinite(v)) peak = Math.max(peak, Math.abs(v))
  const lagLimits: Limits = options.lagLimits ?? [-(peak || 1), peak || 1]

  // the seed: a white ring in a black casing, drawn as lines in the map's plane (a point sprite is for 3-D axes: its pull toward the camera moves it on a flat map)
  let lo = Infinity, hi = -Infinity
  for (let i = 0; i < positions.length; i++) { lo = Math.min(lo, positions[i]!); hi = Math.max(hi, positions[i]!) }
  const radius = 0.03 * (hi - lo)
  const ring = (z: number) => { const out: number[] = []; for (let k = 0; k <= 32; k++) { const a = (2 * Math.PI * k) / 32; out.push(positions[3 * seed]! + radius * Math.cos(a), positions[3 * seed + 1]! + radius * Math.sin(a), positions[3 * seed + 2]! + z) } return out }
  const mark = (ax: Axes) => {
    const casing = ax.pathLines([ring(0.03)], { color: '#000000', width: 5 })
    const white = ax.pathLines([ring(0.02)], { color: '#ffffff', width: 2.2 })
    drawables.push(casing, white)
  }
  const surfaceOn = (ax: Axes, field: Field, colormap: string, clim: Limits, name: string): Surface => {
    // unlit and double-sided: the colour IS the datum (no shading), whichever way the faces are wound
    const s = ax.surface(placementOf(surface) as MeshPlacement, { scalar: valuesOf(field), clim, doubleSided: true, shading: 'unlit', timepoint: 0 })   // one frame: a playing clock must not move it
    s.colormap = colormap
    ax.title = name
    drawables.push(s)
    mark(ax)
    return s
  }
  const coherence = surfaceOn(axes.coherence, input.coherence, 'viridis', [0, 1], 'coherence with the seed')
  const lagUnit = unitOf(input.lag)
  const lagMap = surfaceOn(axes.lag, input.lag, 'RdBu_r', lagLimits, `lag to the seed${lagUnit ? ` (${lagUnit})` : ''}`)
  let power: Surface | null = null
  if (input.power && axes.power) {
    const p = valuesOf(input.power)
    let hi = 0
    for (const v of p) if (Number.isFinite(v)) hi = Math.max(hi, v)
    power = surfaceOn(axes.power, input.power, 'cividis', [0, hi || 1], 'power')
  }
  const flow: Drawable[] = []
  if (input.vectors && axes.flow) {
    const ax = axes.flow
    const vectors = valuesOf(input.vectors)
    if (vectors.length !== 3 * n) throw new Error(`drawSeedMap: ${input.vectors.name} holds ${vectors.length} numbers, ${n} vertices of 3 are expected`)
    let top = 0
    for (let v = 0; v < n; v++) top = Math.max(top, Math.hypot(vectors[3 * v]!, vectors[3 * v + 1]!, vectors[3 * v + 2]!))
    // the flow look: LIC coloured by the magnitude over the whole range (cividis, never clipped), and a black arrow at every vertex, its length by the magnitude
    const lic = ax.lic(positions, faces, vectors, 1, { colormap: 'cividis', top: top || 1, fade: false })
    flow.push(lic)
    const arrows = []
    for (let v = 0; v < n; v++) {
      const m = Math.hypot(vectors[3 * v]!, vectors[3 * v + 1]!, vectors[3 * v + 2]!)
      if (m > 0) arrows.push({ vertex: v, direction: [vectors[3 * v]!, vectors[3 * v + 1]!, vectors[3 * v + 2]!] as const, magnitude: m })
    }
    const extent = (() => { let lo = Infinity, hi = -Infinity; for (let i = 0; i < positions.length; i++) { lo = Math.min(lo, positions[i]!); hi = Math.max(hi, positions[i]!) } return hi - lo })()
    flow.push(ax.surfaceArrows({ positions, faces }, arrows, { color: '#000000', lengthMode: 'magnitude', scale: (0.08 * extent) / (top || 1), lineWidth: 0.006 * extent, headWidth: 0.022 * extent, headLength: 0.028 * extent }))
    ax.title = `phase current, colour ${(top || 1).toPrecision(3)} at most`
    drawables.push(...flow)
    mark(ax)
  }
  const pickers: Array<{ dispose(): void }> = []
  const handlers: Array<() => void> = []
  if (options.onSeed) {
    for (const [ax, surf] of [[axes.coherence, coherence], [axes.lag, lagMap], ...(power && axes.power ? [[axes.power, power] as const] : [])] as const) {
      const element = ax.figure.canvas
      const picker = createVertexPicker(ax, surf.mesh, element)
      const onClick = (e: MouseEvent) => { const hit = picker.pick(e.clientX, e.clientY); if (hit) options.onSeed!(hit.vertexId) }
      element.addEventListener('click', onClick)
      handlers.push(() => element.removeEventListener('click', onClick))
      pickers.push(picker)
    }
  }
  return {
    seed, coherence, lag: lagMap, power, flow, lagLimits, drawables,
    clear() {
      for (const h of handlers) h()
      for (const p of pickers) p.dispose()
      for (const d of drawables) { d.dispose?.() }
    },
  }
}
