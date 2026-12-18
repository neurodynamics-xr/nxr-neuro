/**
 * THE SPACE-TIME PAGE's logic (apart from its markup, so a check can drive it): a short segment of a field on the cortex x time, seen five ways.
 *   CORTEX      the field on the cortex at each instant; the session clock's cursor and rate (rate in seconds of recording a second of wall time)
 *   PRISM       a small patch about a centre vertex (the session's distance selection, L-S05 with L-ME13) in its local chart (the session's log map, L-M21),
 *               with time extruded upward: the stacked copies of the patch (cells of the product complex, L-M40), the time edges joining them (vertex x edge
 *               cells), the field as colour on each copy, and the phase's level surfaces through the block (L-DR03 on the prisms: `prismLevels.ts`);
 *               a plane marks the clock's instant
 *   KYMOGRAPH   the field restricted to a geodesic path (the session's restrict_to_path: L-DR01, L-M14) as position x time, with the speed it measures (L-ME21)
 *   SEED MAP    coherence and lag of every vertex with a seed vertex (the session's seed_row, L-P04), from the segment's samples as draws
 *   TRACES      the field at a few points of the path as time series at a stated paper speed (the axis' placement, `axisPlacement.ts`), with the cursor
 * Every computation is the session's (the page's own core module, or values the native session read); the page lays out and draws.
 * Singularity worldlines are not drawn: no detector of phase singularities on a surface exists in the core (the vortex cores are a flow pipeline over a
 * run's cross-spectra, not a per-instant detector).
 */
import type { ChartSession } from '../../src/ChartSession'
import { createFigure, type Figure } from '../../src/Figure'
import type { Axes } from '../../src/Axes'
import type { Field, Manifold } from '../../src/objects/core'
import { drawKymograph, type Kymograph } from '../../src/spacetime/kymograph'
import { drawSeedMap, type SeedMap } from '../../src/spacetime/seedMap'
import { prismLevelSurface } from '../../src/spacetime/prismLevels'
import type { PathLines } from '../../src/PathLines'
import { attachOrbit } from '../../src/index'

/* eslint-disable @typescript-eslint/no-explicit-any */
type Nxr = any

export interface SpaceTimeInput {
  /** the surface (positions in its own unit) */
  surface: Manifold
  /** the segment: complex values [samples x vertices] (the vertex fastest), interleaved (re, im); the real part is the field drawn */
  values: Float32Array
  samples: number
  /** seconds a sample, and the segment's start (s) */
  step: number
  start: number
  /** what the values are, said on the page (e.g. "synthetic travelling wave, 10 Hz") */
  label: string
  /** the positions' unit (e.g. mm) */
  unit: string
}

export interface SpaceTimeOptions {
  /** the patch's centre vertex and its geodesic radius (the positions' unit) */
  centre: number
  radius: number
  /** the heat method's options for the patch's distance (L-ME13): stated, none defaulted in the core */
  heat: { time_coefficient: number; boundary: string; mass: string }
  /** the chart's mesh (intrinsic or embedded) */
  chartMesh: 'intrinsic' | 'embedded'
  /** the path's ends (vertices) and its spacing (the positions' unit) */
  pathFrom: number
  pathTo: number
  pathSpacing: number
  /** copies of the patch drawn up the block, and the time samples the level surfaces are read at (a stride) */
  copies: number
  levelStride: number
  /** the phase levels drawn (radians) */
  levels: number[]
  /** the block's height per second of the segment (the positions' unit a second) */
  extrusion: number
  /** the frequency the seed map's lag is read at (Hz) */
  frequency: number
  /** the clock's rate (s of segment a s of wall time) and the traces' paper speed (mm of screen a s) */
  rate: number
  paperSpeed: number
  /** points of the path drawn as traces */
  traces: number
}

export interface SpaceTimePanels { cortex: HTMLElement; prism: HTMLElement; kymograph: HTMLElement; coherence: HTMLElement; lag: HTMLElement; traces: HTMLElement }

const realPart = (z: Float32Array) => { const out = new Float32Array(z.length / 2); for (let k = 0; k < out.length; k++) out[k] = z[2 * k]!; return out }
const largest = (x: ArrayLike<number>) => { let m = 0; for (let k = 0; k < x.length; k++) m = Math.max(m, Math.abs(x[k]!)); return m || 1 }

export class SpaceTimeView {
  figures: Figure[] = []
  kymograph: Kymograph | null = null
  seedMap: SeedMap | null = null
  /** what the session made, by role (a check reads it) */
  made: Record<string, any> = {}
  patch: { members: Int32Array; chart: Float32Array; triangles: Uint32Array } | null = null
  levelTriangles = 0
  #cursorPlane: PathLines | null = null
  #cursorTrace: PathLines | null = null
  #traceSpan: [number, number] = [0, 1]
  #frame = 0

  private constructor(readonly nxr: Nxr, readonly chart: ChartSession, readonly session: any, readonly input: SpaceTimeInput, readonly options: SpaceTimeOptions,
    readonly line: Manifold, readonly field: Field) {}

  static async build(nxr: Nxr, chart: ChartSession, panels: SpaceTimePanels, input: SpaceTimeInput, options: SpaceTimeOptions): Promise<SpaceTimeView> {
    const session = new nxr.Session()
    const line = nxr.Manifold.line(input.samples, input.step, 's', input.start, 'segment time', 'time') as Manifold
    const n = (input.surface.properties() as any).n_vertices as number
    if (input.values.length !== 2 * n * input.samples) throw new Error(`the segment holds ${input.values.length / 2} values, the surface x time ${n * input.samples}`)
    const product = nxr.product(input.surface, line)
    const field = session.put_made(nxr.Field.made(product, { data: input.values, shape: [n * input.samples], dtype: 'complex64' }, input.label, 'complex', '')) as Field
    session.put_made(input.surface); session.put_made(line)
    const view = new SpaceTimeView(nxr, chart, session, input, options, line, field)
    await view.#draw(panels)
    return view
  }

  /** the surface's own length unit, when it states one (else the radius is in its coordinates' unit, which the page stated as `input.unit`) */
  #statedUnit(): string {
    const p = this.input.surface.properties() as any
    return String(p.coordinate_system?.unit ?? p.unit ?? '')
  }

  get vertices(): number { return (this.input.surface.properties() as any).n_vertices as number }

  #applied(name: string, args: Record<string, unknown>): any {
    const done = this.session.apply(this.session.propose(name, args))
    if (done.result !== 'applied') throw new Error(`${name}: ${done.reason ?? done.result}`)
    return done.arguments.made ?? { selection: done.arguments.id }   // a selection is made under the id it was given
  }

  async #figure(container: HTMLElement, threeD: boolean): Promise<Axes> {
    const figure = await createFigure({ container, session: this.chart, backgroundColor: 0xffffff })
    this.figures.push(figure)
    const axes = figure.axes(threeD ? { projection: '3d', upAxis: 'z' } : {}) as Axes
    if (threeD) attachOrbit(axes as any, container)
    return axes
  }

  async #draw(p: SpaceTimePanels): Promise<void> {
    const o = this.options, input = this.input, n = this.vertices, T = input.samples
    const positions = Float32Array.from(this.input.surface.array('positions') as ArrayLike<number>)
    const faces = Int32Array.from(this.input.surface.array('faces') as ArrayLike<number>)
    const real = realPart(input.values), clim: [number, number] = [-largest(real), largest(real)]

    // THE CLOCK: the shared clock steps through the samples; its rate is the segment's seconds a second of wall time
    const clock = this.chart.clock
    clock.setCellCount(T)
    clock.fps = o.rate / input.step

    // CORTEX at each instant (the clock's frame picks the sample)
    const cortex = await this.#figure(p.cortex, true)
    cortex.surface(positions, faces, { scalar: real, clim, upAxis: 'z' } as any)
    cortex.colormap = 'RdBu_r'
    cortex.title = `${input.label.split(':')[0]}: the field at the clock's instant; orange: the patch and the path`

    // PRISM: the patch (distance selection), its chart (log map), the stacked copies, the time edges, the level surfaces
    const selected = this.#applied('make_selection', { manifold: (this.input.surface as any).id, name: 'patch', distance: { ...o.heat, centre: o.centre, radius: o.radius, ...(this.#statedUnit() ? { unit: input.unit } : {}) } })
    const selection = this.session.object(selected.selection)
    if (!selection) throw new Error('make_selection: the patch is not in the session')
    const members = Int32Array.from(Array.from(selection.array(selection.array_names()[0]) as ArrayLike<number | bigint>, Number))
    const chartMade = this.#applied('log_map', { surface: (this.input.surface as any).id, centre: o.centre, mesh: o.chartMesh })
    const uvAll = Float32Array.from(this.session.object(chartMade.chart).array('values') as ArrayLike<number>)
    this.made = { selection: selected, chart: chartMade }
    const local = new Int32Array(n).fill(-1)
    members.forEach((v, k) => { local[v] = k })
    const chart2d = new Float32Array(members.length * 2)
    members.forEach((v, k) => { chart2d[2 * k] = uvAll[2 * v]!; chart2d[2 * k + 1] = uvAll[2 * v + 1]! })
    const tri: number[] = []
    for (let f = 0; f < faces.length; f += 3) {   // drawing: the faces whose three vertices the patch holds
      const a = local[faces[f]!]!, b = local[faces[f + 1]!]!, c = local[faces[f + 2]!]!
      if (a >= 0 && b >= 0 && c >= 0) tri.push(a, b, c)
    }
    const triangles = Uint32Array.from(tri)
    this.patch = { members, chart: chart2d, triangles }
    const prism = await this.#figure(p.prism, true)
    prism.colormap = 'RdBu_r'
    const height = (sample: number) => sample * input.step * o.extrusion
    const copies = Array.from({ length: o.copies }, (_, k) => Math.round(k * (T - 1) / Math.max(o.copies - 1, 1)))
    for (const s of copies) {
      const placed = new Float32Array(members.length * 3), scalar = new Float32Array(members.length)
      members.forEach((v, k) => { placed[3 * k] = chart2d[2 * k]!; placed[3 * k + 1] = chart2d[2 * k + 1]!; placed[3 * k + 2] = height(s); scalar[k] = real[s * n + v]! })
      prism.surface(placed, Int32Array.from(triangles), { scalar, clim, timepoint: 0, opacity: 0.92, doubleSided: true, upAxis: 'z', shading: 'unlit' } as any)
    }
    // drawing: the patch's boundary edges (an edge of one triangle only); the time edges are drawn at the boundary's vertices (every one is a cell; drawing all
    // of a thousand hides the block) and at the centre
    const uses = new Map<string, number>()
    for (let k = 0; k < triangles.length; k += 3) for (const [a, b] of [[0, 1], [1, 2], [2, 0]]) {
      const x = triangles[k + a!]!, y = triangles[k + b!]!, key = x < y ? `${x},${y}` : `${y},${x}`
      uses.set(key, (uses.get(key) ?? 0) + 1)
    }
    const boundary = [...uses].filter(([, c]) => c === 1).map(([key]) => key.split(',').map(Number) as [number, number])
    const rim = new Set(boundary.flat())
    rim.add(local[o.centre]!)
    const timeEdges = [...rim].map((k) => Float32Array.from(copies.flatMap((s) => [chart2d[2 * k]!, chart2d[2 * k + 1]!, height(s)])))
    prism.pathLines(timeEdges, { color: '#6e6e6e', width: 1 } as any)
    cortex.pathLines(boundary.map(([a, b]) => Float32Array.from([...positions.subarray(3 * members[a]!, 3 * members[a]! + 3), ...positions.subarray(3 * members[b]!, 3 * members[b]! + 3)])),
      { color: '#e8a400', width: 2 } as any)
    const strided = Array.from({ length: Math.floor((T - 1) / o.levelStride) + 1 }, (_, k) => k * o.levelStride)
    const patchValues = new Float32Array(strided.length * members.length * 2)
    strided.forEach((s, j) => members.forEach((v, k) => {
      patchValues[2 * (j * members.length + k)] = input.values[2 * (s * n + v)]!
      patchValues[2 * (j * members.length + k) + 1] = input.values[2 * (s * n + v) + 1]!
    }))
    const levelColours = ['#111111', '#7a7a7a', '#b0b0b0', '#d0d0d0']
    this.levelTriangles = 0
    o.levels.forEach((level, j) => {
      const surface = prismLevelSurface({ chart: chart2d, triangles, heights: Float32Array.from(strided, height), values: patchValues }, level)
      this.levelTriangles += surface.faces.length / 3
      if (surface.faces.length) prism.surface(surface.positions, Int32Array.from(surface.faces), { color: levelColours[j % levelColours.length], opacity: 0.45, doubleSided: true, upAxis: 'z' } as any)
    })
    const ring = Array.from({ length: 65 }, (_, k) => [o.radius * Math.cos((2 * Math.PI * k) / 64), o.radius * Math.sin((2 * Math.PI * k) / 64)])
    this.#cursorPlane = prism.pathLines([Float32Array.from(ring.flatMap(([u, v]) => [u!, v!, 0]))], { color: '#e8a400', width: 2 } as any)
    prism.title = `patch r = ${o.radius} ${input.unit} in its chart; up: time (${o.extrusion} ${input.unit} a second)`

    // KYMOGRAPH along a geodesic path, with the speed the session measured
    const along = this.#applied('restrict_to_path', { field: (this.field as any).id, from: o.pathFrom, to: o.pathTo, spacing: o.pathSpacing, part: 'real' })
    this.made.path = along
    const object = (id: string) => this.session.object(id)
    const kymo = await this.#figure(p.kymograph, false)
    kymo.colormap = 'RdBu_r'
    this.kymograph = drawKymograph(kymo, { restricted: object(along.restricted), arclength: object(along.arclength), line: this.line, speed: object(along.speed) })
    const pathPoints = Float32Array.from(object(along.path).array('positions') as ArrayLike<number>)
    cortex.pathLines([pathPoints], { color: '#e8a400', width: 3 } as any)

    // SEED MAP: the segment's samples as draws [vertices x samples]
    const draws = new Float32Array(2 * n * T)
    for (let t = 0; t < T; t++) for (let v = 0; v < n; v++) { draws[2 * (v * T + t)] = input.values[2 * (t * n + v)]!; draws[2 * (v * T + t) + 1] = input.values[2 * (t * n + v) + 1]! }
    const drawsField = this.session.put_made(this.nxr.Field.made(this.input.surface, { data: draws, shape: [n, T], dtype: 'complex64' }, 'segment samples as draws', 'complex', ''))
    const seed = this.#applied('seed_row', { draws: drawsField.id, seed: o.centre, frequency: o.frequency })
    this.made.seed = seed
    const [coherence, lag] = await Promise.all([this.#figure(p.coherence, true), this.#figure(p.lag, true)])
    this.seedMap = drawSeedMap({ coherence, lag }, { surface: this.input.surface, seed: o.centre, coherence: object(seed.coherence), lag: object(seed.lag) })

    // TRACES at points of the path, at the stated paper speed; a cursor line follows the clock
    const restricted = Float32Array.from(object(along.restricted).array('values') as ArrayLike<number>)
    const nPath = restricted.length / T, picks = Array.from({ length: o.traces }, (_, k) => Math.round(k * (nPath - 1) / Math.max(o.traces - 1, 1)))
    const series = new Float32Array(o.traces * T), spacing = 2 * largest(restricted)
    picks.forEach((point, c) => { for (let t = 0; t < T; t++) series[c * T + t] = restricted[t * nPath + point]! })
    const traces = await this.#figure(p.traces, false)
    traces.placement = { x: { scale: o.paperSpeed, unit: 'mm/s' } }
    traces.traces(series, o.traces, T, { xExtent: [input.start, input.start + (T - 1) * input.step], yExtent: [-spacing, spacing * o.traces], channelSpacing: spacing, timepoint: 0, color: '#222222' } as any)
    traces.title = `${o.traces} points along the path; paper speed ${o.paperSpeed} mm/s`
    this.#traceSpan = [-spacing, spacing * o.traces]
    this.#cursorTrace = traces.pathLines([Float32Array.from([input.start, -spacing, 0, input.start, spacing * o.traces, 0])], { color: '#e8a400', width: 1.5 } as any)

    this.chart.start()
    const tick = () => { this.#moveCursor(); this.#frame = requestAnimationFrame(tick) }
    this.#frame = requestAnimationFrame(tick)
  }

  /** the clock's instant: the sample index and the time (s) */
  cursor(): { sample: number; seconds: number } {
    const sample = Math.min(this.input.samples - 1, Math.max(0, Math.floor(this.chart.clock.position)))
    return { sample, seconds: this.input.start + sample * this.input.step }
  }

  #moveCursor(): void {
    const { sample, seconds } = this.cursor(), o = this.options
    const z = sample * this.input.step * o.extrusion
    const ring = Array.from({ length: 65 }, (_, k) => [o.radius * Math.cos((2 * Math.PI * k) / 64), o.radius * Math.sin((2 * Math.PI * k) / 64), z]).flat()
    this.#cursorPlane?.set([Float32Array.from(ring)])
    const [low, high] = this.#traceSpan
    this.#cursorTrace?.set([Float32Array.from([seconds, low, 0, seconds, high, 0])])
  }

  setRate(rate: number): void { this.options.rate = rate; this.chart.clock.fps = rate / this.input.step }

  dispose(): void {
    cancelAnimationFrame(this.#frame)
    for (const f of this.figures) f.dispose()
    this.figures = []
  }
}

const MM_PER: Record<string, number> = { mm: 1, cm: 10, m: 1000, um: 0.001 }

/** the page's stated choices for a surface (none is the core's): distances given in mm and carried into the positions' unit. The patch's centre is the
 *  vertex highest along z; the path runs from it towards `direction` for 1.6 radii; the heat method's options are those of the core's own tests. */
export function optionsFor(positions: ArrayLike<number>, unit: string, direction: [number, number, number], duration: number): SpaceTimeOptions {
  const per = MM_PER[unit]
  if (per === undefined) throw new Error(`the positions' unit '${unit}' is not a length the page knows (mm, cm, m, um)`)
  const mm = (x: number) => x / per
  let centre = 0
  for (let v = 1; v < positions.length / 3; v++) if (positions[3 * v + 2]! > positions[3 * centre + 2]!) centre = v
  const radius = mm(12)
  const at = [0, 1, 2].map((r) => positions[3 * centre + r]! + 1.6 * radius * direction[r]!) as [number, number, number]
  let pathTo = 0, best = Infinity
  for (let v = 0; v < positions.length / 3; v++) {
    const d = (positions[3 * v]! - at[0]) ** 2 + (positions[3 * v + 1]! - at[1]) ** 2 + (positions[3 * v + 2]! - at[2]) ** 2
    if (d < best) { best = d; pathTo = v }
  }
  return {
    centre, radius, heat: { time_coefficient: 1, boundary: 'neumann', mass: 'lumped' }, chartMesh: 'intrinsic',
    pathFrom: centre, pathTo, pathSpacing: mm(1), copies: 4, levelStride: 1, levels: [0], extrusion: (2 * radius) / duration,
    frequency: 10, rate: 0.05, paperSpeed: 200, traces: 6,
  }
}
