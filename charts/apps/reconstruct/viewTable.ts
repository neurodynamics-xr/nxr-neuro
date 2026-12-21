/**
 * THE ASSOCIATION TABLE: which view opens an object, chosen from its attributes as a file's format chooses its program. One row a view: the attributes it
 * accepts (class; a manifold's kind and arrays; a field's manifold, value type and array shape) and how it opens. The first row that accepts an object is
 * its default; every other row that accepts it is offered under "open with". A row is added only when its view exists.
 *
 * The table knows the four classes only, never what holds them (a container is any package of objects).
 *
 * Every view opens in windows of its own (`windows.ts`) and shares the one chart session (its clock, its renderer), so views stay linked without wiring
 * between them. A named set of views (anatomy, space-time) is a tool, not a page.
 */
import type { ChartSession } from '../../src/ChartSession'
import { createFigure } from '../../src/Figure'
import { attachOrbit } from '../../src/index'
import type { Axes } from '../../src/Axes'
import type { Described, NativeSession, ContainerObjects, ObjectSource } from './nativeSession'
import type { RuntimeSource } from './runtime'
import { planePlacement } from '../../src/placement/planePlacement'
import { iconOf, glyphOf } from './icons'
import type { AppWindow, WindowArea } from './windows'
import { ReconstructApp } from './app'
import { SpaceTimeView, optionsFor } from './spacetime'
import { syntheticWave } from './syntheticSegment'

/* eslint-disable @typescript-eslint/no-explicit-any */
export interface AppContext {
  nxr: any
  chart: ChartSession
  /** the native session (null when the app runs without one) */
  native: NativeSession | null
  /** where the opened container's objects and arrays come from (the native session or the runtime container) */
  source: ObjectSource
  runtime: RuntimeSource
  /** the opened container (a package of the dataset): its objects, from their rows */
  container: string
  objects: ContainerObjects
  area: WindowArea
  moduleUrl: string
  /** the positions' length unit the user stated for surfaces that state none ('' when not stated) */
  statedUnit(): string
  say(text: string): void
}

export interface ViewRow {
  /** the view's name, shown under "open with" */
  view: string
  /** the tool (a named set of views) it belongs to */
  tool: string
  accepts(object: Described, context: AppContext): boolean
  open(object: Described, context: AppContext): Promise<void>
}

// ── attributes ─────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────
const kind = (o: Described | undefined) => String(o?.properties.kind ?? '')
const hasArrays = (o: Described, ...names: string[]) => names.every((n) => o.arrays.some((a) => a.name === n))
const manifoldOf = (f: Described, c: AppContext) => c.objects.manifolds.find((m) => m.id === f.manifold)
const isSurface = (m: Described | undefined): m is Described => !!m && m.class === 'manifold' && kind(m) === 'surface' && hasArrays(m, 'positions', 'faces')
const isVolume = (m: Described | undefined): m is Described => !!m && m.class === 'manifold' && kind(m) === 'volume' && Array.isArray(m.properties.shape)
const scalarsOn = (f: Described, n: number) => {
  const a = f.arrays.find((x) => x.name === 'values')
  return !!a && a.shape.reduce((x, y) => x * y, 1) === n && ['scalar', 'integer', ''].includes(String(f.properties.value_type ?? ''))
}

// ── shared pieces of the views ─────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────
async function figureIn(window: AppWindow, c: AppContext, threeD: boolean, background = 0xffffff): Promise<Axes> {
  const figure = await createFigure({ container: window.body, session: c.chart, backgroundColor: background })
  window.onClose(() => figure.dispose())
  const axes = figure.axes(threeD ? { projection: '3d', upAxis: 'z' } : {}) as Axes
  if (threeD) attachOrbit(axes as any, window.body)
  c.chart.start()
  return axes
}

/** a stored surface made in the page's session from its arrays (read once, by the native session) */
async function surfaceOf(m: Described, c: AppContext): Promise<{ surface: any; positions: Float64Array; faces: Int32Array; unit: string }> {
  await c.source.open(c.container)
  const [p, f] = await Promise.all([c.source.array(m.id, 'positions'), c.source.array(m.id, 'faces')])
  const positions = Float64Array.from(p.values as Float64Array), faces = Int32Array.from(f.values as Int32Array)
  const unit = String(m.properties.coordinate_system?.unit ?? m.properties.unit ?? '') || c.statedUnit()
  const surface = c.nxr.Manifold.surface({ data: positions, shape: [positions.length / 3, 3] }, { data: faces, shape: [faces.length / 3, 3] }, m.name)
  return { surface, positions, faces, unit }
}

/** the slices view of a field on a lattice volume, with the reconstruction as its action (anatomy) */
async function openSlices(field: Described, c: AppContext): Promise<void> {
  const window = c.area.open(`${field.name}: slices and 3-D`, { span: 2, height: 720 })
  window.body.classList.add('quad')
  const panels = [0, 1, 2, 3].map(() => { const d = document.createElement('div'); window.body.appendChild(d); return d })
  const app = await ReconstructApp.create(c.nxr, c.chart, { slices: [panels[0]!, panels[1]!, panels[2]!], view3d: panels[3]! }, c.moduleUrl,
    new Worker(new URL('../../src/views/sessionWorker.ts', import.meta.url), { type: 'module' }))
  window.onClose(() => app.close())
  // the reconstruction runs on a subject's package (its start surfaces, its model): a folder of object files holds none, so the slices stand alone
  const fromFiles = !!c.native && c.container.startsWith('files: ')
  if (!fromFiles) window.controls.innerHTML = `<label>reconstruct with <select><option value="network">the released network, then the fit (native)</option>
    <option value="fit">the fit from start surfaces (native)</option><option value="standin">the stand-in (in the page)</option></select></label>
    <label>the network's engine <select class="engine"><option value="native">native (the core's C++ engine)</option><option value="page">page (the TSL engine, WebGPU)</option></select></label>
    <button>Reconstruct</button> <span class="steps"></span>`
  const pipeline = window.controls.querySelector('select'), run = window.controls.querySelector('button'), steps = window.controls.querySelector('.steps')
  const engine = window.controls.querySelector<HTMLSelectElement>('select.engine')
  app.options = { image: field.name }
  if (c.source === c.runtime) await app.openMade(c.runtime.instance(field.manifold!), c.runtime.instance(field.id))
  else await app.openFromNative(c.native!, c.container, field.name)
  attachOrbit(app.figures[3]!.axesList[0] as any, panels[3]!)
  panels.slice(0, 3).forEach((el, a) => el.addEventListener('click', (e) => {
    const p = app.viewer!.pointAt(a, el, e.clientX, e.clientY)
    if (p) app.viewer!.moveTo(app.viewer!.toVoxel(p))
  }))
  if (!pipeline || !run || !steps) return
  app.onProgress((progress) => {
    steps.innerHTML = progress.map((p) => `<span class="${p.state}">${p.name} [${p.engine}] ${p.state}${p.ms != null ? ` ${(p.ms / 1000).toFixed(1)} s` : ''}${p.error ? ': ' + p.error : ''}</span>`).join(' · ')
  })
  run.onclick = async () => {
    run.disabled = true
    app.pipeline = pipeline.value
    app.options = { ...app.options, engine: engine?.value === 'page' ? 'page' : 'native' }   // where the network runs (the native one by default)
    try { await app.run(); c.say(app.pipeline === 'standin' ? 'reconstructed in the page (not stored)' : 'reconstructed: the pipeline stored its outputs in the package') }
    catch (e) { c.say(String(e)) }
    run.disabled = false
  }
}

// ── the table ──────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────
/** a card of an object's attributes: a table of the attributes that say what it is (no array read) */
function card(o: Described, keys: string[], c: AppContext): string {
  const p = o.properties
  const rows = keys.filter((k) => p[k] != null && p[k] !== '').map((k) => `<tr><th>${k.replace(/_/g, ' ')}</th><td>${typeof p[k] === 'object' ? (p[k].name ?? JSON.stringify(p[k])) : p[k]}</td></tr>`)
  const where = o.file ? `<tr><th>file</th><td>${o.file}${o.embedded ? ' (embedded)' : ''}</td></tr>` : ''
  const missing = o.missing ? `<tr><th>cannot open</th><td class="failed">${o.missing}</td></tr>` : ''
  const arrays = o.arrays.map((a) => `${a.name} [${a.shape.join(' x ')}] ${a.dtype}`).join('<br>')
  return `<div class="card"><div class="card-title">${iconOf(o, c.objects.manifolds)} ${o.class}: ${o.name}</div><table>${where}${missing}${rows.join('')}` +
    (arrays ? `<tr><th>arrays</th><td>${arrays}</td></tr>` : '<tr><th>arrays</th><td>none stored</td></tr>') + '</table></div>'
}

/** a surface: the 3-D canvas, its attribute card, and the fields on it as layers that colour it (one at a time) */
async function openSurface(m: Described, c: AppContext, layer?: Described): Promise<void> {
  const { positions, faces } = await surfaceOf(m, c)
  const window = c.area.open(`${m.name}: surface`, { span: 2, height: 520 })
  window.body.classList.add('with-card')
  const canvas = document.createElement('div'), side = document.createElement('div')
  canvas.className = 'canvas'; side.className = 'side'
  window.body.append(canvas, side)
  const figure = await createFigure({ container: canvas, session: c.chart, backgroundColor: 0xffffff })
  window.onClose(() => figure.dispose())
  const axes = figure.axes({ projection: '3d', upAxis: 'z' }) as Axes
  attachOrbit(axes as any, canvas)
  axes.colormap = 'cividis'   // the whole range, never clipped
  c.chart.start()
  const p32 = Float32Array.from(positions)
  let drawn = axes.surface(p32, faces, { color: '#c8c8c8', upAxis: 'z' } as any)
  const n = Number(m.properties.n_vertices)
  const layers = c.objects.fields.filter((f) => f.manifold === m.id && scalarsOn(f, n))
  side.innerHTML = card(m, ['kind', 'n_vertices', 'n_edges', 'n_faces', 'n_components', 'closed', 'orientable', 'topology_kind', 'coordinate_system', 'unit'], c) +
    `<div class="card-title">layers: fields on it (${layers.length})</div>` +
    `<label class="layer"><input type="radio" name="${m.id}" value="" checked> none</label>` +
    layers.map((f) => `<label class="layer"><input type="radio" name="${m.id}" value="${f.id}"> ${iconOf(f, c.objects.manifolds)} ${f.name}${f.properties.unit ? ` (${f.properties.unit})` : ''}</label>`).join('') +
    '<div class="range"></div>'
  const range = side.querySelector('.range')!
  const colour = async (f: Described | undefined) => {
    axes.removeDrawable(drawn as any)
    if (!f) { drawn = axes.surface(p32, faces, { color: '#c8c8c8', upAxis: 'z' } as any); range.textContent = ''; return }
    const scalar = Float32Array.from((await c.source.array(f.id, 'values')).values as ArrayLike<number>)
    let lo = Infinity, hi = -Infinity
    for (const v of scalar) if (Number.isFinite(v)) { lo = Math.min(lo, v); hi = Math.max(hi, v) }
    drawn = axes.surface(p32, faces, { scalar, clim: [lo, hi], upAxis: 'z' } as any)
    range.textContent = `${f.name}: ${lo.toPrecision(3)} to ${hi.toPrecision(3)}${f.properties.unit ? ' ' + f.properties.unit : ''} (cividis, the whole range)`
  }
  side.querySelectorAll('input').forEach((input) => input.addEventListener('change', () => colour(layers.find((f) => f.id === input.value)).catch((e) => c.say(String(e)))))
  if (layer) { (side.querySelector(`input[value="${layer.id}"]`) as HTMLInputElement).checked = true; await colour(layer) }
}

/** a summary drawn beside an operator's card: its eigenvalue spectrum when it holds one (a line of values; nothing else is drawn for operators) */
async function spectrumOf(o: Described, c: AppContext): Promise<string> {
  const a = o.arrays.find((x) => /eigenvalue/.test(x.name))
  if (!a) return '<div class="note">no summary drawn: it holds no eigenvalues</div>'
  const values = Array.from((await c.source.array(o.id, a.name)).values as ArrayLike<number>, Number)
  const lo = Math.min(...values), hi = Math.max(...values), w = 260, h = 90
  const path = values.map((v, k) => `${k ? 'L' : 'M'}${(k / Math.max(1, values.length - 1)) * w},${h - ((v - lo) / (hi - lo || 1)) * h}`).join(' ')
  return `<div class="card-title">eigenvalue spectrum (${values.length}; ${lo.toPrecision(3)} to ${hi.toPrecision(3)})</div><svg width="${w}" height="${h + 4}"><path d="${path}" fill="none" stroke="#335"/></svg>`
}

// ── the table ──────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────
export const VIEW_TABLE: ViewRow[] = [
  {
    view: 'surface (3-D, its card, its fields as layers)', tool: 'geometry',
    accepts: (o) => isSurface(o),
    open: (o, c) => openSurface(o, c),
  },
  {
    view: 'surface coloured by it (a layer of its surface)', tool: 'geometry',
    accepts: (o, c) => { const m = manifoldOf(o, c); return o.class === 'field' && isSurface(m) && scalarsOn(o, Number(m.properties.n_vertices)) },
    open: (o, c) => openSurface(manifoldOf(o, c)!, c, o),
  },
  {
    view: 'slices and 3-D, with the reconstruction', tool: 'anatomy',
    accepts: (o, c) => o.class === 'field' && isVolume(manifoldOf(o, c)) && hasArrays(o, 'values'),
    open: (o, c) => openSlices(o, c),
  },
  {
    view: 'slices of a field on it', tool: 'anatomy',
    accepts: (o, c) => isVolume(o) && c.objects.fields.some((f) => f.manifold === o.id && hasArrays(f, 'values')),
    async open(o, c) {
      // a lattice holds no values of its own: the field drawn on it is the first stored one, named in the window's title (another is opened from the tree)
      const field = c.objects.fields.find((f) => f.manifold === o.id && hasArrays(f, 'values'))!
      await openSlices(field, c)
    },
  },
  {
    view: 'trace (a field on a line)', tool: 'time series',
    accepts: (o, c) => { const m = manifoldOf(o, c); return o.class === 'field' && glyphOf(m, c.objects.manifolds) === 'line' && scalarsOn(o, Number(m!.properties.n_vertices)) },
    async open(o, c) {
      const m = manifoldOf(o, c)!, p = m.properties
      const values = Float32Array.from((await c.source.array(o.id, 'values')).values as ArrayLike<number>)
      const n = values.length, t0 = Number(p.origin ?? 0), dt = Number(p.spacing ?? 1)
      let peak = 0
      for (const x of values) peak = Math.max(peak, Math.abs(x))
      const window = c.area.open(`${o.name} on ${m.name}`, { span: 2, height: 280 })
      const axes = await figureIn(window, c, false)
      axes.traces(values, 1, n, { xExtent: [t0, t0 + (n - 1) * dt], yExtent: [-(peak || 1), peak || 1], channelSpacing: 0, color: '#222222' } as any)
      axes.title = `${o.name}: ${n} samples, ${dt} ${p.unit ?? ''} apart`
    },
  },
  {
    view: 'image (a field on a product of two lines, the first factor across)', tool: 'time series',
    accepts: (o, c) => o.class === 'field' && glyphOf(manifoldOf(o, c), c.objects.manifolds) === 'image grid' && hasArrays(o, 'values'),
    async open(o, c) {
      const m = manifoldOf(o, c)!, factors = (m.properties.factors as string[]).map((id) => c.objects.manifolds.find((x) => x.id === id)!)
      const [a, b] = factors.map((f) => ({ n: Number(f.properties.n_vertices), t0: Number(f.properties.origin ?? 0), dt: Number(f.properties.spacing ?? 1), name: f.name }))
      const values = Float32Array.from((await c.source.array(o.id, 'values')).values as ArrayLike<number>)
      let peak = 0
      for (const x of values) peak = Math.max(peak, Math.abs(x))
      const window = c.area.open(`${o.name} on ${m.name}`)
      const axes = await figureIn(window, c, false)
      axes.colormap = 'RdBu_r'
      axes.image(values, planePlacement({ columns: a!.n, rows: b!.n, origin: [a!.t0, b!.t0, 0], columnStep: [a!.dt, 0, 0], rowStep: [0, b!.dt, 0] }), { clim: [-(peak || 1), peak || 1] } as any)
      axes.xlim = [a!.t0, a!.t0 + (a!.n - 1) * a!.dt]; axes.ylim = [b!.t0, b!.t0 + (b!.n - 1) * b!.dt]
      axes.xAxis.label = a!.name; axes.yAxis.label = b!.name
      axes.title = `${o.name} (symmetric range ${peak.toPrecision(3)})`
    },
  },
  {
    view: 'its members on its surface', tool: 'geometry',
    accepts: (o, c) => o.class === 'selection' && isSurface(manifoldOf(o, c)) && o.arrays.length > 0,
    async open(o, c) {
      const m = manifoldOf(o, c)!
      const [{ positions, faces }, members] = await Promise.all([surfaceOf(m, c), c.source.array(o.id, o.arrays[0]!.name)])
      const n = Number(m.properties.n_vertices), scalar = new Float32Array(n)
      for (const k of Array.from(members.values as ArrayLike<number | bigint>, Number)) scalar[k] = 1
      const window = c.area.open(`${o.name}: its members on ${m.name}`)
      const axes = await figureIn(window, c, true)
      axes.colormap = 'cividis'
      axes.surface(Float32Array.from(positions), faces, { scalar, clim: [0, 1], upAxis: 'z' } as any)
      axes.title = `${members.values.length} of ${n} vertices (yellow)`
    },
  },
  {
    view: 'card (from, to, kind, family; its spectrum)', tool: 'operators',
    accepts: (o) => o.class === 'operator',
    async open(o, c) {
      const window = c.area.open(`${o.name}: operator`, { height: 300 })
      const name = (id: unknown) => c.objects.manifolds.find((m) => m.id === id)?.name ?? (id ? String(id) : '')
      const from = name(o.from_manifold ?? o.properties.from_manifold_id), to = name(o.to_manifold ?? o.properties.to_manifold_id)
      window.body.style.overflow = 'auto'
      window.body.innerHTML = card({ ...o, properties: { from, to, ...o.properties } }, ['from', 'to', 'kind', 'description', 'method', 'layout', 'from_value_type', 'to_value_type', 'n_rows', 'n_cols', 'nnz', 'data_type'], c) +
        await spectrumOf(o, c)
    },
  },
  {
    view: 'space-time: a synthetic segment (cortex, prism patch, kymograph, seed map, traces)', tool: 'space-time',
    accepts: (o) => isSurface(o),
    async open(o, c) {
      const { surface, positions, unit } = await surfaceOf(o, c)
      const mmPer: Record<string, number> = { mm: 1, cm: 10, m: 1000 }
      const per = mmPer[unit]
      if (per === undefined) throw new Error(`${o.name} states no length unit: state the positions' unit in the side panel`)
      // the segment's stated choices: a plane wave of 10 Hz at 300 mm/s along x, 0.25 s sampled at 400 Hz (no readable recording lies on this surface)
      const wave = { frequency: 10, speedMm: 300, direction: [1, 0, 0] as [number, number, number], step: 1 / 400, samples: 100 }
      const values = syntheticWave(positions, { frequency: wave.frequency, speed: wave.speedMm / per, direction: wave.direction, step: wave.step, samples: wave.samples })
      const label = `SYNTHETIC: a plane wave of ${wave.frequency} Hz at ${wave.speedMm} mm/s along x`
      const options = optionsFor(positions, unit, wave.direction, wave.samples * wave.step)
      const names = { cortex: 'the field at the clock\'s instant', prism: 'prism complex: patch x time', kymograph: 'kymograph along the path',
        coherence: 'seed map: coherence', lag: 'seed map: lag', traces: 'traces along the path' } as const
      const windows = Object.fromEntries(Object.entries(names).map(([k, t]) => [k, c.area.open(`${o.name}, ${label}: ${t}`, k === 'prism' ? { height: 620 } : k === 'traces' ? { span: 2 } : {})])) as Record<keyof typeof names, AppWindow>
      const view = await SpaceTimeView.build(c.nxr, c.chart, Object.fromEntries(Object.entries(windows).map(([k, w]) => [k, w.body])) as any,
        { surface, values, samples: wave.samples, step: wave.step, start: 0, label, unit }, options)
      // the set's views share one session and its figures: the last window closed disposes them
      let open = Object.keys(windows).length
      for (const w of Object.values(windows)) w.onClose(() => { if (--open === 0) view.dispose() })
      windows.prism.controls.textContent = `patch: ${view.patch!.members.length} vertices; level surface of the phase at 0 rad: ${view.levelTriangles} triangles. ` +
        'Phase-singularity worldlines are not drawn: no detector of them exists in the core.'
      c.chart.clock.play()
      ;(globalThis as any).spacetime = view
    },
  },
  {
    view: 'its spans on its line', tool: 'time series',
    accepts: (o, c) => o.class === 'selection' && glyphOf(manifoldOf(o, c), c.objects.manifolds) === 'line' && o.arrays.length > 0,
    async open(o, c) {
      const m = manifoldOf(o, c)!, p = m.properties
      const n = Number(p.n_vertices), t0 = Number(p.origin ?? 0), dt = Number(p.spacing ?? 1)
      const spans = Array.from((await c.source.array(o.id, o.arrays[0]!.name)).values as ArrayLike<number>, Number)
      const inside = new Float32Array(n)
      for (let k = 0; k + 1 < spans.length; k += 2) for (let j = 0; j < n; j++) { const t = t0 + j * dt; if (t >= spans[k]! && t < spans[k + 1]!) inside[j] = 1 }
      const window = c.area.open(`${o.name}: its spans on ${m.name}`, { span: 2, height: 220 })
      const axes = await figureIn(window, c, false)
      axes.traces(inside, 1, n, { xExtent: [t0, t0 + (n - 1) * dt], yExtent: [-0.1, 1.1], channelSpacing: 0, color: '#222222' } as any)
      axes.title = `${o.name}: 1 inside its ${spans.length / 2} span(s) on ${m.name} (${p.unit ?? 'no unit'})`
    },
  },
  {
    view: 'card (its attributes and arrays)', tool: 'any object',
    accepts: () => true,
    async open(o, c) {
      const window = c.area.open(`${o.name}: ${o.class}`, { height: 260 })
      window.body.style.overflow = 'auto'
      window.body.innerHTML = card(o, Object.keys(o.properties).filter((k) => !/_id$/.test(k)), c)
    },
  },
]

/** the views that accept an object: the default first. An object that cannot be opened (its file names an object that is missing) has its card only: it says why. */
export function viewsFor(object: Described, context: AppContext): ViewRow[] {
  if (object.missing) return VIEW_TABLE.filter((row) => row.tool === 'any object')
  return VIEW_TABLE.filter((row) => { try { return row.accepts(object, context) } catch { return false } })
}
