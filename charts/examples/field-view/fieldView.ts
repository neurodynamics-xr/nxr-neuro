/**
 * The page `field-view`: the field a current dipole in the cortex makes in and around the head, readable on its own; the tissues are optional
 * faint outlines for context.
 *
 * Everything drawn was made by the session's makes (the export script's steps: lattice_fill L-M35, lattice_conduction L-E09, lattice_biot_savart
 * L-M33, lattice_read_points L-M25, lattice_streamlines L-DR04) and is read here from the export's two files; the page computes nothing of the
 * physics. What the page does is presentation: colours from a range, the isosurface levels, arrowheads placed along the lines, the camera.
 *
 * The layers (each switches on and off):
 *   source             the current dipole: its position and moment
 *   current            lines of the total current density J (a 2-form on the lattice's dual faces), coloured by log10 |J|, arrowheads along J
 *   potential          isosurfaces of the electric potential (a 0-form on the lattice's points) at stated levels, on a diverging map
 *   potential planes   the same potential on three planes through the source, one across each axis
 *   magnetic           lines of the magnetic field B (a 2-form on the lattice's faces), coloured by log10 |B|, arrowheads along B
 *   eeg                the potential at each EEG electrode (average reference)
 *   meg                the flux each MEG channel reads (its coils' B . n summed by the channel weights)
 *   tissues            the cortex, the inner and outer skull, the scalp and the MEG helmet as faint grey outlines
 */
import { Axes, pointsPlacement, getColormapLibrary, colormapGradientCss } from '../../src/index'
import type { Drawable } from '../../src/Drawable'
import { SphereGeometry } from 'three/webgpu'

export interface Entry { offset: number; count: number; dtype: 'float32' | 'int32' }
export interface Scene {
  units: Record<string, string>
  lattice: { counts: number[]; origin: number[]; spacing: number }
  potential_volume: { counts: number[]; origin: number[]; spacing: number }
  choices: Record<string, any>
  shells: Record<string, { positions: Entry; faces: Entry }>
  electrodes: Entry
  channel_positions: Entry
  presets: any[]
  seconds: Record<string, number>
  peak_resident_MB: number
}

export const LAYERS = ['source', 'current', 'potential', 'potential planes', 'magnetic', 'eeg', 'meg', 'scalp', 'outer skull', 'inner skull', 'cortex', 'helmet'] as const
export type Layer = typeof LAYERS[number]
export const TISSUES: readonly Layer[] = ['scalp', 'outer skull', 'inner skull', 'cortex', 'helmet']
/** shown when the page opens: the source, the current, the potential's surfaces and the scalp's silhouette for context */
export const DEFAULT_SHOWN: readonly Layer[] = ['source', 'current', 'potential', 'scalp']
/** where a view's camera looks from: across the moment (the moment in the picture), along it (the magnetic loops round it face-on), or from outside
 *  the head straight at the source (the sensors' pattern) */
export type Camera = 'across' | 'along' | 'outside'
/** the page's views: each a set of layers and a camera, one click away (the first is the opening view) */
export const VIEWS: Record<string, { layers: readonly Layer[]; camera: Camera }> = {
  'current and potential': { layers: DEFAULT_SHOWN, camera: 'across' },
  'magnetic field': { layers: ['source', 'magnetic', 'scalp'], camera: 'along' },
  'sensors: EEG and MEG': { layers: ['source', 'eeg', 'meg', 'scalp'], camera: 'outside' },
  'potential on planes': { layers: ['source', 'potential planes', 'scalp'], camera: 'across' },
}

/** what each layer is, in plain words (the panel's labels) */
export const LABELS: Record<Layer, { label: string; detail: string }> = {
  source: { label: 'the source: a current dipole in the cortex (nA m)', detail: 'black arrow: its moment, at its position' },
  current: { label: 'current flowing in the head (A/m\u00b2)', detail: 'lines of the current density J, crowded where |J| is large; arrowheads point along J' },
  potential: { label: 'electric potential (\u00b5V)', detail: 'see-through surfaces of equal potential at the levels in the key: red positive, blue negative' },
  'potential planes': { label: 'electric potential on three planes through the source (\u00b5V)', detail: 'one plane across each axis; empty outside the head' },
  magnetic: { label: 'magnetic field (fT)', detail: 'closed loops of B round the current, coloured by |B|; arrowheads point along B' },
  eeg: { label: 'EEG: potential at each electrode (\u00b5V)', detail: 'average reference; the largest and smallest labelled' },
  meg: { label: 'MEG: flux each sensor reads (fT)', detail: 'B through the coils, summed by the channel weights' },
  scalp: { label: 'scalp', detail: 'silhouette, for context' },
  'outer skull': { label: 'outer skull', detail: 'outline' },
  'inner skull': { label: 'inner skull', detail: 'outline' },
  cortex: { label: 'cortex (pial surface)', detail: 'outline' },
  helmet: { label: 'MEG helmet', detail: 'outline' },
}

/** the colour map of each quantity: one map a quantity, different quantities different maps */
export const MAPS = { potential: 'RdBu_r', current: 'cividis', magnetic: 'kg', meg: 'PRGn' } as const

export async function loadScene(base: string): Promise<{ scene: Scene; bytes: ArrayBuffer }> {
  const [scene, bytes] = await Promise.all([fetch(`${base}/scene.json`).then((r) => r.json()), fetch(`${base}/arrays.bin`).then((r) => r.arrayBuffer())])
  return { scene, bytes }
}

const f32 = (bytes: ArrayBuffer, e: Entry) => new Float32Array(bytes, e.offset, e.count)
const i32 = (bytes: ArrayBuffer, e: Entry) => new Int32Array(bytes, e.offset, e.count)

/** a colour map's table read from the atlas's decoded bytes (as `colormapGradientCss` does): `width` rgb triples in [0, 1], linear light */
const tables = new Map<string, Float32Array>()
export function mapTable(name: string): Float32Array {
  let t = tables.get(name)
  if (t) return t
  const lib = getColormapLibrary('default')!
  const hit = lib.manifest.colormaps.find((c) => c.name === name)
  if (!hit) throw new Error(`colour map ${name} is not in the atlas`)
  const w = lib.imageData.width, d = lib.imageData.data
  t = new Float32Array(3 * w)
  // linear light, as a line's vertex colours are read (the atlas's bytes are sRGB)
  for (let x = 0; x < w; x++) for (let c = 0; c < 3; c++) { const v = d[(hit.index * w + x) * 4 + c]! / 255; t[3 * x + c] = v <= 0.04045 ? v / 12.92 : ((v + 0.055) / 1.055) ** 2.4 }
  tables.set(name, t)
  return t
}

/** the q-quantile of finite values */
const quantile = (v: Float64Array | Float32Array, q: number) => {
  const s = Float64Array.from(v.filter(Number.isFinite)).sort()
  return s[Math.min(s.length - 1, Math.floor(q * s.length))] ?? 0
}
/** a round number at or above x (1, 2 or 5 times a power of ten) */
export const roundUp = (x: number) => { const p = 10 ** Math.floor(Math.log10(x)), m = x / p; return (m <= 1 ? 1 : m <= 2 ? 2 : m <= 5 ? 5 : 10) * p }
const largest = (v: ArrayLike<number>) => { let m = 0; for (let i = 0; i < v.length; i++) if (Math.abs(v[i]!) > m) m = Math.abs(v[i]!); return m }

/** a colour key: a bar a quantity, read by the key band */
export interface Key { title: string; map: string; low: number; high: number; log?: boolean; diverging?: boolean; marks?: number[]; note?: string }

/** a set of layers, each a list of drawables, shown or hidden together */
export class FieldView {
  private drawn = new Map<Layer, Drawable[]>()
  private shown = new Map<Layer, boolean>(LAYERS.map((l) => [l, DEFAULT_SHOWN.includes(l)]))
  preset = 0
  /** the colour keys of the layers drawn (the key band reads them) */
  keys: Partial<Record<Layer, Key>> = {}
  /** the potential isosurfaces' levels (uV) */
  levels: number[] = []
  /** line counts of the last draw (the check reads them) */
  lineCounts: Record<string, number> = {}
  onChange?: () => void
  constructor(private axes: Axes, private scene: Scene, private bytes: ArrayBuffer) {}

  /** show exactly the layers of a view */
  showView(name: string, zoom = 1) {
    const v = VIEWS[name]!
    for (const l of LAYERS) this.setShown(l, v.layers.includes(l))
    this.camera = v.camera
    this.lookAtSource(zoom)
  }
  /** the camera of the view shown */
  camera: Camera = 'across'
  private scalpOutline: Drawable | null = null

  setShown(layer: Layer, on: boolean) { this.shown.set(layer, on); for (const d of this.drawn.get(layer) ?? []) d.visible = on; this.axes.invalidate(); this.onChange?.() }
  isShown(layer: Layer) { return this.shown.get(layer)! }
  counts(): Record<string, number> { return Object.fromEntries([...this.drawn].map(([k, v]) => [k, v.length])) }

  clear() { for (const ds of this.drawn.values()) for (const d of ds) this.axes.removeDrawable(d); this.drawn.clear(); this.keys = {}; this.scalpOutline = null }

  private add(layer: Layer, d: Drawable) {
    d.visible = this.shown.get(layer)!
    this.drawn.set(layer, [...(this.drawn.get(layer) ?? []), d])
  }

  /** a ball of `radius` (mm) at each point, coloured by `values` on `map` over [-limit, limit], or all `color` */
  private balls(positions: Float32Array, values: Float32Array | null, map: string, limit: number, radius: number, color = '#111111'): Drawable {
    const g = this.axes.glyphs(new SphereGeometry(1, 16, 12), pointsPlacement(positions), values ? { values, clim: [-limit, limit], scale: radius } : { color, scale: radius })
    if (values) g.colormap = map
    return g
  }

  /** a value as the page writes it: about three significant digits, its sign, its unit */
  static value(v: number, unit: string) {
    const a = Math.abs(v), s = a >= 100 ? v.toFixed(0) : a >= 10 ? v.toFixed(1) : a >= 1 ? v.toFixed(2) : v.toPrecision(2)
    return `${v > 0 ? '+' : ''}${s}${unit ? ' ' + unit : ''}`
  }

  /** lines coloured by log10 of their magnitude over its 2nd to 98th percentile on the lines' points (the colour clipped there; the key says so),
   *  and an arrowhead every `every` mm along each, pointing along the line's order (the make orders a line along the field) */
  private lines(layer: Layer, set: any, map: string, title: string, width: number, every: number, clear?: { at: number[]; radius: number }) {
    const b = this.bytes
    const positions = f32(b, set.positions), line = i32(b, set.line), mag = f32(b, set.magnitude)
    const logs = Float64Array.from(mag, (m) => Math.log10(Math.max(m, 1e-300)))
    const hi = quantile(logs, 0.98), lo = quantile(logs, 0.02)
    this.keys[layer] = { title, map, low: 10 ** lo, high: 10 ** hi, log: true, note: 'colour clipped to the 2nd-98th percentile of the lines\' points' }
    const table = mapTable(map), tableWidth = table.length / 3
    const paths: Float32Array[] = [], colors: Float32Array[] = [], heads: number[] = [], headAt: number[] = []
    let start = 0
    for (let k = 1; k <= line.length; k++) {
      if (k < line.length && line[k] === line[start]) continue
      if (k - start > 1) {
        paths.push(positions.subarray(3 * start, 3 * k))
        const c = new Float32Array(3 * (k - start))
        for (let j = start; j < k; j++) {
          const x = 3 * Math.round(Math.min(1, Math.max(0, (logs[j]! - lo) / (hi - lo))) * (tableWidth - 1))
          c[3 * (j - start)] = table[x]!; c[3 * (j - start) + 1] = table[x + 1]!; c[3 * (j - start) + 2] = table[x + 2]!
        }
        colors.push(c)
        // arrowheads: one each `every` mm of the line's length, the first half a spacing in
        let run = every / 2
        for (let j = start + 1; j < k - 1; j++) {
          run -= Math.hypot(positions[3 * j]! - positions[3 * j - 3]!, positions[3 * j + 1]! - positions[3 * j - 2]!, positions[3 * j + 2]! - positions[3 * j - 1]!)
          if (run > 0) continue
          // none within `clear.radius` of the source, where the lines crowd and heads would hide them
          if (clear && Math.hypot(positions[3 * j]! - clear.at[0]!, positions[3 * j + 1]! - clear.at[1]!, positions[3 * j + 2]! - clear.at[2]!) < clear.radius) continue
          run += every
          const t = [0, 1, 2].map((c) => positions[3 * j + 3 + c]! - positions[3 * j - 3 + c]!)
          const n = Math.hypot(t[0]!, t[1]!, t[2]!) || 1
          heads.push(...t.map((x) => x / n)); headAt.push(positions[3 * j]!, positions[3 * j + 1]!, positions[3 * j + 2]!)
        }
      }
      start = k
    }
    this.add(layer, this.axes.pathLines(paths, { colors, width, color: '#ffffff', depthBias: 0 }))
    if (heads.length) {
      this.add(layer, this.axes.quiver(Float32Array.from(heads), heads.length / 3, 1,
        { dims: 3, positions: Float32Array.from(headAt), scale: 4.5, normalize: true, anchorAt: 'center', color: '#000000', outline: '#ffffff', outlineWidth: 0.12 }))
    }
    return paths.length
  }

  draw(preset: number) {
    this.clear(); this.preset = preset
    const { scene: s, bytes: b, axes } = this
    const p = s.presets[preset]

    // tissues: faint grey outlines, no data on them
    for (const layer of TISSUES) {
      const sh = s.shells[layer]!
      if (layer === 'scalp') {
        // the scalp as an outline: where the plane through the head's centre, facing the default camera, cuts it (presentation: a mesh cut by a plane)
        this.outlineScalp()
        this.add(layer, axes.surface(f32(b, sh.positions), i32(b, sh.faces), { color: '#8c8c8c', opacity: 0.03, doubleSided: true }))
        continue
      }
      this.add(layer, axes.surface(f32(b, sh.positions), i32(b, sh.faces), { color: '#8c8c8c', opacity: layer === 'cortex' ? 0.22 : 0.1, doubleSided: true }))
    }

    // the potential's range: the largest electrode reading, rounded up; the volume goes beyond it near the source and saturates there.
    // The surfaces at half of it, see-through, so the current shows through them
    const eeg = f32(b, p.eeg)
    const limit = roundUp(largest(eeg)) || 1
    this.levels = [-limit / 2, limit / 2]
    const volume = f32(b, p.potential_volume), pv = s.potential_volume
    const [nx, ny, nz] = pv.counts as [number, number, number], h = pv.spacing, o = pv.origin
    const extents = { xExtent: [o[0]! - h / 2, o[0]! + (nx - 0.5) * h] as [number, number], yExtent: [o[1]! - h / 2, o[1]! + (ny - 0.5) * h] as [number, number],
      zExtent: [o[2]! - h / 2, o[2]! + (nz - 0.5) * h] as [number, number] }
    const iso = axes.volume(volume, { shape: [nz, ny, nx], ...extents, clim: [-limit, limit], style: 'iso', iso: { thresholds: this.levels, opacity: 0.25 }, steps: 192 })
    iso.colormap = MAPS.potential
    this.add('potential', iso)
    this.keys.potential = { title: 'electric potential (\u00b5V)', map: MAPS.potential, low: -limit, high: limit, diverging: true, marks: this.levels,
      note: `surfaces at ${this.levels.map((v) => FieldView.value(v, '')).join(', ')} \u00b5V (ticks); beyond the ends the colour saturates` }
    // the planes: a value below the range's floor would be see-through, so the page clamps a copy to the range (NaN, outside the head, stays see-through)
    const clamped = Float32Array.from(volume, (v) => (Number.isNaN(v) ? NaN : Math.min(limit, Math.max(-limit, v))))
    const planes = axes.volume(clamped, { shape: [nz, ny, nx], ...extents, clim: [-limit, limit], style: 'slices', slices: p.position as [number, number, number] })
    planes.colormap = MAPS.potential
    this.add('potential planes', planes)

    // the electrodes: a ball each, on the potential's map and range
    const electrodes = f32(b, s.electrodes)
    this.add('eeg', this.balls(electrodes, eeg, MAPS.potential, limit, 2.2))
    this.extremes('eeg', 'EEG', electrodes, eeg, '\u00b5V')

    // the MEG channels: a ball at each channel's reading point, on the flux's map, symmetric
    const meg = f32(b, p.meg), where = f32(b, s.channel_positions)
    const megLimit = roundUp(largest(meg)) || 1
    this.add('meg', this.balls(where, meg, MAPS.meg, megLimit, 2.5))
    this.keys.meg = { title: 'MEG flux (fT)', map: MAPS.meg, low: -megLimit, high: megLimit, diverging: true }
    this.extremes('meg', 'MEG', where, meg, 'fT')

    // the lines
    this.lineCounts.current = this.lines('current', p.current_lines, MAPS.current, 'current density |J| (A/m\u00b2)', 1.4, 25, { at: p.position, radius: 12 })
    this.lineCounts.magnetic = this.lines('magnetic', p.field_lines, MAPS.magnetic, 'magnetic field |B| (fT)', 1.6, 20)

    // the source: a ball at its position and an arrow along its moment, labelled
    const position = Float32Array.from(p.position as number[]), moment = Float32Array.from(p.moment as number[])
    const m = Math.hypot(moment[0]!, moment[1]!, moment[2]!)
    this.add('source', this.balls(position, null, '', 0, 2.2, '#000000'))
    this.add('source', axes.quiver(Float32Array.from(moment, (x) => x / m), 1, 1, { dims: 3, positions: position, scale: 22, normalize: true, anchorAt: 'tail', color: '#000000' }))
    const tip = [0, 1, 2].map((k) => position[k]! - 20 * moment[k]! / m) as [number, number, number]   // behind the moment: the electrodes it points to are labelled
    this.add('source', axes.label(tip, `source, ${(m * 1e9).toFixed(0)} nA m`, { color: '#000000', casing: '#ffffff', size: 13 }))
    // the view's box: the scalp's, so the head is centred whatever else is drawn
    const scalp = f32(b, s.shells.scalp!.positions), box = [0, 1, 2].map((k) => { let lo = Infinity, hi = -Infinity; for (let i = k; i < scalp.length; i += 3) { lo = Math.min(lo, scalp[i]!); hi = Math.max(hi, scalp[i]!) } return [lo - 5, hi + 5] as [number, number] })
    axes.xlim = box[0]!; axes.ylim = box[1]!; axes.zlim = box[2]!
    this.axes.invalidate()
    this.onChange?.()
  }

  /** the largest and the smallest reading of a set of sensors, labelled with their value */
  private extremes(layer: Layer, name: string, positions: Float32Array, values: Float32Array, unit: string) {
    let hi = 0, lo = 0
    for (let i = 1; i < values.length; i++) { if (values[i]! > values[hi]!) hi = i; if (values[i]! < values[lo]!) lo = i }
    for (const i of [hi, lo]) {
      const at = [positions[3 * i]!, positions[3 * i + 1]!, positions[3 * i + 2]!] as [number, number, number]
      this.add(layer, this.axes.label(at, `${name} ${FieldView.value(values[i]!, unit)}`, { color: '#111111', casing: '#ffffff', size: 11, offset: 14 }))
    }
  }

  /** the head's centre: the mean of the scalp's vertices */
  headCentre(): number[] {
    const sc = f32(this.bytes, this.scene.shells.scalp!.positions)
    return [0, 1, 2].map((k) => { let t = 0; for (let i = k; i < sc.length; i += 3) t += sc[i]!; return t / (sc.length / 3) })
  }

  /** where the camera looks from (`camera`): across the source's moment, from the side of the head the source is on (the horizontal direction from the
   *  head's centre to the source, the left-right axis for a central source, less its part along the moment); along the moment, tilted 20 degrees
   *  toward that side; or from outside the head through the source */
  viewDirection(camera: Camera = this.camera): number[] {
    const p = this.scene.presets[this.preset], mid = this.headCentre()
    const pos = p.position as number[], mom = p.moment as number[]
    const unit = (v: number[]) => { const n = Math.hypot(v[0]!, v[1]!, v[2]!); return v.map((x) => x / n) }
    const m = unit(mom)
    let d = [pos[0]! - mid[0]!, pos[1]! - mid[1]!, 0]
    if (Math.hypot(d[0]!, d[1]!) < 10) d = [0, 1, 0]
    const along = d[0]! * m[0]! + d[1]! * m[1]! + d[2]! * m[2]!
    d = d.map((x, k) => x - along * m[k]!)
    if (Math.hypot(d[0]!, d[1]!, d[2]!) < 1e-3) d = [m[1]!, -m[0]!, 0]
    const across = unit(d)
    if (camera === 'along') return unit(m.map((x, k) => Math.cos(0.35) * x + Math.sin(0.35) * across[k]!))
    if (camera === 'outside') { const r = pos.map((x, k) => x - mid[k]!); return Math.hypot(r[0]!, r[1]!, r[2]!) > 15 ? unit(r) : across }
    return across
  }

  /** the scalp's outline: where the plane through the head's centre facing the camera cuts it (presentation: a mesh cut by a plane), redrawn when the
   *  camera changes */
  private outlineScalp() {
    const sh = this.scene.shells.scalp!, d = this.viewDirection(), c = this.headCentre()
    if (this.scalpOutline) { this.axes.removeDrawable(this.scalpOutline); this.drawn.set('scalp', (this.drawn.get('scalp') ?? []).filter((x) => x !== this.scalpOutline)) }
    this.scalpOutline = this.axes.pathLines(planeCut(f32(this.bytes, sh.positions), i32(this.bytes, sh.faces), d, d[0]! * c[0]! + d[1]! * c[1]! + d[2]! * c[2]!),
      { color: '#b8b8b8', width: 1.5 })
    this.add('scalp', this.scalpOutline)
  }

  /** the camera from `viewDirection`, the head centred */
  lookAtSource(zoom = 1) {
    const d = this.viewDirection()
    if (this.scalpOutline) this.outlineScalp()
    this.axes.orbit = { az: Math.atan2(d[1]!, d[0]!), el: Math.asin(Math.max(-1, Math.min(1, d[2]!))), zoom }
    this.axes.invalidate()
  }
}

/** where the plane n . x = c cuts a triangle mesh: one two-point path a triangle it crosses */
export function planeCut(positions: Float32Array, faces: Int32Array, n: number[], c: number): Float32Array[] {
  const side = new Float32Array(positions.length / 3)
  for (let i = 0; i < side.length; i++) side[i] = positions[3 * i]! * n[0]! + positions[3 * i + 1]! * n[1]! + positions[3 * i + 2]! * n[2]! - c
  const out: Float32Array[] = []
  for (let f = 0; f < faces.length; f += 3) {
    const hits: number[] = []
    for (let e = 0; e < 3; e++) {
      const a = faces[f + e]!, b = faces[f + (e + 1) % 3]!, sa = side[a]!, sb = side[b]!
      if ((sa < 0) === (sb < 0)) continue
      const t = sa / (sa - sb)
      for (let k = 0; k < 3; k++) hits.push(positions[3 * a + k]! + t * (positions[3 * b + k]! - positions[3 * a + k]!))
    }
    if (hits.length === 6) out.push(Float32Array.from(hits))
  }
  return out
}

/** the key band: one colour bar a quantity shown (title with unit, numbers at both ends, 0 on a diverging bar), the marks' key */
export function keyBand(view: FieldView, into: HTMLElement) {
  const fmt = (v: number, log?: boolean) => {
    if (!log) return FieldView.value(v, '').replace(/^\+/, '')
    const e = Math.round(Math.log10(v) * 2) / 2
    return Number.isInteger(e) ? `10<sup>${e}</sup>` : `${(10 ** (e - Math.floor(e))).toFixed(1)}\u00d710<sup>${Math.floor(e)}</sup>`
  }
  const bars = (Object.entries(view.keys) as [Layer, Key][]).filter(([layer]) => view.isShown(layer) || (layer === 'potential' && (view.isShown('eeg') || view.isShown('potential planes'))))
  into.innerHTML = bars.map(([, k]) => {
    const ticks = k.marks ? k.marks.map((v) => `<i style="left:${((v - k.low) / (k.high - k.low)) * 100}%"></i>`).join('') : ''
    return `<div class="key"><div class="title">${k.title}${k.log ? ', log scale' : ''}</div>
      <div class="bar" style="background:${colormapGradientCss(k.map, 32)}">${ticks}</div>
      <div class="ends"><span>${fmt(k.low, k.log)}</span>${k.diverging ? '<span>0</span>' : ''}<span>${fmt(k.high, k.log)}</span></div>
      ${k.note ? `<div class="note">${k.note}</div>` : ''}</div>`
  }).join('') + (view.isShown('current') || view.isShown('magnetic') || view.isShown('source')
    ? `<div class="key marks"><div class="title">marks</div><div class="note">black arrow: the source's moment<br>black arrowheads: the direction of J or B along its line (fixed size)${view.isShown('scalp') ? '<br>grey outline: the scalp, cut by the plane through the head facing the camera' : ''}</div></div>` : '')
}

/** the caption: one sentence saying what is drawn */
export const CAPTION = 'A current dipole in the cortex (black arrow) drives current out past its tip and back round into its tail through the head (lines, '
  + 'crowded where the current is strong), raising the potential ahead of it and lowering it behind (red and blue surfaces); the magnetic field and the '
  + 'sensors\' readings are each one view away.'

export const KEY_CSS = `
  .keys { display: flex; flex-wrap: wrap; gap: 6px 22px; padding: 8px 12px 2px; font: 12px system-ui, sans-serif; color: #111 }
  .key { width: 210px } .key .title { font-weight: 600; margin-bottom: 2px } .key .bar { position: relative; height: 10px }
  .key .bar i { position: absolute; top: -2px; width: 1px; height: 14px; background: #111 }
  .key .ends { display: flex; justify-content: space-between } .key .note { color: #333; font-size: 11px }
  .key.marks { width: 260px } .caption { padding: 2px 12px 6px; font: 12px system-ui, sans-serif; color: #111 }`
