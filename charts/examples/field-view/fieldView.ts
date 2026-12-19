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
/** shown when the page opens: the field and the sensors, no tissue */
export const DEFAULT_SHOWN: readonly Layer[] = ['source', 'current', 'potential', 'magnetic', 'eeg', 'meg']

/** what each layer is, in plain words (the panel's labels) */
export const LABELS: Record<Layer, { label: string; detail: string }> = {
  source: { label: 'the source: a current dipole in the cortex (nA m)', detail: 'black arrow: its moment, at its position' },
  current: { label: 'current flowing in the head (A/m\u00b2)', detail: 'lines of the current density J, coloured by |J|; arrowheads point along J' },
  potential: { label: 'electric potential (\u00b5V)', detail: 'surfaces of equal potential at the levels in the key' },
  'potential planes': { label: 'electric potential on three planes through the source (\u00b5V)', detail: 'one plane across each axis; empty outside the head' },
  magnetic: { label: 'magnetic field (fT)', detail: 'lines of B, coloured by |B|; arrowheads point along B' },
  eeg: { label: 'EEG: potential at each electrode (\u00b5V)', detail: 'average reference; the largest and smallest labelled' },
  meg: { label: 'MEG: flux each sensor reads (fT)', detail: 'B through the coils, summed by the channel weights' },
  scalp: { label: 'scalp', detail: 'outline' },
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

  setShown(layer: Layer, on: boolean) { this.shown.set(layer, on); for (const d of this.drawn.get(layer) ?? []) d.visible = on; this.axes.invalidate(); this.onChange?.() }
  isShown(layer: Layer) { return this.shown.get(layer)! }
  counts(): Record<string, number> { return Object.fromEntries([...this.drawn].map(([k, v]) => [k, v.length])) }

  clear() { for (const ds of this.drawn.values()) for (const d of ds) this.axes.removeDrawable(d); this.drawn.clear(); this.keys = {} }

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

  /** lines coloured by log10 of their magnitude from its 5th to its 99th percentile (rounded out to half decades), and an arrowhead every `every` mm
   *  along each, pointing along the line's order (the make orders a line along the field) */
  private lines(layer: Layer, set: any, map: string, title: string, width: number, every: number) {
    const b = this.bytes
    const positions = f32(b, set.positions), line = i32(b, set.line), mag = f32(b, set.magnitude)
    const logs = Float64Array.from(mag, (m) => Math.log10(Math.max(m, 1e-300)))
    const hi = Math.ceil(quantile(logs, 0.99) * 2) / 2, lo = Math.floor(quantile(logs, 0.05) * 2) / 2
    this.keys[layer] = { title, map, low: 10 ** lo, high: 10 ** hi, log: true }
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
          run += every
          const t = [0, 1, 2].map((c) => positions[3 * j + 3 + c]! - positions[3 * j - 3 + c]!)
          const n = Math.hypot(t[0]!, t[1]!, t[2]!) || 1
          heads.push(...t.map((x) => x / n)); headAt.push(positions[3 * j]!, positions[3 * j + 1]!, positions[3 * j + 2]!)
        }
      }
      start = k
    }
    this.add(layer, this.axes.pathLines(paths, { colors, width, color: '#ffffff' }))
    if (heads.length) {
      this.add(layer, this.axes.quiver(Float32Array.from(heads), heads.length / 3, 1,
        { dims: 3, positions: Float32Array.from(headAt), scale: 3, normalize: true, anchorAt: 'center', color: '#000000' }))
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
      this.add(layer, axes.surface(f32(b, sh.positions), i32(b, sh.faces), { color: '#8c8c8c', opacity: layer === 'cortex' ? 0.22 : 0.1, doubleSided: true }))
    }

    // the potential's range: the largest electrode reading, rounded up; the volume goes beyond it near the source and saturates there.
    // The surfaces at half of it and at it (paler levels shade to grey and read as nothing)
    const eeg = f32(b, p.eeg)
    const limit = roundUp(largest(eeg)) || 1
    this.levels = [-limit, -limit / 2, limit / 2, limit]
    const volume = f32(b, p.potential_volume), pv = s.potential_volume
    const [nx, ny, nz] = pv.counts as [number, number, number], h = pv.spacing, o = pv.origin
    const extents = { xExtent: [o[0]! - h / 2, o[0]! + (nx - 0.5) * h] as [number, number], yExtent: [o[1]! - h / 2, o[1]! + (ny - 0.5) * h] as [number, number],
      zExtent: [o[2]! - h / 2, o[2]! + (nz - 0.5) * h] as [number, number] }
    const iso = axes.volume(volume, { shape: [nz, ny, nx], ...extents, clim: [-limit, limit], style: 'iso', iso: { thresholds: this.levels, opacity: 0.35 }, steps: 192 })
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
    this.lineCounts.current = this.lines('current', p.current_lines, MAPS.current, 'current density |J| (A/m\u00b2)', 1.2, 25)
    this.lineCounts.magnetic = this.lines('magnetic', p.field_lines, MAPS.magnetic, 'magnetic field |B| (fT)', 1.6, 45)

    // the source: a ball at its position and an arrow along its moment, labelled
    const position = Float32Array.from(p.position as number[]), moment = Float32Array.from(p.moment as number[])
    const m = Math.hypot(moment[0]!, moment[1]!, moment[2]!)
    this.add('source', this.balls(position, null, '', 0, 2.2, '#000000'))
    this.add('source', axes.quiver(Float32Array.from(moment, (x) => x / m), 1, 1, { dims: 3, positions: position, scale: 22, normalize: true, anchorAt: 'tail', color: '#000000' }))
    const tip = [0, 1, 2].map((k) => position[k]! - 12 * moment[k]! / m) as [number, number, number]   // behind the moment: the electrodes it points to are labelled
    this.add('source', axes.label(tip, `source, ${(m * 1e9).toFixed(0)} nA m`, { color: '#000000', casing: '#ffffff', size: 13 }))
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

  /** the camera across the source's moment (the moment in the picture's plane), on the side of the head the source is on, a little above */
  lookAtSource(zoom = 1.6) {
    const p = this.scene.presets[this.preset]
    const c = this.scene.potential_volume, mid = [0, 1, 2].map((k) => c.origin[k]! + (c.counts[k]! - 1) * c.spacing / 2)
    const pos = p.position as number[], mom = p.moment as number[]
    const mn = Math.hypot(mom[0]!, mom[1]!, mom[2]!), m = mom.map((x) => x / mn)
    let r = pos.map((x, k) => x - mid[k]!)
    const along = r[0]! * m[0]! + r[1]! * m[1]! + r[2]! * m[2]!
    r = r.map((x, k) => x - along * m[k]!)
    if (Math.hypot(r[0]!, r[1]!, r[2]!) < 0.3 * Math.hypot(...pos.map((x, k) => x - mid[k]!)) || Math.hypot(r[0]!, r[1]!) < 5) {
      // a radial (or central) source: look from the side, across the moment
      const side = Math.abs(m[2]!) < 0.9 ? [-m[1]!, m[0]!, 0] : [0, 1, 0]
      r = side.map((x) => x * Math.sign(pos[1]! - mid[1]! || 1))
    }
    this.axes.orbit = { az: Math.atan2(r[1]!, r[0]!), el: 0.25, zoom }
    this.axes.invalidate()
  }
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
    ? `<div class="key marks"><div class="title">marks</div><div class="note">black arrow: the source's moment<br>black arrowheads: the direction of J or B along its line (fixed size)</div></div>` : '')
}

/** the caption: one sentence saying what is drawn */
export const CAPTION = 'A current dipole in the cortex drives current through the head (lines coloured by |J|), sets up the electric potential '
  + '(surfaces of equal potential) and a magnetic field that circles the currents (lines coloured by |B|); the balls are what the EEG electrodes and MEG sensors read.'

export const KEY_CSS = `
  .keys { display: flex; flex-wrap: wrap; gap: 6px 22px; padding: 8px 12px 2px; font: 12px system-ui, sans-serif; color: #111 }
  .key { width: 210px } .key .title { font-weight: 600; margin-bottom: 2px } .key .bar { position: relative; height: 10px }
  .key .bar i { position: absolute; top: -2px; width: 1px; height: 14px; background: #111 }
  .key .ends { display: flex; justify-content: space-between } .key .note { color: #333; font-size: 11px }
  .key.marks { width: 260px } .caption { padding: 2px 12px 6px; font: 12px system-ui, sans-serif; color: #111 }`
