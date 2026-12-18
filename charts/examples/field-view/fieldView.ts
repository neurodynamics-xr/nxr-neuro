/**
 * The page `field-view`: the field a cortical source makes in the head, through the shells to the sensors, each quantity drawn as the form it is.
 *
 * Everything drawn was made by the session's makes (the export script's steps: lattice_fill L-M35, lattice_conduction L-E09, lattice_biot_savart L-M33,
 * lattice_read_points L-M25, lattice_streamlines L-DR04) and is read here from the export's two files; the page computes nothing of the physics. What the
 * page itself does is presentation: colours from a range, which layers show, the camera.
 *
 * The forms (each a layer you can switch on and off):
 *   potential        a 0-form: values at the lattice's points, read at the shells' vertices and on a slice through the source (surfaces coloured by it)
 *   electric field   a 1-form: values on the lattice's edges (the potential's gradient), read at the slice's points (arrows)
 *   current density  a 2-form: values on the lattice's dual faces (a flux through each), read at the slice's points (arrows); its streamlines are the lines
 *   magnetic field   a 2-form: values on the lattice's faces (the Biot-Savart curl of the vector potential), read at the coils (arrows) and followed (lines)
 */
import { Axes, pointsPlacement } from '../../src/index'
import type { Drawable } from '../../src/Drawable'
import { SphereGeometry } from 'three/webgpu'

export interface Entry { offset: number; count: number; dtype: 'float32' | 'int32' }
export interface Scene {
  units: Record<string, string>
  lattice: { counts: number[]; origin: number[]; spacing: number }
  choices: Record<string, any>
  shells: Record<string, { positions: Entry; faces: Entry }>
  electrodes: Entry
  channel_positions: Entry
  presets: any[]
  seconds: Record<string, number>
  peak_resident_MB: number
}

export const LAYERS = ['cortex', 'inner skull', 'outer skull', 'scalp', 'helmet', 'slice', 'electrodes', 'E', 'J', 'J lines', 'sensors', 'B', 'B lines'] as const
export type Layer = typeof LAYERS[number]

/** what each layer is, in the forms' words (the page's legend) */
export const FORMS: Record<Layer, { label: string; form: string; unit: string }> = {
  cortex: { label: 'cortex (pial)', form: 'potential: 0-form on vertices', unit: 'uV' },
  'inner skull': { label: 'inner skull', form: 'potential: 0-form on vertices', unit: 'uV' },
  'outer skull': { label: 'outer skull', form: 'potential: 0-form on vertices', unit: 'uV' },
  scalp: { label: 'scalp', form: 'potential: 0-form on vertices', unit: 'uV' },
  helmet: { label: 'MEG helmet', form: 'surface only', unit: '' },
  slice: { label: 'slice through the source', form: 'potential: 0-form on points', unit: 'uV' },
  electrodes: { label: 'EEG electrodes', form: 'potential: 0-form at points', unit: 'uV' },
  E: { label: 'electric field', form: 'E: 1-form on edges', unit: 'V/m' },
  J: { label: 'current density', form: 'J: 2-form on dual faces', unit: 'A/m^2' },
  'J lines': { label: 'current streamlines', form: 'lines of J', unit: 'A/m^2' },
  sensors: { label: 'MEG channels', form: 'flux: 2-form on faces, summed by the channel weights', unit: 'fT' },
  B: { label: 'magnetic field', form: 'B: 2-form on faces, read at the coils', unit: 'fT' },
  'B lines': { label: 'field lines of B', form: 'lines of B', unit: 'fT' },
}

export async function loadScene(base: string): Promise<{ scene: Scene; bytes: ArrayBuffer }> {
  const [scene, bytes] = await Promise.all([fetch(`${base}/scene.json`).then((r) => r.json()), fetch(`${base}/arrays.bin`).then((r) => r.arrayBuffer())])
  return { scene, bytes }
}

const view = (bytes: ArrayBuffer, e: Entry): Float32Array | Int32Array =>
  e.dtype === 'int32' ? new Int32Array(bytes, e.offset, e.count) : new Float32Array(bytes, e.offset, e.count)
const f32 = (bytes: ArrayBuffer, e: Entry) => view(bytes, e) as Float32Array
const i32 = (bytes: ArrayBuffer, e: Entry) => view(bytes, e) as Int32Array

/** Google's turbo polynomial (presentation only: the colours of lines, which the chart's colour maps do not give a polyline) */
export function turbo(t: number): [number, number, number] {
  const x = Math.min(1, Math.max(0, t))
  const c = (k: number[]) => Math.min(1, Math.max(0, k[0]! + x * (k[1]! + x * (k[2]! + x * (k[3]! + x * (k[4]! + x * (k[5]! + x * k[6]!)))))))
  return [
    c([0.13572138, 4.6153926, -42.66032258, 132.13108234, -152.94239396, 59.28637943, 0]),
    c([0.09140261, 2.19418839, 4.84296658, -14.18503333, 4.27729857, 2.82956604, 0]),
    c([0.1066733, 12.64194608, -60.58204836, 110.36276771, -89.90310912, 27.34824973, 0]),
  ]
}

const percentile = (v: ArrayLike<number>, q: number) => { const s = Float32Array.from(v as any).map(Math.abs).sort(); return s[Math.min(s.length - 1, Math.floor(q * s.length))]! }
const norms = (v: Float32Array) => { const n = new Float32Array(v.length / 3); for (let i = 0; i < n.length; i++) n[i] = Math.hypot(v[3 * i]!, v[3 * i + 1]!, v[3 * i + 2]!); return n }

/** a set of layers, each a list of drawables, shown or hidden together */
export class FieldView {
  private drawn = new Map<Layer, Drawable[]>()
  private shown = new Map<Layer, boolean>(LAYERS.map((l) => [l, !['cortex', 'inner skull', 'outer skull', 'helmet'].includes(l)]))
  preset = 0
  /** what each layer's colours span, after the last draw (the legend and the test read it) */
  ranges: Record<string, { low: number; high: number; unit: string }> = {}
  constructor(private axes: Axes, private scene: Scene, private bytes: ArrayBuffer) {}

  setShown(layer: Layer, on: boolean) { this.shown.set(layer, on); for (const d of this.drawn.get(layer) ?? []) d.visible = on; this.axes.invalidate() }
  isShown(layer: Layer) { return this.shown.get(layer)! }
  counts(): Record<string, number> { return Object.fromEntries([...this.drawn].map(([k, v]) => [k, v.length])) }

  /** a ball of `radius` (mm) at each point, coloured by `values` through turbo over [-limit, limit], or all `color` */
  private spheres(positions: Float32Array, values: Float32Array | null, limit: number, radius: number, color?: string): Drawable {
    const g = this.axes.glyphs(new SphereGeometry(1, 16, 12), pointsPlacement(positions), values
      ? { values, clim: [-limit, limit], scale: radius } : { color: color ?? '#ffffff', scale: radius })
    if (values) g.colormap = 'turbo'
    return g
  }

  /** the camera on the line through the source across the slice (the slice face-on), the side with the higher elevation */
  lookAcrossSlice(zoom = 1.6) {
    const { u, v } = this.scene.presets[this.preset].slice as { u: number[]; v: number[] }
    let w = [u[1]! * v[2]! - u[2]! * v[1]!, u[2]! * v[0]! - u[0]! * v[2]!, u[0]! * v[1]! - u[1]! * v[0]!]
    if (w[2]! < 0) w = w.map((x) => -x)
    this.axes.orbit = { az: Math.atan2(w[1]!, w[0]!), el: Math.asin(Math.max(-1, Math.min(1, w[2]!))), zoom }
    this.axes.invalidate()
  }

  clear() { for (const ds of this.drawn.values()) for (const d of ds) this.axes.removeDrawable(d); this.drawn.clear() }

  private add(layer: Layer, d: Drawable) {
    d.visible = this.shown.get(layer)!
    this.drawn.set(layer, [...(this.drawn.get(layer) ?? []), d])
  }

  draw(preset: number) {
    this.clear(); this.preset = preset
    const { scene: s, bytes: b, axes } = this
    const p = s.presets[preset]
    const shellMesh = (name: string) => ({ positions: f32(b, s.shells[name]!.positions), faces: i32(b, s.shells[name]!.faces) })
    // one range for every potential: the scalp's largest magnitude, symmetric (the cortex and the slice near the source go beyond it and saturate there)
    const phiLimit = Math.max(...Array.from(f32(b, p.shells.scalp), Math.abs)) || 1
    this.ranges.potential = { low: -phiLimit, high: phiLimit, unit: 'uV' }
    for (const [layer, name, opacity] of [['cortex', 'cortex', 0.55], ['inner skull', 'inner skull', 0.55], ['outer skull', 'outer skull', 0.55], ['scalp', 'scalp', 0.4]] as const) {
      const m = shellMesh(name)
      const surface = axes.surface(m.positions, m.faces as Int32Array, { scalar: f32(b, p.shells[name]), clim: [-phiLimit, phiLimit], opacity, legend: layer === 'scalp' ? { title: 'potential', unit: 'uV' } : undefined })
      surface.colormap = 'turbo'
      this.add(layer, surface)
    }
    const helmet = shellMesh('helmet')
    this.add('helmet', axes.surface(helmet.positions, helmet.faces as Int32Array, { color: '#9aa3ad', opacity: 0.25, doubleSided: true }))
    const sl = p.slice
    const slice = axes.surface(f32(b, sl.positions), i32(b, sl.faces) as Int32Array, { scalar: f32(b, sl.potential), clim: [-phiLimit, phiLimit], doubleSided: true, shading: 'unlit' })
    slice.colormap = 'turbo'
    this.add('slice', slice)

    // electrodes: a disc each, coloured by its reading (average reference)
    const eeg = f32(b, p.eeg), electrodes = f32(b, s.electrodes)
    const eegLimit = Math.max(...Array.from(eeg).map(Math.abs)) || 1
    this.ranges.eeg = { low: -eegLimit, high: eegLimit, unit: 'uV' }
    this.add('electrodes', this.spheres(electrodes, eeg, eegLimit, 2.5))

    // arrows on the slice: one at each grid point inside the head; length by magnitude (the 95th percentile is the longest), solid colour
    const arrows = (layer: Layer, vectors: Float32Array, color: string, unit: string) => {
      const at = f32(b, sl.arrows.positions)
      const mags = norms(vectors), top = percentile(mags, 0.95) || 1
      this.ranges[layer] = { low: 0, high: top, unit }
      const q = axes.quiver(vectors, at.length / 3, 1, { dims: 3, positions: at, scale: 5, clim: [0, top], lengthMode: 'clim', anchorAt: 'center', color, overTranslucent: true })
      this.add(layer, q)
    }
    arrows('E', f32(b, sl.arrows.electric), '#1b1b1b', 'V/m')
    arrows('J', f32(b, sl.arrows.current), '#a5470f', 'A/m^2')

    // lines: current lines by log |J|, field lines by log |B|
    const lines = (layer: Layer, set: any, unit: string, width: number, decades: number) => {
      const positions = f32(b, set.positions), line = i32(b, set.line), mag = f32(b, set.magnitude)
      const paths: Float32Array[] = [], colors: Float32Array[] = []
      const logs = Array.from(mag, (m) => Math.log10(Math.max(m, 1e-30)))
      const hi = percentile(logs.map((v) => v + 40), 0.98) - 40, lo = hi - decades   // `decades` below the 98th percentile
      this.ranges[layer] = { low: 10 ** lo, high: 10 ** hi, unit }
      let start = 0
      for (let k = 1; k <= line.length; k++) {
        if (k === line.length || line[k] !== line[start]) {
          if (k - start > 1) {
            paths.push(positions.subarray(3 * start, 3 * k))
            const c = new Float32Array(3 * (k - start))
            for (let j = start; j < k; j++) c.set(turbo((logs[j]! - lo) / (hi - lo)), 3 * (j - start))
            colors.push(c)
          }
          start = k
        }
      }
      this.add(layer, axes.pathLines(paths, { colors, width, color: '#ffffff' }))
    }
    lines('J lines', p.current_lines, 'A/m^2', 2, 3)
    lines('B lines', p.field_lines, 'fT', 2, 4)

    // the sensors: each channel's reading point as a disc coloured by its flux, with B there as an arrow
    const meg = f32(b, p.meg), where = f32(b, s.channel_positions), field = f32(b, p.meg_vectors)
    const megLimit = Math.max(...Array.from(meg).map(Math.abs)) || 1
    this.ranges.meg = { low: -megLimit, high: megLimit, unit: 'fT' }
    this.add('sensors', this.spheres(where, meg, megLimit, 2.5))
    const bTop = percentile(norms(field), 0.95) || 1
    this.ranges.B = { low: 0, high: bTop, unit: 'fT' }
    this.add('B', axes.quiver(field, meg.length, 1, { dims: 3, positions: where, scale: 14, clim: [0, bTop], lengthMode: 'clim', anchorAt: 'center', color: '#1f4e9c', overTranslucent: true }))

    // the source: a dipole mark at its position
    const src = this.spheres(Float32Array.from(p.position), null, 0, 3, '#ffffff')
    this.drawn.set('slice', [...(this.drawn.get('slice') ?? []), src])
    this.axes.invalidate()
  }
}
