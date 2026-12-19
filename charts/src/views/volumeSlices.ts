/**
 * A VOLUME VIEWER (work in progress, not yet type-checked or run): a volume field as its three slices, each in a view looking across it, and the three
 * crossing in a 3-D view, with a crosshair that moves them. Every slice is made by the session (`session.slice`: the restriction L-M14 of the volume to the
 * product of its two remaining lines, placed in millimetres) and run by the TSL engine on the charts' renderer; the chart draws the engine's held buffer.
 *   ONE UPLOAD   the volume's values are put on the device once (`fieldOnDevice`); every slice run binds that buffer where it is, and one program serves a slice
 *                at any index along one axis (the restriction's index is a uniform).
 *   THE VIEWS    the slice across voxel axis a is seen along its normal, from the nearest millimetre axis: +z with +y up, -y with +z up, -x with +z up.
 *   CROSSHAIR    two lines in each slice through the current voxel; a click in a slice view moves the two other slices to the point clicked.
 */
import { Vector3 } from 'three/webgpu'
import type { WebGPURenderer } from 'three/webgpu'
import type { Axes } from '../Axes'
import type { Drawable } from '../Drawable'
import { PathLines } from '../PathLines'
import { orbitLookingFrom } from '../camera3d'
import { fieldOnDevice, runOnDevice, type OnDevice } from '../engine/tsl/compositionObjects'
import { invertAffine } from '../engine/tsl/compositionKernels'
import type { Core, Field, Manifold } from '../objects/core'
import { arrayOf, readArrays } from '../objects/fromManifold'

/* eslint-disable @typescript-eslint/no-explicit-any */
type Nxr = Core & Record<string, any>
type SessionLike = any

export type Voxel = [number, number, number]
const AXIS_NAMES = ['i', 'j', 'k'] as const

export interface VolumeSlicesOptions { colormap?: string; clim?: [number, number]; crosshair?: string }

/** the low and high percentiles of values by a histogram of 4096 bins */
export function percentileRange(values: ArrayLike<number>, low = 0.005, high = 0.995): [number, number] {
  let lo = Infinity, hi = -Infinity
  for (let i = 0; i < values.length; i++) { const v = values[i]!; if (v < lo) lo = v; if (v > hi) hi = v }
  if (!(hi > lo)) return [lo === Infinity ? 0 : lo, lo === Infinity ? 1 : lo + 1]
  const bins = 4096, counts = new Uint32Array(bins), scale = (bins - 1) / (hi - lo)
  for (let i = 0; i < values.length; i++) counts[Math.floor((values[i]! - lo) * scale)]!++
  const at = (q: number) => { let n = 0; const want = q * values.length; for (let b = 0; b < bins; b++) { n += counts[b]!; if (n >= want) return lo + b / scale } return hi }
  const range: [number, number] = [at(low), at(high)]
  return range[1] > range[0] ? range : [lo, hi]
}

/** where the view across voxel axis `axis` looks from: the millimetre axis nearest the slice's normal */
export function viewDirection(mmToVoxel: readonly number[], axis: number): [number, number, number] {
  const n = [mmToVoxel[4 * axis]!, mmToVoxel[4 * axis + 1]!, mmToVoxel[4 * axis + 2]!]
  const nearest = [0, 1, 2].reduce((best, r) => (Math.abs(n[r]!) > Math.abs(n[best]!) ? r : best), 0)
  return nearest === 2 ? [0, 0, 1] : nearest === 1 ? [0, -1, 0] : [-1, 0, 0]
}

interface Plane { index: number; run: OnDevice | null; image: Drawable | null; image3d: Drawable | null }

export class VolumeSlices {
  readonly shape: Voxel
  readonly voxelToMm: number[]
  readonly mmToVoxel: number[]
  lastMoveMs = 0
  #planes: Plane[] = [0, 1, 2].map(() => ({ index: 0, run: null, image: null, image3d: null }))
  #crosshairs: PathLines[] = []
  #listeners: ((voxel: Voxel) => void)[] = []

  private constructor(private readonly nxr: Nxr, private readonly renderer: WebGPURenderer, private readonly session: SessionLike,
    readonly views: readonly [Axes, Axes, Axes], readonly view3d: Axes | null, readonly lattice: Manifold, readonly onDevice: Field,
    readonly clim: [number, number], private readonly options: VolumeSlicesOptions) {
    const p = lattice.properties() as { shape: number[]; voxel_to_mm: any[] }
    this.shape = [p.shape[0]!, p.shape[1]!, p.shape[2]!]
    this.voxelToMm = p.voxel_to_mm.flat() as number[]
    this.mmToVoxel = invertAffine(this.voxelToMm)
    views.forEach((axes, a) => {
      const from = viewDirection(this.mmToVoxel, a)
      axes.orbit = orbitLookingFrom({ x: from[0], y: from[1], z: from[2] }, axes.upAxis, from[2] === 1 ? { azimuth: -Math.PI / 2 } : {})
      axes.box = false
      this.#crosshairs.push(axes.addDrawable(new PathLines(axes, { color: options.crosshair ?? '#f2c200', width: 1 })))
    })
  }

  static async open(nxr: Nxr, renderer: WebGPURenderer, session: SessionLike, volume: Manifold, field: Field, views: readonly [Axes, Axes, Axes], view3d: Axes | null,
    options: VolumeSlicesOptions = {}): Promise<VolumeSlices> {
    const { shape, voxel_to_mm } = volume.properties() as { shape: number[]; voxel_to_mm: any[] }
    const lattice = nxr.Manifold.volume(shape as any, { voxel_to_mm: voxel_to_mm.flat(), name: volume.name }) as Manifold
    await readArrays(field, ['values'])   // through the face's async `array_io` where it has one (an object opened from a granted or HTTP folder), as the other views
    const values = Float32Array.from(arrayOf(field, 'values') as ArrayLike<number>)
    const intensity = nxr.Field.made(lattice, values, field.name) as Field
    session.put_made(lattice)
    const viewer = new VolumeSlices(nxr, renderer, session, views, view3d, lattice, fieldOnDevice(nxr, renderer, intensity, lattice), options.clim ?? percentileRange(values), options)
    viewer.moveTo([Math.floor(shape[0]! / 2), Math.floor(shape[1]! / 2), Math.floor(shape[2]! / 2)])
    return viewer
  }

  get voxel(): Voxel { return [this.#planes[0]!.index, this.#planes[1]!.index, this.#planes[2]!.index] }

  toMm(voxel: readonly number[]): [number, number, number] {
    const m = this.voxelToMm
    return [0, 1, 2].map((r) => m[4 * r]! * voxel[0]! + m[4 * r + 1]! * voxel[1]! + m[4 * r + 2]! * voxel[2]! + m[4 * r + 3]!) as [number, number, number]
  }

  toVoxel(mm: readonly number[]): [number, number, number] {
    const m = this.mmToVoxel
    return [0, 1, 2].map((r) => m[4 * r]! * mm[0]! + m[4 * r + 1]! * mm[1]! + m[4 * r + 2]! * mm[2]! + m[4 * r + 3]!) as [number, number, number]
  }

  onMove(listener: (voxel: Voxel) => void): () => void {
    this.#listeners.push(listener)
    return () => { this.#listeners = this.#listeners.filter((l) => l !== listener) }
  }

  moveTo(voxel: readonly number[]): void {
    const started = performance.now()
    const clamped = voxel.map((v, a) => Math.max(0, Math.min(this.shape[a]! - 1, Math.round(v))))
    const changed = [0, 1, 2].filter((a) => !this.#planes[a]!.run || this.#planes[a]!.index !== clamped[a])
    for (const a of changed) this.#reslice(a, clamped[a]!)
    this.#drawCrosshairs()
    this.lastMoveMs = performance.now() - started
    if (changed.length) for (const l of this.#listeners) l(this.voxel)
  }

  /** the point (mm) of the slice across `axis` under a pointer at client (x, y) on the view's element */
  pointAt(axis: number, element: HTMLElement, clientX: number, clientY: number): [number, number, number] | null {
    const axes = this.views[axis]!, box = element.getBoundingClientRect(), vp = axes.viewportPx()
    const px = clientX - box.left - vp.left, py = clientY - box.top - vp.top
    if (px < 0 || py < 0 || px > vp.w || py > vp.h) return null
    const near = new Vector3((2 * px) / vp.w - 1, 1 - (2 * py) / vp.h, -1).unproject(axes.camera)
    const far = new Vector3((2 * px) / vp.w - 1, 1 - (2 * py) / vp.h, 1).unproject(axes.camera)
    const m = this.mmToVoxel, c = (p: Vector3) => m[4 * axis]! * p.x + m[4 * axis + 1]! * p.y + m[4 * axis + 2]! * p.z + m[4 * axis + 3]!
    const a = c(near), b = c(far)
    if (a === b) return null
    const t = (this.#planes[axis]!.index - a) / (b - a)
    return [near.x + t * (far.x - near.x), near.y + t * (far.y - near.y), near.z + t * (far.z - near.z)]
  }

  #reslice(axis: number, index: number): void {
    const plane = this.#planes[axis]!
    const made = this.session.slice(this.lattice, AXIS_NAMES[axis], index).arguments.made
    const lines = [this.session.object(made.first_line), this.session.object(made.second_line)] as Manifold[]
    const manifold = this.session.object(made.manifold) as Manifold, operator = this.session.object(made.operator)
    const run = runOnDevice(this.nxr, this.renderer, { fields: [this.onDevice], steps: [{ operator, inputs: { x: this.onDevice.id }, output: 'slice' }], held: ['slice'] }, { manifolds: [manifold] })
    const look = { on: manifold, factors: lines, colormap: this.options.colormap ?? 'gray', clim: this.clim }
    const image = this.views[axis]!.draw(run.fields.slice!, look)
    const image3d = this.view3d ? this.view3d.draw(run.fields.slice!, look) : null
    if (plane.image) this.views[axis]!.removeDrawable(plane.image)
    if (plane.image3d && this.view3d) this.view3d.removeDrawable(plane.image3d)
    plane.run?.engine.dispose()
    Object.assign(plane, { index, run, image, image3d })
  }

  #drawCrosshairs(): void {
    const v = this.voxel
    this.#crosshairs.forEach((lines, a) => {
      lines.set([0, 1, 2].filter((b) => b !== a).map((b) => {
        const from = [...v], to = [...v]
        from[b] = -0.5; to[b] = this.shape[b]! - 0.5
        return [...this.toMm(from), ...this.toMm(to)]
      }))
    })
  }
}
