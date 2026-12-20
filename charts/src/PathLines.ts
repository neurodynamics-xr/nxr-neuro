import { Line2NodeMaterial } from 'three/webgpu'
// @ts-ignore — the addon ships JS without types in this build
import { LineSegments2 } from 'three/addons/lines/webgpu/LineSegments2.js'
// @ts-ignore
import { LineSegmentsGeometry } from 'three/addons/lines/LineSegmentsGeometry.js'

import { Drawable } from './Drawable'
import type { Axes } from './Axes'
import type { Bounds, Limits } from './limits'

/** a polyline's consecutive points as segment pairs (x0 y0 z0 x1 y1 z1 …): n points make n − 1 segments. Pure, so it is testable without a GPU. */
export function segmentPairs(paths: readonly ArrayLike<number>[]): Float32Array {
  let n = 0
  for (const p of paths) n += Math.max(0, Math.floor(p.length / 3) - 1)
  const out = new Float32Array(n * 6)
  let o = 0
  for (const p of paths) for (let i = 0; i + 5 < p.length; i += 3) { for (let k = 0; k < 6; k++) out[o++] = p[i + k]!; }
  return out
}

/** per-segment colours to go with `segmentPairs`: `colors[k]` holds r g b per point of `paths[k]`; each segment takes its two ends' colours (6 floats). Pure. */
export function segmentColors(paths: readonly ArrayLike<number>[], colors: readonly ArrayLike<number>[]): Float32Array {
  let n = 0
  for (const p of paths) n += Math.max(0, Math.floor(p.length / 3) - 1)
  const out = new Float32Array(n * 6)
  let o = 0
  paths.forEach((p, k) => { const c = colors[k]!; for (let i = 0; i + 5 < p.length; i += 3) for (let j = 0; j < 6; j++) out[o++] = c[i + j]! })
  return out
}

export interface PathLinesOptions {
  /** a CSS colour (default '#4d9cff'); with per-vertex colours it multiplies them */
  color?: string
  /** the stroke width: screen pixels (default 1.5), or world units (the mesh's unit, scaling with zoom: a printed stroke) with `worldUnits` */
  width?: number
  worldUnits?: boolean
  /** dashes, in world units of the path's length (cut along the whole chained polyline); `dashOffset` shifts them, live (marching ants) */
  dashed?: boolean
  dashSize?: number
  gapSize?: number
  dashOffset?: number
  /** how far the stroke is pulled toward the camera, in polygon-offset units (default -40: a path's outline shows on its own stroke, not inside
   *  it); 0 draws it at its true depth, so a mark in front of the line (a ball, a glyph) hides it */
  depthBias?: number
  /** the value range the per-vertex colours were taken from through the axes colormap (a magnitude along the lines): the colorbar then states it. Default none:
   *  the colours are the lines' own. Live through `setColorKey`. */
  colorKey?: Limits | null
}

/* three wires `dashOffset` into the shader only when it is truthy at build time, so a dashed line is built with a tiny non-zero one and stays live */
const LIVE_OFFSET = 1e-6

/**
 * PathLines — charts' ONE flat-line drawable: polylines drawn as three's fat lines (`LineSegments2`, each segment a screen-facing quad), in ONE geometry and ONE draw call
 * for every polyline given (a polyline is a strip of chained segments; `computeLineDistances` runs the distance on along each strip, so dashes follow a whole border).
 * Width in screen pixels (constant under zoom: for what is not part of the drawing: an outline, a preview) or in world units (`worldUnits`: a stroke with a size of its own).
 * One colour, or per-vertex colours (`set(paths, colors)`). Dashes: `dashed`, `dashSize`, `gapSize`, and a live `dashOffset`. Depth-tested, pulled toward the camera (`depthBias`).
 * Chrome: `dataBounds()` is null so it never re-frames the camera.
 */
export class PathLines extends Drawable {
  private readonly _lines: any
  private readonly _material: Line2NodeMaterial
  private _width = 1.5
  private _px = 1
  private _worldUnits = false
  private _key: Limits | null = null

  constructor(axes: Axes, opts: PathLinesOptions = {}) {
    const material = new Line2NodeMaterial({ color: opts.color ?? '#4d9cff' } as any)
    const m = material as any
    m.linewidth = opts.width ?? 1.5
    m.worldUnits = !!opts.worldUnits
    m.dashed = !!opts.dashed
    m.dashSize = opts.dashSize ?? 3
    m.gapSize = opts.gapSize ?? 3
    m.dashOffset = opts.dashed ? opts.dashOffset || LIVE_OFFSET : 0
    material.depthTest = true; material.depthWrite = false
    /* pulled toward the camera, so the outline of a stroke's path shows on the stroke (a tube) and not inside it */
    const bias = opts.depthBias ?? -40
    material.polygonOffset = bias !== 0; material.polygonOffsetFactor = bias; material.polygonOffsetUnits = bias
    const lines = new LineSegments2(new LineSegmentsGeometry(), material)
    lines.frustumCulled = false
    /* drawn AFTER everything else: `Axes` numbers the drawables by insertion and renumbers them on every removal, so a stroke rebuilt later would cover its own outline — pin the order */
    Object.defineProperty(lines, 'renderOrder', { get: () => 1000, set: () => {} })
    lines.visible = false
    super(axes, lines)
    this._lines = lines; this._material = material; this._width = opts.width ?? 1.5; this._worldUnits = !!opts.worldUnits
    this._key = opts.colorKey ?? null
    this.invalidate()
  }

  /** replace the paths (each a polyline x y z …); `colors` (optional) is r g b (0…1) per point of each path, parallel to `paths`; `colorKey` (optional) the value
   *  range those colours were taken from through the axes colormap (kept when not given) */
  set(paths: readonly ArrayLike<number>[], colors?: readonly ArrayLike<number>[], colorKey?: Limits | null): void {
    if (colorKey !== undefined) this._key = colorKey
    const pairs = segmentPairs(paths)
    this._lines.visible = pairs.length > 0
    if (!pairs.length) return
    this._lines.geometry.dispose()
    const g = new LineSegmentsGeometry(); g.setPositions(pairs)
    const m = this._material as any
    if (colors) g.setColors(segmentColors(paths, colors))
    if (!!colors !== !!m.vertexColors) { m.vertexColors = !!colors; m.needsUpdate = true }
    this._lines.geometry = g
    if (m.dashed) this._lines.computeLineDistances()
    this.invalidate()
  }
  /** the value range the lines' colours were taken from through the axes colormap (the colorbar then states it); null: their colours are their own */
  setColorKey(clim: Limits | null): void { this._key = clim; this.invalidate() }
  /** the colorbar's range: the key, while the lines are drawn with per-vertex colours */
  override colorKey(): Limits | null { return this._key && this._lines.visible && (this._material as any).vertexColors ? this._key : null }
  /** the width is in device pixels: a k× capture draws it k× (a world-unit width scales with the picture on its own) */
  override setPixelScale(k: number): void { this._px = Math.max(0.01, k); this.applyWidth() }
  private applyWidth(): void { (this._material as any).linewidth = this._width * (this._worldUnits ? 1 : this._px); this.invalidate() }
  setStyle(s: { color?: string; width?: number; worldUnits?: boolean; dashed?: boolean; dashSize?: number; gapSize?: number }): void {
    const m = this._material as any
    if (s.color) m.color.set(s.color)
    if (s.worldUnits !== undefined) this._worldUnits = s.worldUnits, m.worldUnits = s.worldUnits
    if (s.width) this._width = s.width
    if (s.dashSize !== undefined) m.dashSize = s.dashSize
    if (s.gapSize !== undefined) m.gapSize = s.gapSize
    if (s.dashed !== undefined && s.dashed !== m.dashed) {
      m.dashed = s.dashed
      if (s.dashed) { if (!m.dashOffset) m.dashOffset = LIVE_OFFSET; if (this._lines.visible) this._lines.computeLineDistances() }
    }
    this.applyWidth()
  }
  /** shift the dashes along the paths, live: animate it for marching ants */
  get dashOffset(): number { return (this._material as any).dashOffset }
  set dashOffset(v: number) { (this._material as any).dashOffset = v || LIVE_OFFSET; this.invalidate() }

  clear(): void { this.set([]) }
  dataBounds(): Bounds | null { return null }
  protected onUpdate(): void { /* live geometry */ }
  dispose(): void { this._lines.geometry.dispose(); this._material.dispose(); super.dispose() }
}
