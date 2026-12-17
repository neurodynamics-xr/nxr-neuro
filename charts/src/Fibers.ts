import { LineSegments, LineBasicNodeMaterial, Line2NodeMaterial, BufferGeometry, BufferAttribute, StorageBufferAttribute, AdditiveBlending, NormalBlending, Color } from 'three/webgpu'
// @ts-ignore — the addon ships JS without types in this build
import { LineSegments2 } from 'three/addons/lines/webgpu/LineSegments2.js'
// @ts-ignore
import { LineSegmentsGeometry } from 'three/addons/lines/LineSegmentsGeometry.js'
import type { Timepoint } from './field/source'
/* eslint-disable @typescript-eslint/no-explicit-any */
// @ts-ignore — three/tsl runtime types are looser than the build-time export
import { Fn, attribute, storage, vec3, vec4, float, clamp, int, uniform, step } from 'three/tsl'

import { Drawable } from './Drawable'
import type { Axes } from './Axes'
import type { Limits, Bounds } from './limits'
import { colormapRowOrNull, createColormapSampler } from './colormap-node'
import type { LegendEntry } from './AxesLegend'
import { destroyStorageAttribute } from './vertex-mask'
import { touch } from './GraphicsObject'

/** How the bundle is colored: a neutral structural color, a scalar FIELD → colormap, its local DIRECTION (|x| |y| |z| of the
 *  tangent as red, green, blue — the tractography convention; a property of the geometry, computed once from the points), or one
 *  given colour a POINT (`colors`: the caller's encoding, e.g. a signed flow's direction and strength). */
export type FiberColorMode = 'neutral' | 'field' | 'direction' | 'vertex'

/** Segment endpoint-pair indices for LineSegments — fiber `f` included iff
 *  `f % stride === 0`; each kept fiber contributes nPoints-1 segments (density lives
 *  entirely in the index, so changing it never rebuilds the geometry). */
function buildFiberIndex(nPoints: number, nFibers: number, stride: number): Uint32Array {
  const s = Math.max(1, Math.floor(stride))
  let kept = 0
  for (let f = 0; f < nFibers; f += s) kept++
  const segs = Math.max(0, nPoints - 1)
  const index = new Uint32Array(kept * segs * 2)
  let w = 0
  for (let f = 0; f < nFibers; f += s) {
    const base = f * nPoints
    for (let p = 0; p < nPoints - 1; p++) { index[w++] = base + p; index[w++] = base + p + 1 }
  }
  return index
}

/** The same index over an explicit FIBRE LIST (a subset — a mask's fibres), every `stride`-th of it. */
function buildSubsetIndex(nPoints: number, ids: ArrayLike<number>, stride: number): Uint32Array {
  const s = Math.max(1, Math.floor(stride)), segs = Math.max(0, nPoints - 1)
  const index = new Uint32Array(Math.ceil(ids.length / s) * segs * 2)
  let w = 0
  for (let k = 0; k < ids.length; k += s) {
    const base = ids[k]! * nPoints
    for (let p = 0; p < nPoints - 1; p++) { index[w++] = base + p; index[w++] = base + p + 1 }
  }
  return index
}

/** WIDE LINES' segments: for each kept fibre (`ids`, or every fibre; every `stride`-th) its consecutive point pairs as segment ends
 *  (x0 y0 z0 x1 y1 z1 …) and the same ends' colours from `colors` (one RGB a point) — what `LineSegmentsGeometry.setPositions/setColors` take. */
export function wideSegments(points: Float32Array, nPoints: number, colors: Float32Array, ids: ArrayLike<number> | null, stride = 1): { positions: Float32Array; colors: Float32Array } {
  const nF = points.length / (nPoints * 3), s = Math.max(1, Math.floor(stride)), segs = Math.max(0, nPoints - 1)
  const list: number[] = []
  if (ids) for (let k = 0; k < ids.length; k += s) list.push(ids[k]!)
  else for (let f = 0; f < nF; f += s) list.push(f)
  const pos = new Float32Array(list.length * segs * 6), col = new Float32Array(list.length * segs * 6)
  let w = 0
  for (const f of list) for (let p = 0; p < segs; p++) {
    const a = 3 * (f * nPoints + p), b = a + 3
    for (let k = 0; k < 3; k++) { pos[w + k] = points[a + k]!; pos[w + 3 + k] = points[b + k]!; col[w + k] = colors[a + k]!; col[w + 3 + k] = colors[b + k]! }
    w += 6
  }
  return { positions: pos, colors: col }
}

/** density (0..1) → integer stride. */
function densityToStride(d: number): number {
  return Math.max(1, Math.round(1 / Math.min(1, Math.max(0.0001, d))))
}

export interface FibersOptions {
  /** 'neutral' (default) = a single solid `color` (the structural view, like Surface's
   *  matte cortex); 'field' = the scalar → colormap (the data evolving on the bundle). */
  colorMode?: FiberColorMode
  /** Neutral solid color (structural view). Default a soft grey. */
  color?: string
  /** Scalar FIELD → colormap by fiber id. `[nFibers]` static, or `[scalarFrames × nFibers]`
   *  (row-major) to ANIMATE — the read is frame-indexed at `timepoint·nFibers + fiberId`,
   *  so advancing the clock recolors the bundle with ZERO re-upload (the Surface pattern). */
  scalar?: Float32Array
  /** Rows in `scalar` (= animation frames). >1 → time-animated. Default 1 (static). */
  scalarFrames?: number
  /** Frame-index uniform for the animated field. Defaults to the Figure clock. */
  timepoint?: Timepoint
  /** Value range the scalar spans (colormap normalize). Default [0,1]. */
  clim?: Limits
  /** Line opacity — a LIVE uniform (`fibers.opacity`). Default 0.6. */
  opacity?: number
  /** 'direction': which coordinate axis each of red, green, blue reads (default [0, 1, 2]: x y z). The tractography convention is
   *  red = left–right, green = anterior–posterior, blue = superior–inferior — in a frame with x anterior and y left (Brainstorm SCS)
   *  that is [1, 0, 2]. */
  directionAxes?: [number, number, number]
  /** Fraction of fibers rendered (0..1) via index stride — live via `fibers.setDensity`. Default 1. */
  density?: number
  /** Additive blending (density glow) — default true; false = normal alpha. */
  additive?: boolean
  /** 'vertex': one RGB (0..1) a point, `[nFibers·nPoints × 3]`, the fibres' point order */
  colors?: Float32Array
  /** 'vertex' only: the line WIDTH in screen pixels (default 1: plain 1-px lines). Above 1 the fibres are drawn as screen-facing quads (three's
   *  `LineSegments2`), the width scaled with a capture's pixel scale; their opacity is fixed at construction. */
  width?: number
}

/**
 * Fibers — a tractography bundle as a COORDINATE SYSTEM of 3D polylines (an indexed
 * `LineSegments`, plain 1px `LineBasicNodeMaterial`), the curve analogue of `Surface`.
 * Like Surface it defaults to a neutral structural color; a scalar FIELD (from a compute
 * pass) evolves ON it, read per fiber (`storage.element(frame·nFibers + aFiberId)`) →
 * colormap, animated by the shared clock with zero re-upload. (Direction/curvature-style
 * *structural* coloring is a separate concern — a property of the geometry, not a field —
 * and isn't a color mode here.) The `[nFibers × nPoints × 3]` points are `Traces`'s
 * channels×samples; density is a pure index-stride subsample. Drop it in a `projection:'3d'`
 * (orbit) axes.
 */
export class Fibers extends Drawable {
  private readonly _material: LineBasicNodeMaterial
  private readonly _geo: BufferGeometry
  private readonly _nPoints: number
  private readonly _nFibers: number
  private readonly _scalar: StorageBufferAttribute | null
  private readonly _scalarFrames: number
  private readonly _tp: any
  private readonly _color: Color
  private readonly _xExtent: Limits
  private readonly _yExtent: Limits
  private readonly _zExtent: Limits
  private readonly _opacityU: any
  private _mode: FiberColorMode
  private _lastKey = ''
  private readonly _climU: [any, any]
  private _density: number
  private _subset: ArrayLike<number> | null = null
  /** Density or subset changed since the index was built — rebuilt ONCE at the next update, however many setters ran. */
  #indexDirty = false
  /** wide lines (`width` > 1): the LineSegments2, its width in px, the capture's pixel scale, and what its segments are built from */
  private readonly _wide: { lines: any; width: number; px: number; points: Float32Array; colors: Float32Array } | null
  /** Live opacity uniform — set `.value`. */
  readonly opacity: any
  /** 'field': a live GATE uniform on the normalised value (0..1) — a fiber below it is not drawn (`.value`; 0, the default, draws all) */
  readonly gate: any

  constructor(axes: Axes, points: Float32Array, nPoints: number, opts: FibersOptions = {}) {
    const nFibers = points.length / (nPoints * 3)
    const nVerts = nFibers * nPoints

    const material = new LineBasicNodeMaterial()
    material.transparent = true
    material.depthWrite = false
    material.blending = (opts.additive ?? true) ? AdditiveBlending : NormalBlending

    // Geometry: shared vertices (indexed), fiber-major. Only position + fiber id — the
    // per-fiber field is addressed by aFiberId; point-along-fiber is derivable from
    // vertexIndex (= f·nPoints + p) if a per-point field is ever needed.
    const aFiberId = new Float32Array(nVerts)
    for (let f = 0; f < nFibers; f++) for (let p = 0; p < nPoints; p++) aFiberId[f * nPoints + p] = f
    const index = buildFiberIndex(nPoints, nFibers, densityToStride(opts.density ?? 1))

    /* THE LOCAL DIRECTION a point (the tangent through its neighbours along its fiber, |x| |y| |z|) — the 'direction' colour */
    /* only for the 'direction' colour: a full bundle (~1 M streamlines) would otherwise hold 12 bytes a point it never reads */
    const aDir = new Float32Array(opts.colorMode === 'direction' ? nVerts * 3 : 0), ax = opts.directionAxes ?? [0, 1, 2]
    if (opts.colorMode === 'direction') for (let f = 0; f < nFibers; f++) for (let p = 0; p < nPoints; p++) {
      const a = f * nPoints + Math.max(0, p - 1), b = f * nPoints + Math.min(nPoints - 1, p + 1), o = 3 * (f * nPoints + p)
      const dx = points[3 * b] - points[3 * a], dy = points[3 * b + 1] - points[3 * a + 1], dz = points[3 * b + 2] - points[3 * a + 2]
      const m = Math.hypot(dx, dy, dz) || 1
      const d = [Math.abs(dx) / m, Math.abs(dy) / m, Math.abs(dz) / m]
      aDir[o] = d[ax[0]]; aDir[o + 1] = d[ax[1]]; aDir[o + 2] = d[ax[2]]
    }
    const geo = new BufferGeometry()
    geo.setAttribute('position', new BufferAttribute(points, 3))
    geo.setAttribute('aFiberId', new BufferAttribute(aFiberId, 1))
    if (opts.colorMode === 'direction') geo.setAttribute('aDir', new BufferAttribute(aDir, 3))
    if (opts.colorMode === 'vertex') {
      if (!opts.colors || opts.colors.length !== nVerts * 3) throw new Error(`Fibers: 'vertex' colour needs colors of ${nVerts * 3} values (one RGB a point)`)
      geo.setAttribute('aRgb', new BufferAttribute(opts.colors, 3))
    }
    geo.setIndex(new BufferAttribute(index, 1))

    /* WIDE: the 'vertex' colours on screen-facing quads (its own material and geometry, built from the kept fibres at each reindex) */
    const wide = opts.colorMode === 'vertex' && (opts.width ?? 1) > 1
    let mesh: any
    if (wide) {
      /* TRANSPARENT, in the drawables' order (over a grey context added before it). A transparent Line2NodeMaterial composites itself with
         the opaque pass's snapshot (its `outputNode`, three 0.183) and so ignores whatever transparent was drawn under it, or, opaque, it is
         drawn before every transparent drawable and covered by them: its output node is pinned to the default so it blends normally */
      const m = new Line2NodeMaterial({ vertexColors: true, transparent: true, opacity: opts.opacity ?? 0.6 } as any)
      ;(m as any).linewidth = opts.width!; m.depthWrite = false; m.depthTest = true; m.blending = NormalBlending
      Object.defineProperty(m, 'outputNode', { get: () => null, set: () => {} })
      mesh = new LineSegments2(new LineSegmentsGeometry(), m)
    } else mesh = new LineSegments(geo, material)
    mesh.frustumCulled = false
    super(axes, mesh)

    // `mesh` is not held here — `super(axes, mesh)` above already owns it.
    this._material = material; this._geo = geo
    this._wide = wide ? { lines: mesh, width: opts.width!, px: 1, points, colors: opts.colors! } : null
    if (wide) this.#indexDirty = true
    this._nPoints = nPoints; this._nFibers = nFibers
    this._scalar = opts.scalar ? new StorageBufferAttribute(opts.scalar, 1) : null
    this._scalarFrames = Math.max(1, opts.scalarFrames ?? 1)
    this._tp = opts.timepoint ?? axes.figure.clock.cellUniform
    this._clim = opts.clim ?? [0, 1]
    this._climU = [(uniform as any)(this._clim[0]), (uniform as any)(this._clim[1])]
    this._density = opts.density ?? 1
    this._color = new Color(opts.color ?? '#c9ccd6')
    this._mode = opts.colorMode ?? 'neutral'
    this._opacityU = (uniform as any)(opts.opacity ?? 0.6)
    this.opacity = this._opacityU
    this.gate = (uniform as any)(0)

    // Bounds — the points extent (subsampled scan) frames the orbit cube.
    let x0 = Infinity, x1 = -Infinity, y0 = Infinity, y1 = -Infinity, z0 = Infinity, z1 = -Infinity
    for (let i = 0; i < points.length; i += 3 * 30) {
      const x = points[i], y = points[i + 1], z = points[i + 2]
      if (x < x0) x0 = x; if (x > x1) x1 = x; if (y < y0) y0 = y; if (y > y1) y1 = y; if (z < z0) z0 = z; if (z > z1) z1 = z
    }
    this._xExtent = [x0, x1]; this._yExtent = [y0, y1]; this._zExtent = [z0, z1]
    this.invalidate()
  }

  dataBounds(): Bounds { return { xlim: this._xExtent, ylim: this._yExtent, zlim: this._zExtent } }

  /** the key of the field: the scalar in the colormap over its range, when the host names it (`legend`); a neutral, direction or vertex colouring keys nothing */
  legendEntry(): LegendEntry | null {
    return this.legend && this.visible && this._mode === 'field' ? { title: this.legend.title, unit: this.legend.unit, clim: [this._clim[0], this._clim[1]], colormap: this.effectiveColormap() } : null
  }

  /** Swap between 'neutral' (structural color) and 'field' (scalar → colormap). */
  get colorMode(): FiberColorMode { return this._mode }
  set colorMode(m: FiberColorMode) {
    if (m === 'direction' && !this._geo.getAttribute('aDir')) throw new Error("Fibers: 'direction' colour needs colorMode:'direction' at construction (its tangent attribute is not built otherwise)")
    if (m === 'vertex' && !this._geo.getAttribute('aRgb')) throw new Error("Fibers: 'vertex' colour needs colorMode:'vertex' and colors at construction")
    this._mode = m; this.invalidate() }

  /** Fraction of fibers rendered (0..1) — rebuilds only the index buffer, at the next update. */
  setDensity(d: number): void { this._density = d; this.#indexDirty = true; this.invalidate() }

  /** Only these FIBRES drawn (ids into the bundle — a mask's fibres), the density a stride over them; null: every fibre. Rebuilds
   *  only the index buffer, at the next update — so `showFibers` then `setDensity` build it once. */
  showFibers(ids: ArrayLike<number> | null): void { this._subset = ids; this.#indexDirty = true; this.invalidate() }

  /** Write the index IN PLACE when it fits the buffer already on the device (a ranged upload, the draw range trimmed); only a
   *  larger one allocates, and the old buffer is destroyed rather than left to the GC. */
  #reindex(): void {
    this.#indexDirty = false
    const stride = densityToStride(this._density)
    if (this._wide) {
      const w = this._wide, seg = wideSegments(w.points, this._nPoints, w.colors, this._subset, stride)
      w.lines.geometry.dispose()
      const g = new LineSegmentsGeometry(); g.setPositions(seg.positions); g.setColors(seg.colors)
      w.lines.geometry = g; w.lines.visible = seg.positions.length > 0
      return
    }
    const next = this._subset ? buildSubsetIndex(this._nPoints, this._subset, stride) : buildFiberIndex(this._nPoints, this._nFibers, stride)
    const cur = this._geo.index
    if (cur && next.length <= cur.array.length) {
      ;(cur.array as Uint32Array).set(next)
      cur.clearUpdateRanges(); cur.addUpdateRange(0, next.length); cur.needsUpdate = true
    } else {
      this._geo.setIndex(new BufferAttribute(next, 1))
      destroyStorageAttribute(this.axes.figure.renderer, cur)
    }
    this._geo.setDrawRange(0, next.length)
  }

  /** New values of the per-fibre FIELD (the same length as the `scalar` given) — a buffer write, never a rebuild: a field that
   *  follows the clock (an activation read at the playhead) is written each frame. */
  setScalar(values: ArrayLike<number>): void {
    if (!this._scalar) throw new Error('Fibers.setScalar: the bundle was made without a scalar field')
    ;(this._scalar.array as Float32Array).set(values as Float32Array)
    this._scalar.needsUpdate = true; touch()
  }

  /** the per-fibre FIELD's buffer (null: made without one) — a compute pass may write it on the device (a field gathered from a surface
   *  buffer at the fibres' ends), the colour reading it the same frame; `scalarCount` its length */
  get scalarAttribute(): StorageBufferAttribute | null { return this._scalar }
  get scalarCount(): number { return this._scalarFrames * this._nFibers }

  /** the range is two uniforms — a write, never a rebuild */
  protected onClimChanged(): void { this._climU[0].value = this._clim[0]; this._climU[1].value = this._clim[1] }

  /** a wide line's width is in device pixels: a k× capture draws it k× */
  override setPixelScale(k: number): void {
    if (!this._wide) return
    this._wide.px = Math.max(0.01, k); this._wide.lines.material.linewidth = this._wide.width * this._wide.px; this.invalidate()
  }

  protected onUpdate(): void {
    if (this.#indexDirty) this.#reindex()
    if (this._wide) return                                   // its colours are the segments' own
    const field = this._mode === 'field' && this._scalar !== null
    const key = field ? `field:${this.effectiveColormap()}` : this._mode === 'direction' || this._mode === 'vertex' ? this._mode : 'neutral'
    if (key === this._lastKey) return
    this._lastKey = key
    const op = this._opacityU
    this._material.colorNode = (Fn as any)(() => {
      if (this._mode === 'direction') return vec4((attribute as any)('aDir', 'vec3'), op)   // the tangent's |x| |y| |z|
      if (this._mode === 'vertex') return vec4((attribute as any)('aRgb', 'vec3'), op)      // the caller's colour a point
      if (!field) {                                          // neutral structural color
        const c = this._color
        return vec4(float(c.r), float(c.g), float(c.b), op)
      }
      // per-fiber FIELD, frame-indexed: idx = frame·nFibers + fiberId (frames=1 → static).
      const total = this._scalarFrames * this._nFibers
      const fid = int((attribute as any)('aFiberId', 'float'))
      const idx = int(this._tp).mul(int(this._nFibers)).add(fid)
      const s = (storage as any)(this._scalar, 'float', total).toReadOnly().element(idx)
      const [d0, d1] = this._climU
      const sn = clamp(s.sub(d0).div(d1.sub(d0).max(1e-30)), float(0), float(1))
      const row = colormapRowOrNull(this.effectiveColormap())
      const rgb = row === null ? vec3(sn) : (createColormapSampler('default').sample(sn, row) as any).xyz
      return vec4(rgb, op.mul(step(this.gate, sn)))   // below the gate: transparent
    })()
    this._material.needsUpdate = true
  }

  dispose(): void {
    destroyStorageAttribute(this.axes.figure.renderer, this._scalar)
    if (this._wide) { this._wide.lines.geometry.dispose(); this._wide.lines.material.dispose() }
    this._material.dispose(); this._geo.dispose(); super.dispose()
  }
}


export interface ChevronOptions {
  /** Arc-length between chevrons along a streamline, in mm. Default 15. */
  spacingMm?: number
  /** Chevron length (tip to wing end) in mm — small and fixed, whatever the zoom. Default 1.2. */
  sizeMm?: number
  /** The points' unit in metres per unit (1 = metres, 0.001 = mm). Default 1: points in metres. */
  metresPerUnit?: number
  /** Wing half-width as a fraction of the chevron's length: 0.25 (default) a closed, acute tip; 0.5 a wide open one. */
  openness?: number
  /** One solid colour (default a mid grey) — ignored when `scalar` or `colors` is given. */
  color?: string
  opacity?: number
  /** THE LINE'S OWN COLOUR: the same per-fibre scalar the fibres were coloured by (`[nFibers]`), read through `clim` and the drawable's
   *  `colormap` exactly as `Fibers` does, so a notch is the colour of the line it sits on (no outline that blackens the bundle). */
  scalar?: Float32Array
  clim?: Limits
  /** ONE RGB A POINT of the fibres (`[nFibers·nPoints × 3]`, the same array a 'vertex' `Fibers` is drawn with): each notch takes the colour
   *  of the fibre's point nearest its tip, so it is the line's own colour there. Wins over `scalar` and `color`. */
  colors?: Float32Array
}

/** Chevron notches along directed streamlines: for each fibre `f` with `sign[f]` ≠ 0, a tip every `spacingMm` of arc length (first at
 *  half a spacing, so short fibres still carry one), pointing along the fibre for sign > 0 and against it for sign < 0. A chevron is
 *  four wing segments (two crossed planes), so it reads from any view; each wing ends `openness · sizeMm` off the axis. Pure geometry:
 *  returns LineSegments vertex positions; `fibre`, when given, receives the source fibre of each tip's 8 vertices, and `vertex` the fibre's
 *  point nearest the tip (an index into the points, for the line's own colour there). */
export function chevronSegments(points: Float32Array, nPoints: number, sign: ArrayLike<number>, o: ChevronOptions, fibre?: number[], vertex?: number[]): Float32Array {
  const u = 1 / (o.metresPerUnit ?? 1) / 1000          // mm → points' units
  const gap = (o.spacingMm ?? 15) * u, L = (o.sizeMm ?? 1.2) * u, open = o.openness ?? 0.25
  if (!(gap > 0) || !(L > 0)) throw new Error('chevronSegments: spacingMm and sizeMm must be positive')
  if (!(open > 0)) throw new Error('chevronSegments: openness must be positive')
  const out: number[] = []
  const emit = (px: number, py: number, pz: number, tx: number, ty: number, tz: number, s: number, f: number, v: number) => {
    // wing axes: two unit vectors perpendicular to the tangent
    let ax = 0, ay = 0, az = 1; if (Math.abs(tz) > 0.9) { ax = 1; az = 0 }
    let n1x = ty * az - tz * ay, n1y = tz * ax - tx * az, n1z = tx * ay - ty * ax
    const m1 = Math.hypot(n1x, n1y, n1z) || 1; n1x /= m1; n1y /= m1; n1z /= m1
    const n2x = ty * n1z - tz * n1y, n2y = tz * n1x - tx * n1z, n2z = tx * n1y - ty * n1x
    const bx = px - s * tx * L, by = py - s * ty * L, bz = pz - s * tz * L, w = open * L
    for (const [qx, qy, qz] of [[n1x, n1y, n1z], [-n1x, -n1y, -n1z], [n2x, n2y, n2z], [-n2x, -n2y, -n2z]] as const) {
      out.push(px, py, pz, bx + qx * w, by + qy * w, bz + qz * w)
      if (fibre) fibre.push(f, f)
      if (vertex) vertex.push(v, v)
    }
  }
  for (let f = 0; f < sign.length; f++) {
    const s = Math.sign(sign[f]!); if (!s || !Number.isFinite(s)) continue
    let carried = 0, next = gap / 2
    for (let p = 1; p < nPoints; p++) {
      const a = 3 * (f * nPoints + p - 1), b = a + 3
      const dx = points[b]! - points[a]!, dy = points[b + 1]! - points[a + 1]!, dz = points[b + 2]! - points[a + 2]!, len = Math.hypot(dx, dy, dz)
      if (!len) continue
      while (next <= carried + len) {
        const t = (next - carried) / len
        emit(points[a]! + dx * t, points[a + 1]! + dy * t, points[a + 2]! + dz * t, dx / len, dy / len, dz / len, s, f, f * nPoints + (t < 0.5 ? p - 1 : p))
        next += gap
      }
      carried += len
    }
  }
  return Float32Array.from(out)
}

/** The chevron notches as a drawable of their own: one `LineSegments` with its own opacity and DEPTH TEST (on: a notch behind the
 *  cortex or a nearer surface is hidden like its fibre; depthWrite off like the fibres). Coloured as the line is — its point colours
 *  (`colors`), or its scalar (`scalar` · `clim` · `colormap`) — or one solid `color`. */
export class FiberChevrons extends Drawable {
  readonly count: number
  private readonly _material: LineBasicNodeMaterial
  private readonly _geo: BufferGeometry
  private readonly _scalar: StorageBufferAttribute | null
  private readonly _climU: [any, any]
  private readonly _nFibers: number
  private _lastKey = ''
  constructor(axes: Axes, points: Float32Array, nPoints: number, sign: ArrayLike<number>, opts: ChevronOptions = {}) {
    const ids: number[] = [], at: number[] = [], seg = chevronSegments(points, nPoints, sign, opts, ids, at)
    const material = new LineBasicNodeMaterial()
    material.transparent = true; material.depthWrite = false; material.depthTest = true; material.blending = NormalBlending
    const geo = new BufferGeometry(); geo.setAttribute('position', new BufferAttribute(seg, 3))
    geo.setAttribute('aFiberId', new BufferAttribute(Float32Array.from(ids), 1))
    if (opts.colors) geo.setAttribute('aRgb', new BufferAttribute(chevronColours(opts.colors, at), 3))   // the line's own colour at each tip
    const mesh = new LineSegments(geo, material); mesh.frustumCulled = false
    super(axes, mesh)
    this._material = material; this._geo = geo
    this._nFibers = points.length / (nPoints * 3)
    this._scalar = opts.scalar ? new StorageBufferAttribute(opts.scalar, 1) : null
    this._clim = opts.clim ?? [0, 1]
    this._climU = [(uniform as any)(this._clim[0]), (uniform as any)(this._clim[1])]
    this._color = new Color(opts.color ?? '#808080'); this._opacity = opts.opacity ?? 0.9
    this.count = seg.length / 24
    this._rgb = !!opts.colors
    this.invalidate()
  }
  private readonly _color: Color
  private readonly _opacity: number
  private readonly _rgb: boolean
  dataBounds(): Bounds | null { return null }
  protected onClimChanged(): void { this._climU[0].value = this._clim[0]; this._climU[1].value = this._clim[1] }
  protected onUpdate(): void {
    const key = this._rgb ? 'vertex' : this._scalar ? `field:${this.effectiveColormap()}` : 'solid'
    if (key === this._lastKey) return
    this._lastKey = key
    const op = float(this._opacity)
    this._material.colorNode = (Fn as any)(() => {
      if (this._rgb) return vec4((attribute as any)('aRgb', 'vec3'), op)   // the line's own colour at the tip
      if (!this._scalar) { const c = this._color; return vec4(float(c.r), float(c.g), float(c.b), op) }
      const fid = int((attribute as any)('aFiberId', 'float'))
      const s = (storage as any)(this._scalar, 'float', this._nFibers).toReadOnly().element(fid)
      const [d0, d1] = this._climU
      const sn = clamp(s.sub(d0).div(d1.sub(d0).max(1e-30)), float(0), float(1))
      const row = colormapRowOrNull(this.effectiveColormap())
      const rgb = row === null ? vec3(sn) : (createColormapSampler('default').sample(sn, row) as any).xyz
      return vec4(rgb, op)
    })()
    this._material.needsUpdate = true
  }
  dispose(): void {
    destroyStorageAttribute(this.axes.figure.renderer, this._scalar)
    this._material.dispose(); this._geo.dispose(); super.dispose()
  }
}

/** The notches' colour a vertex: the line's point colour (`colors`, one RGB a point) at each notch vertex's point (`vertex`, from
 *  `chevronSegments`) — so a notch is exactly its line's colour where it sits. */
export function chevronColours(colors: Float32Array, vertex: ArrayLike<number>): Float32Array {
  const out = new Float32Array(vertex.length * 3)
  for (let i = 0; i < vertex.length; i++) { const v = 3 * vertex[i]!; out[3 * i] = colors[v]!; out[3 * i + 1] = colors[v + 1]!; out[3 * i + 2] = colors[v + 2]! }
  return out
}
