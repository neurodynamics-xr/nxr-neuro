import { Mesh, NodeMaterial, BoxGeometry, BackSide, Vector2, Vector3, Vector4, Matrix4 } from 'three/webgpu'
/* eslint-disable @typescript-eslint/no-explicit-any */
// @ts-ignore — three/tsl runtime types are looser than the build-time export
import { Fn, float, int, vec3, vec4, uint, uniform, mat3, floor, clamp, min, max, mix, abs, dot, select, normalize, cameraPosition, cameraProjectionMatrix, cameraViewMatrix, positionWorld, Loop, If, Break, Discard } from 'three/tsl'

import { Drawable } from './Drawable'
import type { Axes } from './Axes'
import { gridPlacement, type GridPlacement } from './placement/gridPlacement'
import { resolveField, type FieldSource, type ResolvedField , type Timepoint } from './field/source'
import type { Limits, Bounds } from './limits'
import { colormapRowOrNull, createColormapSampler } from './colormap-node'
import { sampleVolume, withVoidValue, type VolumeSeams } from './volumeSample'
export type { VolumeSeams, VolumeGrid } from './volumeSample'

/**
 * HOW A RAY BECOMES A PIXEL.
 *   density   emission–absorption: every step adds its colour at an opacity ∝ its value (a cloud)
 *   mip       the ray's MAXIMUM, colormapped — what is brightest along it, opaque where anything is above the range's floor
 *   iso       ISOSURFACES: where the ray CROSSES a threshold, a shaded shell in the colormap's colour for that value; up to
 *             four nested, composited front to back at `opacity` (1: the first shell hit is all that shows)
 *   slices    THREE PLANES, one across each axis of the lattice at `slices` (the placement's coordinates; live, so a plane moves with a write):
 *             the nearest plane the ray meets inside the box, its voxel read whole and colormapped, OPAQUE and at its own depth, so a
 *             surface in the same axes is hidden behind a plane and shows in front of it. A plane outside the box is not drawn, nor a
 *             value below the range's floor (see-through: the planes behind show there).
 */
export type VolumeStyle = 'density' | 'mip' | 'iso' | 'slices'
/** What a void voxel (not a number) reads as by default: the lowest finite 32-bit float, below every range and every threshold (a finite value: the GPU compares it). */
export const VOID_VALUE = -3.4028234663852886e38
/** Up to this many iso thresholds — nested shells (a uniform vec4). */
export const ISO_MAX = 4

/** Resolve a colormap NAME → atlas row, or null (→ grayscale). */
/** Hard cap on raymarch steps (the Loop bound must be a constant; `steps` breaks early). */
const STEPS_MAX = 192

export interface VolumeOptions {
  /**
   * `[depth, height, width]` — the DATA's own order, matching the documented
   * `[frames × D × H × W]` layout and the shader's `iz·(H·W) + iy·W + ix`.
   *
   * The positional form this replaces took `(W, H, D)` — the REVERSE of the layout
   * its own doc comment states. A caller with a `[D][H][W]` array had to hand the
   * three numbers over backwards, and nothing said so.
   */
  shape?: readonly [depth: number, height: number, width: number]
  xExtent?: Limits
  yExtent?: Limits
  zExtent?: Limits
  /** Value range the buffer's floats span (colormap + opacity normalize). Default [0,1]. */
  clim?: Limits
  /** Per-step opacity multiplier — a LIVE uniform (`volume.density.value`). Default 0.14. */
  density?: number
  /** Raymarch step count — a LIVE uniform (`volume.steps.value`). Default 96 (≤192). */
  steps?: number
  /** Frame-index uniform — which volume of the stacked buffer to read. Defaults to the
   *  Figure clock's shared `cellUniform`, so it animates in lock-step. */
  timepoint?: Timepoint
  /** How a ray becomes a pixel (default `density`). Structural: a change rebuilds the raymarch. */
  style?: VolumeStyle
  /** The iso shells: thresholds in VALUE units (≤ `ISO_MAX`), and their opacity — live uniforms. */
  iso?: { thresholds: readonly number[]; opacity?: number }
  /** Read the eight voxels around a point, weighted (trilinear) — always in `iso` (a surface needs a continuous field);
   *  default off otherwise (a voxel read whole). Structural. */
  interpolate?: boolean
  /** Voxel indices along an axis that are NOT neighbours (`volumeSample.ts`): an interpolated read never crosses one — the plane
   *  between two components of a union axis. Structural. */
  seams?: VolumeSeams
  /** `slices` style: the three planes' places, [x, y, z] in the placement's coordinates (default the box's centre) — a live uniform (`setSlices`). */
  slices?: readonly [number, number, number]
  /** What a voxel that is not a number (NaN: a field read outside the conductor) reads as, in a `Float32Array` given as the values. Default: `VOID_VALUE`, the lowest
   *  finite float, below every range: such a voxel is see-through on a plane of `slices` (below the floor), adds nothing in `density`, is never drawn in `mip`, and is
   *  below every threshold of `iso`, so a shell closes on the edge of the defined region instead of being cut ragged by cells the GPU cannot compare. A GPU buffer is
   *  read as it is: make it finite where it is written. */
  voidValue?: number
  /** The value range the axes' colorbar states while this volume is drawn (`[lo, hi]`, read by `Axes.colorbarClim` as `PathLines` and `Surface` are). Default none: the
   *  volume adds no colorbar of its own, which is right where another layer states the range. */
  colorKey?: Limits | null
}

/**
 * Volume — the 3D Image: a scalar field `[frames × D × H × W]` in an EXTERNAL GPU
 * storage buffer (arrangement 1), raymarched through a box at the data extents. The
 * fragment casts a ray from the camera, slab-intersects the data cube, and marches
 * front-to-back, reading the buffer READ-ONLY at
 * `timepoint*D*H*W + iz*H*W + iy*W + ix` per step, colormapping the scalar and
 * accumulating emission·absorption. `timepoint`/`density`/`steps` are live uniforms →
 * advancing the clock re-renders the next volume with ZERO re-upload (a static volume
 * is the 1-frame case). The 3D counterpart of `Image`; drop it in a `projection:'3d'`
 * (orbit) axes.
 */
export class Volume extends Drawable {
  /** the read rule the raymarch implements, on the CPU — the oracle a GPU check is held to (`volumeSample.ts`) */
  static readonly sample = sampleVolume

  private readonly _material: NodeMaterial
  private readonly _mesh: Mesh
  /** The voxel lattice. Share it with anything drawn in the same volume — a slice,
   *  a glyph field — so they address ONE grid rather than two that agree by hand. */
  readonly placement: GridPlacement
  /** the inverse of the placement's placement as a uniform: the ray in the placement's coordinates */
  private readonly _fromWorld: any
  private readonly _field: ResolvedField
  private readonly _W: number
  private readonly _H: number
  private readonly _D: number
  private readonly _tp: any
  /** The value range as a LIVE uniform (x lo, y hi): a new clim is a uniform write, never a rebuild — so a range that follows
   *  the data (a percentile of what is in view) costs nothing per frame. It used to be baked into the node, and `setClim`
   *  changed nothing: the rebuild guard only watched the colormap. */
  private readonly _climU: any
  /** The colormap's atlas ROW as a live uniform — every named map in a loaded library is one row of one texture, so a new map
   *  is a coordinate, not new code (`Surface`'s rule). */
  private readonly _rowU: any
  /** What the node graph was built for — the atlas present or not, the style, the read (the structural three). */
  private _built: string | null = null
  private _style: VolumeStyle
  private readonly _interpolate: boolean
  private readonly _seams: VolumeSeams
  /** The iso thresholds (value units), how many are in use, their opacity — live. */
  private readonly _isoU: any
  private readonly _isoN: any
  private readonly _isoA: any
  /** Live per-step opacity uniform — set `.value` to make the volume denser/thinner. */
  readonly density: any
  /** Live raymarch step-count uniform (≤ STEPS_MAX). */
  readonly steps: any
  /** `slices` style: the three planes' places in the placement's coordinates (x, y, z), a live uniform */
  readonly slices: any
  private readonly _toWorldU: any

  /** `W`/`H`/`D` OR a `GridPlacement` — the voxel lattice, said two ways. Shape alone
   *  is unambiguous for a volume, so the dimensions INFER a lattice. */
  constructor(axes: Axes, values: FieldSource, opts: VolumeOptions & { shape: readonly [number, number, number] })
  constructor(axes: Axes, values: FieldSource, placement: GridPlacement, opts?: VolumeOptions)
  constructor(
    axes: Axes,
    values: FieldSource,
    a: GridPlacement | (VolumeOptions & { shape: readonly [number, number, number] }),
    b?: VolumeOptions,
  ) {
    const fromPlacement = 'positionAt' in a
    const opts: VolumeOptions = (fromPlacement ? b : a as VolumeOptions) ?? {}
    const g = a as GridPlacement
    // A lattice is fastest-first (nx, ny, nz); the data is [depth, height, width].
    const [W, H, D] = fromPlacement
      ? [g.shape[0], g.shape[1], g.shape[2]]
      : [opts.shape![2], opts.shape![1], opts.shape![0]]
    const xExtent = fromPlacement ? g.extents[0] : (opts.xExtent ?? [0, W])
    const yExtent = fromPlacement ? g.extents[1] : (opts.yExtent ?? [0, H])
    const zExtent = fromPlacement ? g.extents[2] : (opts.zExtent ?? [0, D])
    const placement = fromPlacement
      ? g
      : gridPlacement({ nx: W, ny: H, nz: D, x: xExtent, y: yExtent, z: zExtent })
    const [x0, x1] = xExtent, [y0, y1] = yExtent, [z0, z1] = zExtent

    const material = new NodeMaterial()
    material.side = BackSide            // fragment runs on the far faces → march toward them
    material.transparent = true
    material.depthWrite = false
    // depth-tested against what is opaque in the axes: a surface inside the lattice (a cortex in its T1) is not painted over by the march
    // shortcut: the ray is not stopped at the surface, so the volume in front of it is dropped too; a march ended at the scene's depth would keep it
    material.depthTest = true

    // A box sized to the extents, positioned at the cube center — the mesh transform
    // maps it into world space, so `positionWorld` is the true data-space entry point.
    const geo = new BoxGeometry(x1 - x0, y1 - y0, z1 - z0)
    const mesh = new Mesh(geo, material)
    const toWorld = new Matrix4()     // where the placement places the lattice (`GridPlacement.toWorld`, made by `latticeToWorld`); else the placement's coordinates are the world's
    if (placement.toWorld) toWorld.set(...(placement.toWorld as [number, number, number, number, number, number, number, number, number, number, number, number, number, number, number, number]))
    mesh.matrixAutoUpdate = false
    mesh.matrix.copy(toWorld).multiply(new Matrix4().makeTranslation((x0 + x1) / 2, (y0 + y1) / 2, (z0 + z1) / 2))
    mesh.matrixWorldNeedsUpdate = true
    mesh.frustumCulled = false
    super(axes, mesh)

    this._material = material
    this._mesh = mesh
    this._fromWorld = (uniform as any)(toWorld.clone().invert())
    this._toWorldU = (uniform as any)(toWorld.clone())
    const centre: [number, number, number] = [(x0 + x1) / 2, (y0 + y1) / 2, (z0 + z1) / 2]
    this.slices = (uniform as any)(new Vector3(...(opts.slices ?? centre)))
    this.placement = placement
    this._clim = opts.clim ?? [0, 1]
    this._key = opts.colorKey ?? null
    this._field = this.own(resolveField(values instanceof Float32Array ? withVoidValue(values, opts.voidValue ?? VOID_VALUE) : values, 'float'))
    this._W = W; this._H = H; this._D = D
    this._tp = typeof opts.timepoint === 'number'
      ? (uniform as any)(opts.timepoint)          // static: a fixed volume, off the clock (as every drawable takes it)
      : (opts.timepoint ?? axes.figure.clock.cellUniform)
    this.density = (uniform as any)(opts.density ?? 0.14)
    this.steps = (uniform as any)(opts.steps ?? 96)
    this._climU = (uniform as any)(new Vector2(this._clim[0], this._clim[1]))
    this._rowU = (uniform as any)(0)
    this._style = opts.style ?? 'density'
    this._interpolate = opts.interpolate ?? false
    this._seams = opts.seams ?? {}
    this._isoU = (uniform as any)(new Vector4(0, 0, 0, 0))
    this._isoN = (uniform as any)(0)
    this._isoA = (uniform as any)(1)
    if (opts.iso) this.setIso(opts.iso)
    this.invalidate()
  }

  private _key: Limits | null = null
  /** the range the colorbar states, while the volume is visible; null: it states none */
  override colorKey(): Limits | null { return this._key && this.visible ? this._key : null }
  /** replace the colorbar's range (null: none) */
  setColorKey(key: Limits | null): void { this._key = key; this.invalidate() }
  dataBounds(): Bounds { return this.placement.bounds() }   // the lattice's box where its placement places it

  /** The range is a uniform — a write, never a rebuild (`Drawable.onClimChanged`). */
  protected onClimChanged(): void { this._climU.value.set(this._clim[0], this._clim[1]) }

  /** The colormap's row, and the node graph's STRUCTURE: rebuilt only when the atlas arrives or leaves (with none there is no
   *  sampler, and the volume draws in grey until it loads). A new map, a new range, a new timepoint, density or step count is a
   *  uniform write. */
  get colormapRow(): number { return this._rowU.value }
  get style(): VolumeStyle { return this._style }
  /** The iso thresholds in use (value units) and their opacity. */
  get iso(): { thresholds: number[]; opacity: number } {
    const v = this._isoU.value as Vector4
    return { thresholds: [v.x, v.y, v.z, v.w].slice(0, this._isoN.value), opacity: this._isoA.value }
  }
  /** `slices` style: move the planes (the placement's coordinates; one outside the box is hidden) — a uniform write, never a rebuild. */
  setSlices(at: readonly [number, number, number]): void { (this.slices.value as Vector3).set(at[0], at[1], at[2]) }
  /** How a ray becomes a pixel — structural: the raymarch is rebuilt. */
  setStyle(style: VolumeStyle): void { if (style !== this._style) { this._style = style; this.invalidate() } }
  /** The iso shells — a uniform write, never a rebuild (a threshold follows a slider). */
  setIso(o: { thresholds: readonly number[]; opacity?: number }): void {
    const t = o.thresholds.slice(0, ISO_MAX)
    ;(this._isoU.value as Vector4).set(t[0] ?? 0, t[1] ?? 0, t[2] ?? 0, t[3] ?? 0)
    this._isoN.value = t.length
    if (o.opacity !== undefined) this._isoA.value = Math.min(1, Math.max(0, o.opacity))
  }
  protected onUpdate(): void {
    const row = colormapRowOrNull(this.effectiveColormap())
    if (row !== null) this._rowU.value = row
    const hasAtlas = row !== null
    const style = this._style, interp = style === 'iso' || this._interpolate
    const key = `${hasAtlas}|${style}|${interp}`
    if (key === this._built) return
    this._built = key
    const rowU = this._rowU, climU = this._climU, isoU = this._isoU, isoN = this._isoN, isoA = this._isoA
    const seams = this._seams
    const buf = this._field.node as any
    const W = this._W, H = this._H, D = this._D, tp = this._tp
    const e = this.placement.extents
    const [x0, x1] = e[0], [y0, y1] = e[1], [z0, z1] = e[2]
    const density = this.density, uSteps = this.steps, fromWorld = this._fromWorld, toWorldU = this._toWorldU, slicesU = this.slices
    const opaque = style === 'slices'
    this._material.transparent = !opaque
    this._material.depthWrite = opaque
    /** the nearest plane the ray meets inside the box where the value is at least the range's floor (below it the plane is see-through, as `mip`'s
     *  floor): its distance along the ray (3e38 when none) */
    const planesHit = (ro: any, rd: any, tN: any, tF: any, sampleAt: (q: any) => any): any => {
      const tHit: any = float(3.0e38).toVar()
      for (const k of ['x', 'y', 'z'] as const) {
        const t: any = slicesU[k].sub(ro[k]).div(rd[k]).toVar()
        If(t.greaterThanEqual(tN).and(t.lessThanEqual(tF)).and(t.lessThan(tHit)), () => {
          If(sampleAt(ro.add(rd.mul(t))).greaterThanEqual(climU.x), () => { tHit.assign(t) })
        })
      }
      return tHit
    }
    const rayOf = () => {
      const ro: any = fromWorld.mul(vec4(cameraPosition, 1)).xyz.toVar()
      const rd: any = normalize(mat3(fromWorld).mul(positionWorld.sub(cameraPosition))).toVar()
      const invR: any = vec3(1.0).div(rd)
      const t0: any = vec3(x0, y0, z0).sub(ro).mul(invR), t1: any = vec3(x1, y1, z1).sub(ro).mul(invR)
      const tmin: any = min(t0, t1), tmax: any = max(t0, t1)
      return { ro, rd, tN: max(max(max(tmin.x, tmin.y), tmin.z), float(0)), tF: min(min(tmax.x, tmax.y), tmax.z) }
    }

    /** THE READ at a point of the placement (made in the stage that calls it) */
    const readerOf = () => {
      const bmin: any = vec3(x0, y0, z0)
      const bmax: any = vec3(x1, y1, z1)
      const span: any = bmax.sub(bmin)
      const WHD = W * H * D

      /* THE READ (`volumeSample.ts`, its CPU twin and oracle): nearest, or trilinear within the point's segments — clamped at a
         seam as at the box's faces, so two components of a union axis are never blended */
      const voxel = (x: any, y: any, z: any): any => buf.element(int(tp.mul(WHD).add(z.mul(H * W)).add(y.mul(W)).add(x)))
      const taps = (u: any, n: number, cut: readonly number[] = []) => {
        const g: any = u.mul(n).sub(0.5)
        const i0: any = floor(g)
        const near: any = clamp(floor(u.mul(n)), float(0), float(n - 1))
        let lo: any = float(0), hi: any = float(n - 1)
        for (const k of [...cut].sort((a, b) => a - b)) lo = select(near.greaterThanEqual(float(k)), float(k), lo)
        for (const k of [...cut].sort((a, b) => b - a)) hi = select(near.lessThan(float(k)), float(k - 1), hi)
        return { a: clamp(i0, lo, hi), b: clamp(i0.add(1), lo, hi), f: clamp(g.sub(i0), float(0), float(1)) }
      }
      const sampleAt = (q: any): any => {
        const uvw: any = q.sub(bmin).div(span)
        if (!interp) {
          return voxel(clamp(floor(uvw.x.mul(W)), float(0), float(W - 1)), clamp(floor(uvw.y.mul(H)), float(0), float(H - 1)), clamp(floor(uvw.z.mul(D)), float(0), float(D - 1)))
        }
        const X = taps(uvw.x, W, seams.x), Y = taps(uvw.y, H, seams.y), Z = taps(uvw.z, D, seams.z)
        const lx = (y: any, z: any) => mix(voxel(X.a, y, z), voxel(X.b, y, z), X.f)
        const ly = (z: any) => mix(lx(Y.a, z), lx(Y.b, z), Y.f)
        return mix(ly(Z.a), ly(Z.b), Z.f)
      }
      return sampleAt
    }

    this._material.colorNode = (Fn as any)(() => {
      const bmin: any = vec3(x0, y0, z0)
      const bmax: any = vec3(x1, y1, z1)
      // the ray in the PLACEMENT's coordinates: the camera and the box's far face carried back by the inverse of toWorld
      const ro: any = fromWorld.mul(vec4(cameraPosition, 1)).xyz.toVar()
      const rd: any = normalize(mat3(fromWorld).mul(positionWorld.sub(cameraPosition))).toVar()

      // Slab intersection of the ray with the data cube → [tN, tF].
      const invR: any = vec3(1.0).div(rd)
      const t0: any = bmin.sub(ro).mul(invR)
      const t1: any = bmax.sub(ro).mul(invR)
      const tmin: any = min(t0, t1)
      const tmax: any = max(t0, t1)
      const tN: any = max(max(tmin.x, tmin.y), tmin.z).toVar()
      const tF: any = min(min(tmax.x, tmax.y), tmax.z).toVar()
      tN.assign(max(tN, float(0.0)))

      const acc: any = vec4(0).toVar()
      const N: any = uint(uSteps)
      const dt: any = tF.sub(tN).div(float(uSteps)).toVar()
      const p: any = ro.add(rd.mul(tN)).toVar()
      const span: any = bmax.sub(bmin)
      const sampleAt = readerOf()
      const norm = (v: any): any => clamp(v.sub(climU.x).div(max(climU.y.sub(climU.x), float(1e-30))), float(0), float(1))
      const colourOf = (t: any): any => (hasAtlas ? (createColormapSampler('default').sample(t, rowU) as any).xyz : vec3(t))

      if (style === 'slices') {
        // the ray's crossing of each plane (x = s.x, y = s.y, z = s.z), kept when it lies inside [tN, tF]; the nearest one drawn
        const tHit: any = planesHit(ro, rd, tN, tF, sampleAt)
        If(tHit.greaterThan(float(1.0e38)), () => { Discard() })
        acc.assign(vec4(colourOf(norm(sampleAt(ro.add(rd.mul(tHit))))), 1))
      } else if (style === 'density') {
        Loop(STEPS_MAX, ({ i }: { i: any }) => {
          If(uint(i).greaterThanEqual(N), () => { Break() })
          If(acc.a.greaterThanEqual(0.98), () => { Break() })
          const sn: any = norm(sampleAt(p))
          const a: any = clamp(sn.mul(density), float(0), float(1))           // per-step opacity
          acc.rgb.addAssign(acc.a.oneMinus().mul(a).mul(colourOf(sn)))        // front-to-back
          acc.a.addAssign(acc.a.oneMinus().mul(a))
          p.addAssign(rd.mul(dt))
        })
      } else if (style === 'mip') {
        const m: any = float(-3.0e38).toVar()
        Loop(STEPS_MAX, ({ i }: { i: any }) => {
          If(uint(i).greaterThanEqual(N), () => { Break() })
          m.assign(max(m, sampleAt(p)))
          p.addAssign(rd.mul(dt))
        })
        const sn: any = norm(m)
        acc.assign(vec4(colourOf(sn), select(m.greaterThan(climU.x), float(1), float(0))))
      } else {
        /* ISO: a crossing of threshold k between two steps is placed by linear interpolation between them; its normal is the
           field's gradient there (central differences, a voxel apart); shaded by a headlight (the ray itself) */
        const h: any = span.div(vec3(W, H, D))
        const prev: any = sampleAt(p).toVar()
        const thr = [isoU.x, isoU.y, isoU.z, isoU.w]
        Loop(STEPS_MAX, ({ i }: { i: any }) => {
          If(uint(i).greaterThanEqual(N), () => { Break() })
          If(acc.a.greaterThanEqual(0.98), () => { Break() })
          const q: any = p.add(rd.mul(dt))
          const cur: any = sampleAt(q).toVar()
          for (let k = 0; k < ISO_MAX; k++) {
            const t: any = thr[k]
            If(isoN.greaterThan(k).and(prev.sub(t).mul(cur.sub(t)).lessThanEqual(0)).and(cur.notEqual(prev)), () => {
              const fr: any = clamp(t.sub(prev).div(cur.sub(prev)), float(0), float(1))
              const ph: any = p.add(rd.mul(dt.mul(fr)))
              const gx: any = sampleAt(ph.add(vec3(h.x, 0, 0))).sub(sampleAt(ph.sub(vec3(h.x, 0, 0)))).div(h.x)
              const gy: any = sampleAt(ph.add(vec3(0, h.y, 0))).sub(sampleAt(ph.sub(vec3(0, h.y, 0)))).div(h.y)
              const gz: any = sampleAt(ph.add(vec3(0, 0, h.z))).sub(sampleAt(ph.sub(vec3(0, 0, h.z)))).div(h.z)
              const n: any = normalize(vec3(gx, gy, gz).add(vec3(1e-20, 0, 0)))
              const shade: any = float(0.25).add(float(0.75).mul(abs(dot(n, rd))))
              const a: any = isoA
              acc.rgb.addAssign(acc.a.oneMinus().mul(a).mul(colourOf(norm(t)).mul(shade)))
              acc.a.addAssign(acc.a.oneMinus().mul(a))
            })
          }
          prev.assign(cur)
          p.assign(q)
        })
      }

      return acc
    })()
    // the planes' own depth (a raymarch otherwise sits at the box's far face): recomputed in the depth node from the same ray
    this._material.depthNode = opaque ? (Fn as any)(() => {
      const { ro, rd, tN, tF } = rayOf()
      const tHit: any = planesHit(ro, rd, tN, tF, readerOf())
      const clip: any = cameraProjectionMatrix.mul(cameraViewMatrix.mul(toWorldU.mul(vec4(ro.add(rd.mul(min(tHit, tF))), 1))))
      return clip.z.div(clip.w)
    })() : null
    this._material.needsUpdate = true
  }

  dispose(): void {
    this._material.dispose()
    ;(this._mesh.geometry as { dispose(): void }).dispose()
    super.dispose()
  }
}
