import { InstancedMesh, MeshBasicNodeMaterial, PlaneGeometry } from 'three/webgpu'
/* eslint-disable @typescript-eslint/no-explicit-any */
// @ts-ignore — three/tsl runtime types are looser than the build-time export
import { Fn, uniform, vec4, float, instanceIndex, step, abs, max, mix, positionGeometry, attributeArray, varying, uv, smoothstep, fwidth, modelViewMatrix, cameraProjectionMatrix, viewportSize } from 'three/tsl'

import { Drawable } from './Drawable'
import type { Axes } from './Axes'
import type { Bounds, Limits } from './limits'
import type { Placement } from './placement/Placement'

/** One sprite: a centre in the drawable's local frame, a radius in SCREEN PIXELS, a core colour and a casing colour (rgba, 0..1). */
export interface PointSpriteSpec {
  position: readonly [number, number, number]
  /** radius of the core disc in pixels */
  radius: number
  core: readonly [number, number, number, number]
  casing: readonly [number, number, number, number]
  /** the mark's form: a `disc` (default), a `square` (side 2 × radius), or a `cross` — an x inside a ring, drawn in the core colour with the casing around it */
  shape?: SpriteShape
}
export type SpriteShape = 'disc' | 'square' | 'cross' | 'plus'
export const SHAPE_CODE: Record<SpriteShape, number> = { disc: 0, square: 1, cross: 2, plus: 3 }

/** Width of the casing ring in pixels, outside the core. */
const CASING_PX = 2.2

/** The buffers a set of sprites packs into (vec4 each, for the padding reason in VertexMarkers); unused slots have radius 0. Pure, so it is testable without a GPU. */
export function packSprites(specs: readonly PointSpriteSpec[], capacity: number) {
  const pos = new Float32Array(capacity * 4), core = new Float32Array(capacity * 4), casing = new Float32Array(capacity * 4), dims = new Float32Array(capacity * 4)
  const n = Math.min(specs.length, capacity)
  for (let i = 0; i < n; i++) {
    const s = specs[i]!
    pos.set(s.position, 4 * i); pos[4 * i + 3] = s.radius
    /* x: the quad's half-extent in pixels (core + casing + 1 px of antialiasing), y: the core's share of it; radius 0 parks the slot at x = 0 */
    const outer = s.radius > 0 ? s.radius + CASING_PX + 1 : 0
    dims[4 * i] = outer; dims[4 * i + 1] = outer > 0 ? s.radius / outer : 0; dims[4 * i + 2] = SHAPE_CODE[s.shape ?? 'disc']
    core.set(s.core, 4 * i); casing.set(s.casing, 4 * i)
  }
  return { pos, core, casing, dims, count: n }
}

/**
 * PointSprites — points drawn as constant-PIXEL-size discs that always face the camera, each with a core colour and a thin casing ring
 * (so one sprite reads on a light and a dark field), depth-tested, pulled toward the camera by its own radius. One instanced quad; per-point position, size and colours
 * are storage buffers `set()` rewrites. Given the `placement` of the points it draws (a points manifold: `placementOf`), it frames them by that placement's
 * bounds, so points alone frame themselves; without one it is chrome: `dataBounds()` is null and it never re-frames the camera.
 */
export class PointSprites extends Drawable {
  private readonly _mesh: InstancedMesh
  private readonly _material: MeshBasicNodeMaterial
  private readonly _capacity: number
  private readonly _posArr: Float32Array
  private readonly _posBuf: any
  private readonly _coreArr: Float32Array
  private readonly _coreBuf: any
  private readonly _casingArr: Float32Array
  private readonly _casingBuf: any
  private readonly _dimsArr: Float32Array
  private readonly _dimsBuf: any
  /** pixels per declared pixel — a k× capture's k (`setPixelScale`) */
  private readonly _px: any = (uniform as any)(1)

  private _key: Limits | null = null
  /** the value range the sprites' core colours were taken from through the axes colormap (the colorbar then states it); null: their colours are their own */
  setColorKey(clim: Limits | null): void { this._key = clim }
  override colorKey(): Limits | null { return this._key }

  /** the radii are in device pixels: a k× capture draws them k× */
  override setPixelScale(k: number): void { this._px.value = Math.max(0.01, k); this.invalidate() }

  /** `front`: drawn over everything, surfaces and arrows included, with no depth test (marks that must stay visible inside folds of an opaque surface); default: depth-tested */
  /** the points' placement, when they draw a points manifold: their extent frames the axes */
  readonly placement: Placement | null

  constructor(axes: Axes, opts: { capacity?: number; front?: boolean; placement?: Placement } = {}) {
    const capacity = Math.max(1, Math.floor(opts.capacity ?? 64))
    const material = new MeshBasicNodeMaterial()
    material.depthTest = !opts.front; material.depthWrite = false; material.transparent = true
    const mesh = new InstancedMesh(new PlaneGeometry(2, 2), material, capacity)
    mesh.frustumCulled = false
    mesh.renderOrder = opts.front ? 1000 : 3
    super(axes, mesh)
    this._mesh = mesh; this._material = material; this._capacity = capacity
    this.placement = opts.placement ?? null
    this._posArr = new Float32Array(capacity * 4); this._coreArr = new Float32Array(capacity * 4); this._casingArr = new Float32Array(capacity * 4); this._dimsArr = new Float32Array(capacity * 4)
    this._posBuf = (attributeArray as any)(this._posArr, 'vec4')
    this._coreBuf = (attributeArray as any)(this._coreArr, 'vec4')
    this._casingBuf = (attributeArray as any)(this._casingArr, 'vec4')
    this._dimsBuf = (attributeArray as any)(this._dimsArr, 'vec4')
    /* The disc is a flat quad facing the camera, so on a tilted surface half of it would sink behind the surface. It is pulled toward the camera ALONG THE VIEW RAY
       (so its screen position is unchanged) by its own radius in world units (radius px × the world size of a pixel at its depth): it clears a surface tilted up to
       ~45° from the view. ponytail: steeper (grazing) surfaces still clip its rim; raise the factor or drop the depth test for them if that matters. */
    material.vertexNode = (Fn as any)(() => {
      const c: any = this._posBuf.element(instanceIndex)
      const half: any = this._dimsBuf.element(instanceIndex).x.mul(this._px)
      const mv: any = modelViewMatrix.mul(vec4(c.x, c.y, c.z, float(1)))
      const depth: any = mv.z.negate()
      const pxWorld: any = depth.mul(2).div((viewportSize as any).y.mul((cameraProjectionMatrix as any).element(1).y))
      const toward: any = float(1).sub(half.mul(pxWorld).div(mv.xyz.length().max(float(1e-6))))
      const clip: any = cameraProjectionMatrix.mul(vec4(mv.xyz.mul(toward), float(1)))
      /* the subplot's VIEWPORT, not the canvas: clip space spans the viewport, so dividing by the canvas squashed a sprite in a chart of several axes */
      const off: any = (positionGeometry as any).xy.mul(half).mul(2).div((viewportSize as any)).mul(clip.w)
      return vec4(clip.x.add(off.x), clip.y.add(off.y), clip.z, clip.w)
    })()
    const coreFrac: any = (varying as any)(this._dimsBuf.element(instanceIndex).y)
    const vCore: any = (varying as any)(this._coreBuf.element(instanceIndex))
    const vCasing: any = (varying as any)(this._casingBuf.element(instanceIndex))
    const vShape: any = (varying as any)(this._dimsBuf.element(instanceIndex).z)
    material.colorNode = (Fn as any)(() => {
      const p: any = (uv() as any).sub(0.5).mul(2)                         // -1 … 1 across the quad
      const square: any = step(float(0.5), vShape).mul(step(vShape, float(1.5))), plus: any = step(float(2.5), vShape), cross: any = step(float(1.5), vShape).sub(plus)
      const d: any = mix(p.length(), max(abs(p.x), abs(p.y)), square)       // 0 centre → 1 at the quad's edge (round, or square for a square)
      const w: any = (fwidth(d) as any).max(float(0.001))
      const disc: any = float(1).sub(smoothstep(float(1).sub(w.mul(2)), float(1), d))
      const inCore: any = coreFrac.sub(d).div(w).add(0.5).clamp(0, 1)      // 1 inside the core, 0 in the casing, one pixel of antialiasing between
      const rgb: any = vCasing.xyz.add(vCore.xyz.sub(vCasing.xyz).mul(inCore))
      const a: any = vCasing.w.add(vCore.w.sub(vCasing.w).mul(inCore)).mul(disc)
      // the cross: a ring and an x in units of the core radius (q), the casing a band around both
      const q: any = p.div(coreFrac.max(float(0.001))), r: any = q.length(), wq: any = (fwidth(r) as any).max(float(0.001))
      const within = (x: any, tol: any): any => tol.sub(x).div(wq).add(0.5).clamp(0, 1)
      const ringB: any = abs(r.sub(0.85)), xB: any = abs(abs(q.x).sub(abs(q.y))).mul(0.7071)
      const glyph: any = max(within(ringB, float(0.13)), within(xB, float(0.11)).mul(within(r, float(0.85))))
      const halo: any = max(within(ringB, float(0.36)), within(xB, float(0.34)).mul(within(r, float(1.1))))
      const crgb: any = vCasing.xyz.add(vCore.xyz.sub(vCasing.xyz).mul(glyph))
      const ca: any = vCasing.w.add(vCore.w.sub(vCasing.w).mul(glyph)).mul(halo)
      // the plus: two bars through the centre, each as long as the core's diameter and 0.76 of the core radius thick, solid in the core colour (no casing)
      const qa: any = abs(q.x), qb: any = abs(q.y)
      const plusA: any = within(max(qa, qb), float(1)).min(within(qa.min(qb), float(0.38)))
      return vec4(mix(mix(rgb, crgb, cross), vCore.xyz, plus), mix(mix(a, ca, cross), vCore.w.mul(plusA), plus))
    })()
    this.invalidate()
  }

  get capacity(): number { return this._capacity }

  /** Replace the sprites (buffer writes only); past `capacity` the rest are dropped. */
  set(specs: readonly PointSpriteSpec[]): void {
    const p = packSprites(specs, this._capacity)
    this._posArr.set(p.pos); this._coreArr.set(p.core); this._casingArr.set(p.casing); this._dimsArr.set(p.dims)
    this._posBuf.value.needsUpdate = true; this._coreBuf.value.needsUpdate = true; this._casingBuf.value.needsUpdate = true; this._dimsBuf.value.needsUpdate = true
  }

  clear(): void { this.set([]) }
  dataBounds(): Bounds | null { return this.placement?.bounds() ?? null }
  protected onUpdate(): void { /* live buffers */ }
  dispose(): void { this._mesh.geometry.dispose(); this._material.dispose(); super.dispose() }
}
