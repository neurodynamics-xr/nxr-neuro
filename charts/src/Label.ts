import { CanvasTexture, LinearFilter, Mesh, MeshBasicNodeMaterial, PlaneGeometry, Raycaster, SRGBColorSpace, Vector2, Vector3, type Camera, type Intersection, type Object3D } from 'three/webgpu'
/* eslint-disable @typescript-eslint/no-explicit-any */
// @ts-ignore — three/tsl runtime types are looser than the build-time export
import { Fn, uniform, vec2, vec4, float, positionGeometry, texture, uv, modelViewMatrix, cameraProjectionMatrix, viewportSize } from 'three/tsl'

import { Drawable } from './Drawable'
import { Surface } from './Surface'
import type { Axes } from './Axes'
import type { Bounds } from './limits'

/** A label's look: `color` its text (CSS), `casing` the halo round each glyph that keeps it legible on any field (CSS), `size` the text's height in screen
 *  pixels, `offset` how far above its anchor it sits (screen pixels), `dimmed` its opacity where the anchor is behind the surface (0 hides it). */
export interface LabelOptions {
  color?: string
  casing?: string
  size?: number
  offset?: number
  dimmed?: number
}

/** The text drawn into a canvas, a casing round it; the canvas's size in its own pixels and the text box's in screen pixels. Pure but for the canvas. */
function drawText(text: string, o: Required<LabelOptions>, scale: number) {
  const canvas = document.createElement('canvas'), font = `500 ${o.size * scale}px system-ui, -apple-system, 'Helvetica Neue', Arial, sans-serif`
  const measure = canvas.getContext('2d')!; measure.font = font
  const pad = Math.ceil(0.35 * o.size * scale), width = Math.ceil(measure.measureText(text).width) + 2 * pad, height = Math.ceil(o.size * scale * 1.3) + 2 * pad
  canvas.width = width; canvas.height = height
  const g = canvas.getContext('2d')!
  g.font = font; g.textAlign = 'center'; g.textBaseline = 'middle'; g.lineJoin = 'round'
  g.lineWidth = 0.3 * o.size * scale; g.strokeStyle = o.casing; g.strokeText(text, width / 2, height / 2)
  g.fillStyle = o.color; g.fillText(text, width / 2, height / 2)
  return { canvas, width: width / scale, height: height / scale }
}

/**
 * Label — TEXT ANCHORED TO A POINT on a surface (a selection's centroid vertex, any point): a label, a value with its unit, or both ("cell 37 · 2.4 mm/s"),
 * whatever the caller gives. It faces the screen at a constant PIXEL size (the quad is placed in clip space round the projected anchor, as `PointSprites`
 * places its discs) and is drawn over the scene whole, never cut by a fold in front of its text; whether the ANCHOR is behind the surface is asked once a
 * camera change (a ray from the camera to the anchor against the axes' surfaces that frame the data), and a hidden anchor draws the label at `dimmed`
 * opacity. It is in the GPU scene, so it prints with the canvas: a k× capture (`setPixelScale`) redraws its text at k×. Chrome: `dataBounds()` is null.
 */
export class Label extends Drawable {
  private readonly _anchor: any = (uniform as any)(new Vector3())
  private readonly _half: any = (uniform as any)(new Vector3())         // x, y: the half-extent in screen pixels; z: the offset above the anchor
  private readonly _px: any = (uniform as any)(1)
  private readonly _material: MeshBasicNodeMaterial
  private _texture: CanvasTexture | null = null
  private _text: string
  private readonly _look: Required<LabelOptions>
  private _scale = 1
  private _seenFrom = ''                                                    // the camera (and anchor) the occlusion was last asked for
  /** whether the anchor is behind a surface from the camera it was last drawn from */
  hidden = false

  constructor(axes: Axes, anchor: readonly [number, number, number], text: string, opts: LabelOptions = {}) {
    const material = new MeshBasicNodeMaterial()
    material.transparent = true; material.depthWrite = false; material.depthTest = false
    const mesh = new Mesh(new PlaneGeometry(2, 2), material)
    mesh.frustumCulled = false; mesh.renderOrder = 1001
    super(axes, mesh)
    this._material = material
    this._look = { color: opts.color ?? '#111111', casing: opts.casing ?? '#ffffff', size: opts.size ?? 14, offset: opts.offset ?? 8, dimmed: opts.dimmed ?? 0.3 }
    this._text = text
    material.vertexNode = (Fn as any)(() => {
      const clip: any = cameraProjectionMatrix.mul(modelViewMatrix.mul(vec4(this._anchor, float(1))))
      const local: any = (positionGeometry as any).xy.mul(this._half.xy).add(vec2(float(0), this._half.y.add(this._half.z))).mul(this._px)
      const off: any = local.mul(2).div(viewportSize as any).mul(clip.w)
      return vec4(clip.x.add(off.x), clip.y.add(off.y), float(0), clip.w)
    })()
    mesh.onBeforeRender = (_renderer: unknown, _scene: unknown, camera: Camera) => this.occlusion(camera)
    this.move(anchor)
    this.setText(text)
  }

  /** the anchor behind a surface or not, asked when the camera or the anchor moved: the nearest hit of the ray toward it, against the framing surfaces */
  private occlusion(camera: Camera): void {
    const a = this._anchor.value as Vector3, key = `${camera.matrixWorld.elements.join(',')}|${camera.projectionMatrix.elements.join(',')}|${a.x},${a.y},${a.z}`
    if (key === this._seenFrom) return
    this._seenFrom = key
    const world = this.node.parent ? a.clone().applyMatrix4(this.node.parent.matrixWorld) : a.clone()
    const ndc = world.clone().project(camera), ray = new Raycaster()
    ray.setFromCamera(new Vector2(ndc.x, ndc.y), camera)
    const reach = world.clone().sub(ray.ray.origin).dot(ray.ray.direction)
    const surfaces: Object3D[] = this.axes.drawables.filter((d) => d instanceof Surface && d.dataBounds() !== null).map((d) => (d as Surface).mesh)
    const hits: Intersection[] = ray.intersectObjects(surfaces, false)
    const hidden = hits.length > 0 && hits[0]!.distance < reach - 1e-6
    if (hidden !== this.hidden) { this.hidden = hidden; this._material.opacity = hidden ? this._look.dimmed : 1 }
  }

  get text(): string { return this._text }

  /** Show other text at the same anchor (the canvas redrawn, the quad resized). */
  setText(text: string): void {
    this._text = text
    const drawn = drawText(text, this._look, this._scale * (globalThis.devicePixelRatio || 1))
    const t = new CanvasTexture(drawn.canvas); t.colorSpace = SRGBColorSpace; t.minFilter = LinearFilter; t.generateMipmaps = false
    this._texture?.dispose(); this._texture = t
    this._material.colorNode = (texture as any)(t, uv())   // the material's opacity (dimmed when hidden) multiplies its alpha
    this._material.needsUpdate = true
    this._half.value.set(drawn.width / 2, drawn.height / 2, this._look.offset)
    this.invalidate()
  }

  /** Move the anchor (data coordinates of the axes). */
  move(anchor: readonly [number, number, number]): void { this._anchor.value.set(anchor[0], anchor[1], anchor[2]); this.invalidate() }

  /** the text's pixels are screen pixels: a k× capture draws it k× and redraws the canvas at that scale so it stays sharp */
  override setPixelScale(k: number): void {
    const scale = Math.max(0.01, k)
    if (scale === this._scale) return
    this._scale = scale; this._px.value = scale
    this.setText(this._text)
  }

  dataBounds(): Bounds | null { return null }
  protected onUpdate(): void { /* uniforms only */ }
  dispose(): void {
    this._texture?.dispose()
    this._material.dispose()
    ;(this.node as Mesh).geometry.dispose()
    super.dispose()
  }
}
