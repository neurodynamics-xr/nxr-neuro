/**
 * Lic — LINE-INTEGRAL CONVOLUTION of a tangent field on a surface, a drawable of the axes (the flow look: streaks of the field over the map, tinted by
 * |field| through a colormap over the whole range, never clipped).
 *
 * Screen space, on the device, each frame from the axes' own camera (so a chart draws it and a print keeps it):
 *   1  the surface drawn into targets: its world position and view depth · the field projected to the screen, surface-fixed noise (hashed from the
 *      world position at a cell of about a pixel) and its piece · the field's size against the reference
 *   2  one GATHER pass: each pixel walks ±`steps` along the projected field averaging the noise; a streak stops at a fold (a jump in depth) or a
 *      change of piece. The result goes into a storage texture of the scene
 *      Each streak's colour is shaded by the surface's light at its pixel (a headlight on the normals), so the folds read under the flow look.
 *   3  that texture drawn as a screen quad in the scene, after the surface and before the arrows (render order), so a print composes it as drawn.
 *
 * The field is n x 3 a vertex a frame (`frames` of them); the frame drawn is `frame()` (the figure's clock).
 */
import { Mesh, MeshBasicNodeMaterial, PlaneGeometry, StorageTexture, Vector2, Vector4, type OrthographicCamera, type WebGPURenderer } from 'three/webgpu'
/* eslint-disable @typescript-eslint/no-explicit-any */
// @ts-ignore — three/tsl runtime types are looser than the build-time export
import { vec4, ivec2, positionLocal, screenCoordinate, textureLoad, uniform, max } from 'three/tsl'
import { Drawable } from './Drawable'
import type { Axes } from './Axes'
import type { Bounds } from './limits'
import { extentOf } from './placement/meshPlacement'
import type { LegendEntry } from './AxesLegend'
import { colormapRow, getColormapLibrary } from './colormap-node'

const GEO = /* wgsl */ `
struct U { vp: mat4x4f, view: mat4x4f, W: f32, H: f32, px: f32, invref: f32, strength: f32, p0: f32, p1: f32, p2: f32 };
@group(0) @binding(0) var<uniform> u: U;
@group(0) @binding(1) var<storage, read> fld: array<vec4f>;
struct VO { @builtin(position) p: vec4f, @location(0) w: vec3f, @location(1) sv: vec2f, @location(2) @interpolate(flat) comp: f32, @location(3) depth: f32, @location(4) size: f32, @location(5) n: vec3f };
@vertex fn vs(@builtin(vertex_index) vi: u32, @location(0) pc: vec4f, @location(1) nv: vec3f) -> VO {
  var o: VO;
  let pos = pc.xyz; let vel = fld[vi].xyz;
  o.p = u.vp * vec4f(pos, 1.0);
  let d = u.vp * vec4f(vel, 0.0);
  o.sv = vec2f(d.x * u.W * 0.5, -d.y * u.H * 0.5);
  o.w = pos; o.comp = pc.w; o.depth = (u.view * vec4f(pos, 1.0)).z;
  o.size = select(1.0, length(vel) * u.invref, u.invref > 0.0);
  o.n = (u.view * vec4f(nv, 0.0)).xyz;
  return o; }
fn hash(q: vec3i) -> f32 { var h = (u32(q.x) * 73856093u) ^ (u32(q.y) * 19349663u) ^ (u32(q.z) * 83492791u);
  h = (h ^ (h >> 13u)) * 1274126177u; return f32(h & 0xffffu) / 65535.0; }
struct FO { @location(0) pos: vec4f, @location(1) vel: vec4f, @location(2) aux: vec4f };
@fragment fn fs(i: VO) -> FO {
  var o: FO;
  let m = length(i.sv);
  o.pos = vec4f(i.w, i.depth);
  o.vel = vec4f(select(vec2f(0.0), i.sv / m, m > 1e-9), hash(vec3i(floor(i.w / u.px))), i.comp + 1.0);
  /* the surface's light, a headlight as the lit surface's key: the folds keep reading under the streaks */
  let nn = normalize(i.n);
  o.aux = vec4f(i.size, 0.35 + 0.65 * abs(nn.z), 0.0, 0.0);
  return o; }`

const GATHER = /* wgsl */ `
struct U { vp: mat4x4f, view: mat4x4f, W: f32, H: f32, px: f32, invref: f32, strength: f32, p0: f32, p1: f32, p2: f32 };
struct C { steps: u32, fade: u32, p0: u32, p1: u32 };
@group(0) @binding(0) var<uniform> u: U;
@group(0) @binding(1) var<uniform> c: C;
@group(0) @binding(2) var tPos: texture_2d<f32>;
@group(0) @binding(3) var tVel: texture_2d<f32>;
@group(0) @binding(4) var out: texture_storage_2d<rgba8unorm, write>;
@group(0) @binding(5) var tLut: texture_2d<f32>;
@group(0) @binding(6) var tAux: texture_2d<f32>;
@compute @workgroup_size(8, 8) fn main(@builtin(global_invocation_id) g: vec3u) {
  let sz = vec2i(i32(u.W), i32(u.H)); let p0 = vec2i(g.xy);
  if (p0.x >= sz.x || p0.y >= sz.y) { return; }
  let v0 = textureLoad(tVel, p0, 0);
  if (v0.w == 0.0) { textureStore(out, p0, vec4f(0.0)); return; }
  let w0 = textureLoad(tPos, p0, 0);
  var asum = textureLoad(tAux, p0, 0).x; var na = 1.0; var sum = v0.z; var wsum = 1.0;
  for (var dir = -1.0; dir <= 1.0; dir += 2.0) {
    var q = vec2f(p0) + 0.5; var pd = w0.w; var pc = v0.w; var d = v0.xy * dir;
    for (var s = 1u; s <= c.steps; s++) {
      if (length(d) < 0.5) { break; }
      q += d * 0.75;
      let pi = vec2i(floor(q));
      if (pi.x < 0 || pi.y < 0 || pi.x >= sz.x || pi.y >= sz.y) { break; }
      let vv = textureLoad(tVel, pi, 0);
      if (vv.w == 0.0 || abs(vv.w - pc) > 0.5) { break; }
      let w = textureLoad(tPos, pi, 0);
      if (abs(w.w - pd) > 4.0 * u.px) { break; }
      sum += vv.z; wsum += 1.0; asum += textureLoad(tAux, pi, 0).x; na += 1.0;
      let nd = vv.xy * dir; d = select(-nd, nd, dot(nd, d) >= 0.0);
      pd = w.w; pc = vv.w;
    }
  }
  let g0 = clamp((sum / max(wsum, 1e-6) - 0.5) * 4.0 + 0.5, 0.0, 1.0);
  let am = asum / na;
  let s = select(1.0, smoothstep(0.05, 0.5, am), c.fade != 0u);
  /* the tint is read from the colormap ATLAS (row u.p0) on the GPU */
  let tint = textureLoad(tLut, vec2i(i32(clamp(am, 0.0, 1.0) * f32(textureDimensions(tLut).x - 1u)), i32(u.p0)), 0).rgb;
  /* the streak's light and dark: the tint mixed toward white or black by the noise, the same contrast at every colour (a light tint such as cividis's
     yellow gets dark streaks, a dark one light streaks) and the tint itself at the middle, so the colour still reads against the key */
  let e = 2.0 * g0 - 1.0;
  let col = select(mix(tint, vec3f(0.0), -0.6 * e), mix(tint, vec3f(1.0), 0.6 * e), e > 0.0);
  let k = u.strength * s;
  textureStore(out, p0, vec4f(col * textureLoad(tAux, p0, 0).y * k, k));
}`

export interface LicOptions {
  /** steps each way along the field (default 16) */
  steps?: number
  /** the streaks' opacity at full size, 0…1 (default 1: the streaks ARE the map) */
  strength?: number
  /** the colour range's top in the field's units (default: the largest |field| over every frame — the whole range, never clipped) */
  top?: number
  /** fade the streaks where the field is small (0.05…0.5 of the top); default false (no clipping of the colour) */
  fade?: boolean
  /** the colormap the streaks are tinted by, by |field| (default cividis) */
  colormap?: string
  /** the piece of each vertex (a hemisphere): a streak never crosses from one to another; default one piece */
  pieces?: ArrayLike<number>
  /** the frame drawn (default 0) */
  frame?: () => number
}

/** the vertices' normals, area-weighted over their faces (unit length; zero where a vertex has no face) */
function vertexNormals(P: Float32Array, F: Uint32Array, n: number): Float32Array<ArrayBuffer> {
  const N = new Float32Array(3 * n)
  for (let f = 0; f + 2 < F.length; f += 3) {
    const a = 3 * F[f]!, b = 3 * F[f + 1]!, c = 3 * F[f + 2]!
    const ux = P[b]! - P[a]!, uy = P[b + 1]! - P[a + 1]!, uz = P[b + 2]! - P[a + 2]!, vx = P[c]! - P[a]!, vy = P[c + 1]! - P[a + 1]!, vz = P[c + 2]! - P[a + 2]!
    const nx = uy * vz - uz * vy, ny = uz * vx - ux * vz, nz = ux * vy - uy * vx
    for (const i of [a, b, c]) { N[i] += nx; N[i + 1] += ny; N[i + 2] += nz }
  }
  for (let i = 0; i < 3 * n; i += 3) { const l = Math.hypot(N[i]!, N[i + 1]!, N[i + 2]!) || 1; N[i] /= l; N[i + 1] /= l; N[i + 2] /= l }
  return N
}

export class Lic extends Drawable {
  readonly mesh: Mesh
  readonly steps: number
  readonly strength: number
  readonly fade: boolean
  readonly top: number
  /** the colormap the streaks are tinted by: the key states it over [0, top] */
  readonly tint: string
  #frame: () => number
  #frames: number
  #vectors: Float32Array
  #n: number
  #texture: StorageTexture
  #offset = uniform(new Vector2(0, 0))
  #gpu: null | {
    dev: GPUDevice; geo: GPURenderPipeline; gather: GPUComputePipeline; uni: GPUBuffer; cu: GPUBuffer; field: GPUBuffer
    vbuf: GPUBuffer; nbuf: GPUBuffer; ibuf: GPUBuffer; count: number; packed: Float32Array; drawnFrame: number
    tex: { w: number; h: number; pos: GPUTexture; vel: GPUTexture; aux: GPUTexture; depth: GPUTexture } | null
  } = null
  #positions: Float32Array
  #bounds: Bounds
  #faces: Uint32Array
  #pieces: Float32Array
  #row: number

  constructor(axes: Axes, positions: ArrayLike<number>, faces: ArrayLike<number>, vectors: ArrayLike<number>, frames = 1, opts: LicOptions = {}) {
    const texture = new StorageTexture(1, 1)
    const material = new MeshBasicNodeMaterial({ depthTest: false, depthWrite: false })
    const mesh = new Mesh(new PlaneGeometry(2, 2), material)
    mesh.frustumCulled = false
    super(axes, mesh)
    this.mesh = mesh
    this.#texture = texture
    this.#positions = Float32Array.from(positions); this.#faces = Uint32Array.from(faces); this.#vectors = Float32Array.from(vectors)
    this.#n = Math.floor(this.#positions.length / 3); this.#frames = Math.max(1, frames)
    this.#bounds = extentOf(this.#positions)
    if (this.#vectors.length !== 3 * this.#n * this.#frames) throw new Error(`Lic: ${this.#vectors.length} numbers for ${this.#frames} frame(s) of ${this.#n} vertices x 3`)
    this.#pieces = opts.pieces ? Float32Array.from(opts.pieces) : new Float32Array(this.#n)
    this.steps = opts.steps ?? 16; this.strength = opts.strength ?? 1; this.fade = opts.fade ?? false
    let top = 0
    for (let i = 0; i < this.#vectors.length; i += 3) top = Math.max(top, Math.hypot(this.#vectors[i]!, this.#vectors[i + 1]!, this.#vectors[i + 2]!))
    this.top = opts.top ?? top
    this.#frame = opts.frame ?? (() => 0)
    this.tint = opts.colormap ?? 'cividis'
    this.#row = colormapRow(this.tint)   // the atlas row; the gather pass reads the atlas texture itself
    /* the quad: clip-space corners; each fragment loads its pixel of the gather's texture (premultiplied → straight alpha) */
    /* full strength and no fade: the streaks ARE the map, drawn in the opaque pass in render order (under the arrows), off the surface cut away;
       else blended over what is under them */
    material.transparent = this.strength < 1 || this.fade
    if (!material.transparent) material.alphaTest = 0.01
    material.vertexNode = vec4(positionLocal.xy, 0, 1)
    material.colorNode = this.#shown(texture)
    mesh.onBeforeRender = (renderer: any, _scene: any, camera: any) => this.#pass(renderer as WebGPURenderer, camera as OrthographicCamera)
  }

  dataBounds(): Bounds | null { return this.#bounds }   // the surface it streaks: it frames what it draws on

  /** the key of the tint: |field| in the colormap over 0 to the top (the whole range), when the host names it (`legend`) */
  legendEntry(): LegendEntry | null {
    return this.legend && this.visible ? { title: this.legend.title, unit: this.legend.unit, clim: [0, this.top > 0 ? this.top : 1], colormap: this.tint } : null
  }

  /** the colour the quad shows: its pixel of the gather's texture (premultiplied there), as straight alpha */
  #shown(texture: StorageTexture): any {
    const t = (textureLoad as any)(texture, (ivec2 as any)(screenCoordinate.xy.sub(this.#offset)))
    return vec4(t.rgb.div(max(t.a, 1e-4)), t.a)
  }

  #init(renderer: WebGPURenderer) {
    const dev = (renderer as any).backend.device as GPUDevice
    const geo = dev.createShaderModule({ code: GEO }), gather = dev.createShaderModule({ code: GATHER })
    const n = this.#n, vb = new Float32Array(4 * n), P = this.#positions
    for (let i = 0; i < n; i++) { vb[4 * i] = P[3 * i]!; vb[4 * i + 1] = P[3 * i + 1]!; vb[4 * i + 2] = P[3 * i + 2]!; vb[4 * i + 3] = this.#pieces[i]! }
    const vbuf = dev.createBuffer({ size: Math.max(16, vb.byteLength), usage: GPUBufferUsage.VERTEX | GPUBufferUsage.COPY_DST }); dev.queue.writeBuffer(vbuf, 0, vb)
    const nb = vertexNormals(P, this.#faces, n)
    const nbuf = dev.createBuffer({ size: Math.max(16, nb.byteLength), usage: GPUBufferUsage.VERTEX | GPUBufferUsage.COPY_DST }); dev.queue.writeBuffer(nbuf, 0, nb)
    const ibuf = dev.createBuffer({ size: Math.max(16, this.#faces.byteLength), usage: GPUBufferUsage.INDEX | GPUBufferUsage.COPY_DST }); dev.queue.writeBuffer(ibuf, 0, this.#faces as Uint32Array<ArrayBuffer>)
    this.#gpu = {
      dev, vbuf, nbuf, ibuf, count: this.#faces.length, packed: new Float32Array(4 * n), drawnFrame: -1, tex: null,
      geo: dev.createRenderPipeline({
        layout: 'auto',
        vertex: { module: geo, entryPoint: 'vs', buffers: [{ arrayStride: 16, attributes: [{ shaderLocation: 0, offset: 0, format: 'float32x4' }] },
          { arrayStride: 12, attributes: [{ shaderLocation: 1, offset: 0, format: 'float32x3' }] }] },
        fragment: { module: geo, entryPoint: 'fs', targets: [{ format: 'rgba32float' }, { format: 'rgba16float' }, { format: 'rgba16float' }] },
        primitive: { topology: 'triangle-list' },
        depthStencil: { format: 'depth32float', depthWriteEnabled: true, depthCompare: 'less' },
      }),
      gather: dev.createComputePipeline({ layout: 'auto', compute: { module: gather, entryPoint: 'main' } }),
      uni: dev.createBuffer({ size: 160, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST }),
      cu: dev.createBuffer({ size: 16, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST }),
      field: dev.createBuffer({ size: Math.max(16, 16 * n), usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST }),
    }
  }

  /** one frame's LIC into the scene's texture, before the quad that shows it is drawn */
  #pass(renderer: WebGPURenderer, cam: OrthographicCamera) {
    if (!this.#gpu) this.#init(renderer)
    const G = this.#gpu!, dev = G.dev, pr = renderer.getPixelRatio()
    const v = renderer.getViewport(new Vector4())
    const w = Math.max(1, Math.round(v.z * pr)), h = Math.max(1, Math.round(v.w * pr))
    ;(this.#offset as any).value.set(Math.round(v.x * pr), Math.round(v.y * pr))
    /* the scene's texture: at least the viewport, made by three (so the quad samples it), written here on the shared device */
    const img = this.#texture.image as { width: number; height: number }
    if (img.width < w || img.height < h) {
      this.#texture.dispose()
      const next = new StorageTexture(Math.max(w, img.width), Math.max(h, img.height))
      ;(this.mesh.material as MeshBasicNodeMaterial).colorNode = this.#shown(next)
      ;(this.mesh.material as MeshBasicNodeMaterial).needsUpdate = true
      this.#texture = next
    }
    ;(renderer as any).initTexture(this.#texture)
    const out = (renderer as any).backend.get(this.#texture).texture as GPUTexture | undefined
    if (!out) return
    if (!G.tex || G.tex.w !== w || G.tex.h !== h) {
      if (G.tex) for (const t of [G.tex.pos, G.tex.vel, G.tex.aux, G.tex.depth]) t.destroy()
      const mk = (format: GPUTextureFormat) => dev.createTexture({ size: [w, h], format, usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.TEXTURE_BINDING })
      G.tex = { w, h, pos: mk('rgba32float'), vel: mk('rgba16float'), aux: mk('rgba16float'), depth: mk('depth32float') }
    }
    const f = Math.min(this.#frames - 1, Math.max(0, Math.floor(this.#frame())))
    if (f !== G.drawnFrame) {
      const p = G.packed, V = this.#vectors, o = 3 * this.#n * f
      for (let i = 0; i < this.#n; i++) { p[4 * i] = V[o + 3 * i]!; p[4 * i + 1] = V[o + 3 * i + 1]!; p[4 * i + 2] = V[o + 3 * i + 2]!; p[4 * i + 3] = 0 }
      dev.queue.writeBuffer(G.field, 0, p as Float32Array<ArrayBuffer>); G.drawnFrame = f
    }
    cam.updateMatrixWorld(); cam.updateProjectionMatrix()
    const P = cam.projectionMatrix.elements, Vw = cam.matrixWorldInverse.elements, vp = new Float32Array(16)
    for (let c = 0; c < 4; c++) for (let r = 0; r < 4; r++) { let s = 0; for (let k = 0; k < 4; k++) s += P[k * 4 + r]! * Vw[c * 4 + k]!; vp[c * 4 + r] = s }
    const u = new Float32Array(40); u.set(vp, 0); u.set(Float32Array.from(Vw), 16)
    u[32] = w; u[33] = h; u[34] = (cam.top - cam.bottom) / (cam.zoom || 1) / h; u[35] = this.top > 0 ? 1 / this.top : 0; u[36] = Math.min(1, Math.max(0, this.strength)); u[37] = this.#row
    dev.queue.writeBuffer(G.uni, 0, u)
    dev.queue.writeBuffer(G.cu, 0, new Uint32Array([this.steps, this.fade ? 1 : 0, 0, 0]))
    const atlas = getColormapLibrary('default')?.texture
    if (!atlas) return
    ;(renderer as any).initTexture(atlas)
    const atlasGpu = (renderer as any).backend.get(atlas).texture as GPUTexture | undefined
    if (!atlasGpu) return
    const t = G.tex!, enc = dev.createCommandEncoder()
    const gp = enc.beginRenderPass({ colorAttachments: [t.pos, t.vel, t.aux].map((x) => ({ view: x.createView(), loadOp: 'clear' as const, storeOp: 'store' as const, clearValue: [0, 0, 0, 0] })),
      depthStencilAttachment: { view: t.depth.createView(), depthLoadOp: 'clear', depthStoreOp: 'store', depthClearValue: 1 } })
    gp.setPipeline(G.geo)
    gp.setBindGroup(0, dev.createBindGroup({ layout: G.geo.getBindGroupLayout(0), entries: [{ binding: 0, resource: { buffer: G.uni } }, { binding: 1, resource: { buffer: G.field, size: 16 * this.#n } }] }))
    gp.setVertexBuffer(0, G.vbuf); gp.setVertexBuffer(1, G.nbuf); gp.setIndexBuffer(G.ibuf, 'uint32'); gp.drawIndexed(G.count); gp.end()
    const cp = enc.beginComputePass()
    cp.setPipeline(G.gather)
    cp.setBindGroup(0, dev.createBindGroup({ layout: G.gather.getBindGroupLayout(0), entries: [
      { binding: 0, resource: { buffer: G.uni } }, { binding: 1, resource: { buffer: G.cu } },
      { binding: 2, resource: t.pos.createView() }, { binding: 3, resource: t.vel.createView() }, { binding: 4, resource: out.createView({ baseMipLevel: 0, mipLevelCount: 1 }) },
      { binding: 5, resource: atlasGpu.createView() }, { binding: 6, resource: t.aux.createView() }] }))
    cp.dispatchWorkgroups(Math.ceil(w / 8), Math.ceil(h / 8)); cp.end()
    dev.queue.submit([enc.finish()])
  }

  dispose(): void {
    const G = this.#gpu
    if (G) {
      for (const b of [G.vbuf, G.nbuf, G.ibuf, G.uni, G.cu, G.field]) b.destroy()
      for (const t of [...(G.tex ? [G.tex.pos, G.tex.vel, G.tex.aux, G.tex.depth] : [])]) t.destroy()
      this.#gpu = null
    }
    this.#texture.dispose(); this.mesh.geometry.dispose(); (this.mesh.material as MeshBasicNodeMaterial).dispose()
    super.dispose()
  }
}
