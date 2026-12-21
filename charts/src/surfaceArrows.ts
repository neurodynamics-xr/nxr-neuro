/**
 * surfaceArrows — FLAT ARROWS THAT LIE IN A SURFACE, along geodesic paths. Pure geometry (no GPU, no three):
 * `Axes.surfaceArrows(...)` draws what `buildSurfaceArrows` returns.
 *
 * - the SHAFT is a flat ribbon in the tangent plane: two vertices a path point, ± half the width along (normal × direction),
 *   the direction at a joint being the average of the two segments, so consecutive segments share vertices (no seam);
 * - the HEAD is a flat triangle in the tangent plane: tip at the path's end, base one head-length back ALONG THE PATH
 *   (arc length) — exactly where the ribbon stops, so there is no gap on a bent path;
 * - widths and the head's length are FIXED in the caller's units — the Quiver's head rule: on an arrow shorter than twice the head
 *   length the head is HALF the arrow, and the head's width and the line's width shrink by the same factor k = h / headLength, so a
 *   small vector draws as a small, thin arrow;
 * - an arrow's LENGTH comes from its magnitude as the Quiver's does (`lengthMode`, `scale`, `clim`).
 */

import { Color, SRGBColorSpace } from 'three/webgpu'

export type V3 = [number, number, number]
const sub = (a: V3, b: V3): V3 => [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
const add = (a: V3, b: V3): V3 => [a[0] + b[0], a[1] + b[1], a[2] + b[2]]
const mul = (a: V3, s: number): V3 => [a[0] * s, a[1] * s, a[2] * s]
const dot = (a: V3, b: V3) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
const cross = (a: V3, b: V3): V3 => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]
const len = (a: V3) => Math.hypot(a[0], a[1], a[2])
const unit = (a: V3): V3 => { const l = len(a); return l > 0 ? mul(a, 1 / l) : [0, 0, 0] }
const lerp = (a: V3, b: V3, t: number): V3 => add(a, mul(sub(b, a), t))

/** A triangle mesh with its halfedge twins. Halfedge `3f + i` runs from corner i to corner i + 1 of face f; its twin is the
 *  opposite halfedge, or −1 on an open rim. */
export interface TraceMesh {
  positions: ArrayLike<number>
  faces: ArrayLike<number>
  twin: Int32Array
  /** Faces round each vertex. */
  facesOf: number[][]
}

export function buildTraceMesh(positions: ArrayLike<number>, faces: ArrayLike<number>): TraceMesh {
  const nF = faces.length / 3, twin = new Int32Array(3 * nF).fill(-1), seen = new Map<number, number>(), nV = positions.length / 3
  const facesOf: number[][] = Array.from({ length: nV }, () => [])
  for (let f = 0; f < nF; f++) for (let i = 0; i < 3; i++) {
    const a = faces[3 * f + i], b = faces[3 * f + (i + 1) % 3], h = 3 * f + i
    facesOf[a].push(f)
    const o = seen.get(b * nV + a)
    if (o !== undefined) { twin[h] = o; twin[o] = h } else seen.set(a * nV + b, h)
  }
  return { positions, faces, twin, facesOf }
}

const pos = (m: TraceMesh, v: number): V3 => [m.positions[3 * v], m.positions[3 * v + 1], m.positions[3 * v + 2]]
const corner = (m: TraceMesh, f: number, i: number) => m.faces[3 * f + (i % 3)]
const faceNormal = (m: TraceMesh, f: number): V3 => {
  const p0 = pos(m, corner(m, f, 0))
  return unit(cross(sub(pos(m, corner(m, f, 1)), p0), sub(pos(m, corner(m, f, 2)), p0)))
}

/** Area-weighted vertex normals, `[V × 3]`. */
export function vertexNormals(m: TraceMesh): Float32Array {
  const out = new Float32Array(m.positions.length)
  for (let f = 0; f < m.faces.length / 3; f++) {
    const p0 = pos(m, corner(m, f, 0)), n = cross(sub(pos(m, corner(m, f, 1)), p0), sub(pos(m, corner(m, f, 2)), p0))
    for (let i = 0; i < 3; i++) for (let k = 0; k < 3; k++) out[3 * corner(m, f, i) + k] += n[k]
  }
  for (let v = 0; v < out.length / 3; v++) { const n = unit([out[3 * v], out[3 * v + 1], out[3 * v + 2]]); out.set(n, 3 * v) }
  return out
}

/** Where the ray p + s·u (u in the face's plane, normal n) crosses the segment P0–P1: s, or null. */
function rayHit(p: V3, u: V3, P0: V3, P1: V3, n: V3): number | null {
  const e = sub(P1, P0), den = dot(cross(u, e), n)
  if (Math.abs(den) < 1e-12) return null
  const Ap = sub(P0, p), s = dot(cross(Ap, e), n) / den, t = dot(cross(Ap, u), n) / den
  return s > 1e-9 && t >= -1e-6 && t <= 1 + 1e-6 ? s : null
}

export interface Geodesic {
  /** The path: the start, every point where it crosses a triangle's edge, and the end. */
  points: V3[]
  /** The face each point was reached in (a point on an edge: the face it was left from). */
  faces: number[]
  /** The face, point and unit direction where it stopped. */
  face: number
  point: V3
  direction: V3
  /** True when it stopped at an open rim before its full length. */
  rim: boolean
}

/** The straightest geodesic from `point` in `face`, along `direction` (taken in the face's plane), for `length`: straight across
 *  the triangles, each unfolded as it is entered, the direction carried along. */
export function traceGeodesic(m: TraceMesh, face: number, point: V3, direction: V3, length: number): Geodesic {
  let f = face, p = [...point] as V3, left = length, entry = -1
  let n = faceNormal(m, f), u = unit(sub(direction, mul(n, dot(direction, n))))
  const points: V3[] = [[...p]], faces: number[] = [f]
  const done = (rim: boolean): Geodesic => ({ points, faces, face: f, point: p, direction: u, rim })
  for (let guard = 0; guard < 4000; guard++) {
    n = faceNormal(m, f)
    let best = -1, bs = Infinity
    for (let i = 0; i < 3; i++) {
      if (i === entry) continue
      const s = rayHit(p, u, pos(m, corner(m, f, i)), pos(m, corner(m, f, i + 1)), n)
      if (s !== null && s < bs) { bs = s; best = i }
    }
    if (best < 0 || bs >= left) { if (best >= 0) p = add(p, mul(u, left)); points.push([...p]); faces.push(f); return done(false) }
    p = add(p, mul(u, bs)); left -= bs; points.push([...p]); faces.push(f)
    const tw = m.twin[3 * f + best]
    if (tw < 0) return done(true)
    // unfold: the along-edge component is kept, the across-edge one turns from the old face's plane into the new one's
    const A = pos(m, corner(m, f, best)), a = unit(sub(pos(m, corner(m, f, best + 1)), A)), C1 = pos(m, corner(m, f, best + 2))
    const C2 = pos(m, m.faces[3 * Math.floor(tw / 3) + ((tw % 3) + 2) % 3])
    const perp = (w: V3) => unit(sub(w, mul(a, dot(w, a))))
    u = unit(add(mul(a, dot(u, a)), mul(perp(sub(C2, A)), dot(u, perp(sub(A, C1))))))
    f = Math.floor(tw / 3); entry = tw % 3
  }
  return done(false)
}

/** A geodesic from VERTEX `v` in the tangent direction `d`: it starts in the incident triangle whose corner at `v` holds `d`
 *  (else the one it points nearest to). Null for an isolated vertex or a `d` along the normal. */
export function traceFromVertex(m: TraceMesh, v: number, d: V3, length: number): Geodesic | null {
  let best: { f: number; u: V3 } | null = null, bd = -Infinity
  for (const f of m.facesOf[v]) {
    const i = [0, 1, 2].find((k) => corner(m, f, k) === v)!, n = faceNormal(m, f), P = pos(m, v)
    const ea = sub(pos(m, corner(m, f, i + 1)), P), eb = sub(pos(m, corner(m, f, i + 2)), P)
    const dp = sub(d, mul(n, dot(d, n)))
    if (dot(dp, dp) < 1e-20) continue
    const inside = dot(cross(ea, dp), n) >= 0 && dot(cross(dp, eb), n) >= 0
    const score = inside ? 2 : dot(unit(dp), unit(add(unit(ea), unit(eb))))
    if (score > bd) { bd = score; best = { f, u: unit(dp) } }
  }
  return best ? traceGeodesic(m, best.f, pos(m, v), best.u, length) : null
}

/** A path with a unit normal at each point. */
export interface Path { points: V3[]; normals: V3[] }

export const pathLength = (pts: readonly V3[]) => pts.reduce((s, q, i) => s + (i ? len(sub(q, pts[i - 1])) : 0), 0)

/** The path cut to `keep` arc length from its start (normals interpolated). */
export function trimPath(path: Path, keep: number): Path {
  const points = [path.points[0]], normals = [path.normals[0]]
  let acc = 0
  for (let i = 1; i < path.points.length; i++) {
    const d = len(sub(path.points[i], path.points[i - 1]))
    if (acc + d >= keep) {
      const t = d > 0 ? (keep - acc) / d : 0
      points.push(lerp(path.points[i - 1], path.points[i], t)); normals.push(unit(lerp(path.normals[i - 1], path.normals[i], t)))
      return { points, normals }
    }
    acc += d; points.push(path.points[i]); normals.push(path.normals[i])
  }
  return { points, normals }
}

/** A mesh piece: positions `[n × 3]`, triangle indices. */
export interface ArrowMesh { positions: number[]; faces: number[] }

/** A flat RIBBON along the path, ± `halfWidth` in the tangent plane: two vertices a point (+ side first), shared by both segments. */
export function ribbon(path: Path, halfWidth: number): ArrowMesh {
  const { points: P, normals: N } = path, n = P.length, positions: number[] = [], faces: number[] = []
  for (let i = 0; i < n; i++) {
    const t = unit(sub(P[Math.min(n - 1, i + 1)], P[Math.max(0, i - 1)])), side = mul(unit(cross(N[i], t)), halfWidth)
    positions.push(...add(P[i], side), ...sub(P[i], side))
  }
  for (let i = 0; i < n - 1; i++) faces.push(2 * i, 2 * i + 1, 2 * i + 3, 2 * i, 2 * i + 3, 2 * i + 2)
  return { positions, faces }
}

/** A flat HEAD: tip at the path's end, base one `length` back along the path (the whole path if shorter), `halfWidth` each side.
 *  Vertices: tip, base + side, base − side. */
export function flatHead(path: Path, length: number, halfWidth: number): ArrowMesh {
  const L = pathLength(path.points), n = path.points.length
  const base = L > length ? trimPath(path, L - length) : { points: [path.points[0]], normals: [path.normals[0]] }
  const b = base.points[base.points.length - 1], tip = path.points[n - 1]
  const nm = unit(add(base.normals[base.normals.length - 1], path.normals[n - 1])), side = mul(unit(cross(nm, unit(sub(tip, b)))), halfWidth)
  return { positions: [...tip, ...add(b, side), ...sub(b, side)], faces: [0, 1, 2] }
}

export interface SurfaceArrow {
  /** The vertex the arrow is centred on. */
  vertex: number
  /** The tangent direction it points (need not be exactly tangent or unit). */
  direction: readonly [number, number, number]
  /** The vector's magnitude |v|; its length along the surface follows from it (see `SurfaceArrowGeometry.lengthMode`). Half is traced backward, half forward. */
  magnitude: number
  /** The value its colour comes from. Omitted: the magnitude. */
  value?: number
}

export interface SurfaceArrowGeometry {
  /** How the length follows the magnitude, as `QuiverOptions.lengthMode`: `magnitude` length = |v| · scale (linear, unbounded); `clim` length =
   *  scale · clamp((|v| − d₀)/(d₁ − d₀), 0, 1) (`scale` is the longest arrow, outliers saturate). Default `magnitude`. */
  lengthMode?: 'magnitude' | 'clim'
  /** Length per unit magnitude (`magnitude`) or the longest arrow (`clim`), in the mesh's units: a display factor. Default 1. */
  scale?: number
  /** The magnitude range [d₀, d₁] of `lengthMode: 'clim'`. Default [0, 1]. */
  lengthClim?: readonly [number, number]
  /** Draw no arrow whose length is below this fraction of `scale` (as `QuiverOptions.minLength`). Default 0 (every arrow with a length). */
  minLength?: number
  lineWidth: number
  headWidth: number
  headLength: number
  /** Extra heads along the ribbon, every this far by arc length counted back from the tip. */
  headEvery?: number
  /** Extra heads at the end of every k-th segment of the path counted back from the tip. */
  headEverySegments?: number
  /** Lift every point off the surface along its normal. Default 0. */
  lift?: number
}

/** The path of one arrow of `length`, centred on its vertex, or null when it cannot be traced. Normals are interpolated from `normals`
 *  (per vertex, `[V × 3]`) inside each point's face, so they are smooth along the path. */
export function surfaceArrowPath(m: TraceMesh, normals: ArrayLike<number>, a: Pick<SurfaceArrow, 'vertex' | 'direction'>, length: number, lift = 0): Path | null {
  const d = unit(a.direction as V3), fw = traceFromVertex(m, a.vertex, d, length / 2), bw = traceFromVertex(m, a.vertex, mul(d, -1), length / 2)
  if (!fw || !bw) return null
  const nrm = (g: Geodesic, i: number): V3 => {   // barycentric interpolation of vertex normals at the point, in its face
    const f = g.faces[i], q = g.points[i], A = pos(m, corner(m, f, 0)), B = pos(m, corner(m, f, 1)), C = pos(m, corner(m, f, 2))
    const fn = cross(sub(B, A), sub(C, A)), tot = dot(fn, fn) || 1
    const w0 = dot(cross(sub(C, B), sub(q, B)), fn) / tot, w1 = dot(cross(sub(A, C), sub(q, C)), fn) / tot, w2 = 1 - w0 - w1
    const out: V3 = [0, 0, 0]
    ;[w0, w1, w2].forEach((w, k) => { const v = corner(m, f, k); for (let j = 0; j < 3; j++) out[j] += w * normals[3 * v + j] })
    return unit(out)
  }
  const pts: V3[] = [], nm: V3[] = []
  for (let i = bw.points.length - 1; i >= 0; i--) { pts.push(bw.points[i]); nm.push(nrm(bw, i)) }
  for (let i = 1; i < fw.points.length; i++) { pts.push(fw.points[i]); nm.push(nrm(fw, i)) }
  const path: Path = { points: [], normals: [] }
  pts.forEach((q, i) => { if (!i || len(sub(q, pts[i - 1])) > 1e-9) { path.points.push(lift ? add(q, mul(nm[i], lift)) : q); path.normals.push(nm[i]) } })
  return path.points.length >= 2 ? path : null
}

/** All the pieces of one arrow's path: the shaft ribbon (stopping where the head begins), the head, any extra heads. */
export function arrowMeshes(path: Path, g: SurfaceArrowGeometry): ArrowMesh[] {
  // the Quiver's head rule: an arrow shorter than twice the head gets a head of half its length, and head width and line width shrink with it
  const L = pathLength(path.points), out: ArrowMesh[] = [], hl = Math.min(g.headLength, L / 2), k = g.headLength > 0 ? hl / g.headLength : 1, hw = g.headWidth * k / 2
  if (L > hl) out.push(ribbon(trimPath(path, L - hl), g.lineWidth * k / 2))
  out.push(flatHead(path, hl, hw))
  const behind = (sub: Path) => pathLength(sub.points) > hl   // an extra head needs a head-length of path behind it
  if (g.headEverySegments && g.headEverySegments > 0) {
    for (let i = path.points.length - 1 - g.headEverySegments; i >= 1; i -= g.headEverySegments) {
      const s = { points: path.points.slice(0, i + 1), normals: path.normals.slice(0, i + 1) }
      if (behind(s)) out.push(flatHead(s, hl, hw))
    }
  }
  if (g.headEvery && g.headEvery > 0) {
    for (let at = L - g.headEvery; at > hl; at -= g.headEvery) { const s = trimPath(path, at); if (s.points.length >= 2) out.push(flatHead(s, hl, hw)) }
  }
  return out
}

/** An arrow's length from its magnitude (0 when it is not to be drawn): the Quiver's `lengthMode`, `scale`, `lengthClim` and `minLength`. */
export function arrowLength(magnitude: number, g: SurfaceArrowGeometry): number {
  const scale = g.scale ?? 1
  let L: number
  if (g.lengthMode === 'clim') { const [d0, d1] = g.lengthClim ?? [0, 1]; L = scale * Math.min(1, Math.max(0, (magnitude - d0) / ((d1 - d0) || 1))) }
  else L = magnitude * scale
  return L > 0 && L >= (g.minLength ?? 0) * scale ? L : 0
}

/** Every arrow in ONE mesh: positions, triangle indices and a value a vertex (the arrow's `value`, else its magnitude). */
export function buildSurfaceArrows(
  mesh: { positions: ArrayLike<number>; faces: ArrayLike<number> } | TraceMesh,
  arrows: readonly SurfaceArrow[],
  geometry: SurfaceArrowGeometry,
  normals?: ArrayLike<number>,
): { positions: Float32Array; faces: Uint32Array; scalar: Float32Array } {
  const m = 'twin' in mesh ? mesh : buildTraceMesh(mesh.positions, mesh.faces), nrm = normals ?? vertexNormals(m)
  const P: number[] = [], F: number[] = [], S: number[] = []
  for (const a of arrows) {
    const length = arrowLength(a.magnitude, geometry)
    if (!(length > 0)) continue
    const path = surfaceArrowPath(m, nrm, a, length, geometry.lift ?? 0)
    if (!path) continue
    for (const piece of arrowMeshes(path, geometry)) {
      const o = P.length / 3
      for (const x of piece.positions) P.push(x)
      for (const f of piece.faces) F.push(o + f)
      for (let i = 0; i < piece.positions.length / 3; i++) S.push(a.value ?? a.magnitude)
    }
  }
  return { positions: Float32Array.from(P), faces: Uint32Array.from(F), scalar: Float32Array.from(S) }
}

/** `[n × 4]` per-vertex colours (r g b a, 0…1) of one CSS colour, its sRGB values AS GIVEN (the Surface does not convert them). */
export function solidVertexColors(css: string, n: number): Float32Array {
  const c = new Color(css).getRGB(new Color(), SRGBColorSpace), out = new Float32Array(4 * n)
  for (let i = 0; i < n; i++) out.set([c.r, c.g, c.b, 1], 4 * i)
  return out
}
