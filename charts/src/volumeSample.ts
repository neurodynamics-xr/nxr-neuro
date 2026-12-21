/**
 * volumeSample.ts — how `Volume` reads a value at a point, on the CPU: the rule its raymarch implements, and the ORACLE a GPU
 * check of it is held to. Pure; no three.
 *
 * The volume is `[frames × D × H × W]` (x fastest), voxel i's CENTRE at (i + ½)/N of the box along its axis.
 *
 *   nearest     the voxel the point is in
 *   trilinear   the eight voxels around the point, weighted by distance — but NEVER ACROSS A SEAM
 *
 * A SEAM is a voxel index along an axis where one piece of the volume ends and the next begins — the plane between two
 * hemispheres of an eigen axis that is a UNION of two blocks (D43), each restarting near λ ≈ 0. Interpolating across it would
 * blend the last mode of one hemisphere with the first of the other: values that are neighbours in memory and nothing else.
 * So a point's neighbours are taken from ITS segment only (the one its nearest voxel is in), clamped at the segment's ends —
 * the same clamp the box's own faces get.
 */

/** Seam indices per axis: a seam at k means voxels k − 1 and k are not neighbours. */
export interface VolumeSeams { x?: readonly number[]; y?: readonly number[]; z?: readonly number[] }

/** The segment `[lo, hi]` (voxel indices, inclusive) that voxel `n` of an axis of `N` lies in, between its seams. */
export function segmentOf(n: number, N: number, seams: readonly number[] = []): [number, number] {
  let lo = 0, hi = N - 1
  for (const k of seams) { if (n >= k && k > lo) lo = k; if (n < k && k - 1 < hi) hi = k - 1 }
  return [lo, hi]
}

/** One axis of a trilinear read at unit coordinate `u` ∈ [0, 1]: the two voxels and the weight of the second. */
export function axisTaps(u: number, N: number, seams: readonly number[] = []): { a: number; b: number; f: number } {
  const g = u * N - 0.5
  const i0 = Math.floor(g)
  const n = Math.min(N - 1, Math.max(0, Math.floor(u * N)))
  const [lo, hi] = segmentOf(n, N, seams)
  const clampTo = (i: number) => Math.min(hi, Math.max(lo, i))
  return { a: clampTo(i0), b: clampTo(i0 + 1), f: Math.min(1, Math.max(0, g - i0)) }
}

export interface VolumeGrid { values: ArrayLike<number>; W: number; H: number; D: number; frame?: number; seams?: VolumeSeams }

const at = (g: VolumeGrid, x: number, y: number, z: number) => g.values[(g.frame ?? 0) * g.W * g.H * g.D + z * g.H * g.W + y * g.W + x]!

/** The value at unit coordinates `(u, v, w)` ∈ [0, 1]³ — nearest, or trilinear within the point's segments. */
export function sampleVolume(g: VolumeGrid, u: number, v: number, w: number, interpolate: boolean): number {
  if (!interpolate) {
    const ix = Math.min(g.W - 1, Math.max(0, Math.floor(u * g.W))), iy = Math.min(g.H - 1, Math.max(0, Math.floor(v * g.H))), iz = Math.min(g.D - 1, Math.max(0, Math.floor(w * g.D)))
    return at(g, ix, iy, iz)
  }
  const X = axisTaps(u, g.W, g.seams?.x), Y = axisTaps(v, g.H, g.seams?.y), Z = axisTaps(w, g.D, g.seams?.z)
  const lx = (y: number, z: number) => at(g, X.a, y, z) * (1 - X.f) + at(g, X.b, y, z) * X.f
  const ly = (z: number) => lx(Y.a, z) * (1 - Y.f) + lx(Y.b, z) * Y.f
  return ly(Z.a) * (1 - Z.f) + ly(Z.b) * Z.f
}

/**
 * A VOID VOXEL — a value that is not a number (a field read outside the conductor, outside the mesh): the shader's comparisons and weighted reads give no answer on NaN, so a
 * volume holding some is read with `voidValue` in their place. The copy is made only when there is one; the array given is never written.
 */
export function withVoidValue(values: Float32Array, voidValue: number): Float32Array {
  let first = -1
  for (let k = 0; k < values.length; k++) if (!Number.isFinite(values[k]!)) { first = k; break }
  if (first < 0) return values
  const out = new Float32Array(values)
  for (let k = first; k < out.length; k++) if (!Number.isFinite(out[k]!)) out[k] = voidValue
  return out
}
