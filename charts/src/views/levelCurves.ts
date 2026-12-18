/**
 * THE LEVEL CURVE OF A SURFACE ON A VOLUME'S PLANE (L-DR03, the level curve of a scalar, realised here on the CPU for drawing): where a surface crosses the
 * plane of voxels whose index along one axis is `level`. The scalar is the volume's voxel coordinate along that axis at each vertex (the volume's
 * millimetre-to-voxel map applied to the vertex's position, once a surface, `voxelCoordinates`); the curve is its level set, one segment a face that
 * crosses it, the ends on the face's edges by linear interpolation (exact for the piecewise-linear surface). Drawn as segments in millimetres
 * (`PathLines`) over the slice the session made at the same index, so the lines lie on the slice.
 *
 * Cost: `voxelCoordinates` reads every vertex once (n x 12 operations); `levelSegments` reads every face's three vertex values once (one pass over the
 * faces, the crossing faces' positions read again): O(faces), no allocation but the output.
 */

/** a 4 x 4 matrix, row major: 16 numbers or 4 rows of 4 */
import { invertAffine as invertFull } from '../engine/tsl/compositionKernels'

export type Matrix4 = ArrayLike<number> | readonly (readonly number[])[]

const flat = (m: Matrix4): number[] => (Array.isArray(m[0]) ? (m as readonly (readonly number[])[]).flat() : Array.from(m as ArrayLike<number>))

/** the inverse of a volume's voxel-to-mm map: the TSL engine's (one realisation, not a copy) */
export function invertAffine(m: Matrix4): number[] { return invertFull(flat(m)) }

/** each vertex's voxel coordinates (i, j, k as real numbers) on the volume whose millimetre-to-voxel map is `mmToVoxel`: [n x 3] */
export function voxelCoordinates(positions: ArrayLike<number>, mmToVoxel: Matrix4): Float32Array {
  const m = flat(mmToVoxel), n = Math.floor(positions.length / 3), out = new Float32Array(3 * n)
  for (let v = 0; v < n; v++) {
    const x = positions[3 * v]!, y = positions[3 * v + 1]!, z = positions[3 * v + 2]!
    for (let r = 0; r < 3; r++) out[3 * v + r] = m[4 * r]! * x + m[4 * r + 1]! * y + m[4 * r + 2]! * z + m[4 * r + 3]!
  }
  return out
}

/**
 * the segments where the surface crosses voxel index `level` along `axis` (0, 1, 2: i, j, k): [segments x 2 x 3] millimetres, each segment one face's.
 * `coordinates` from `voxelCoordinates`. A vertex exactly on the level counts as above it, so a face meets the level in at most one segment.
 */
export function levelSegments(positions: ArrayLike<number>, faces: ArrayLike<number>, coordinates: ArrayLike<number>, axis: 0 | 1 | 2, level: number): Float32Array {
  const m = Math.floor(faces.length / 3)
  let out = new Float32Array(Math.max(6, Math.min(6 * m, 1 << 16))), used = 0
  const crossing = (p: number, q: number, sp: number, sq: number) => {
    const t = sp / (sp - sq)
    if (used + 3 > out.length) { const grown = new Float32Array(Math.min(6 * m, 2 * out.length)); grown.set(out); out = grown }
    for (let c = 0; c < 3; c++) { const from = positions[3 * p + c]!; out[used++] = from + t * (positions[3 * q + c]! - from) }
  }
  for (let f = 0; f < m; f++) {
    const a = faces[3 * f]!, b = faces[3 * f + 1]!, c = faces[3 * f + 2]!
    const sa = coordinates[3 * a + axis]! - level, sb = coordinates[3 * b + axis]! - level, sc = coordinates[3 * c + axis]! - level
    const ua = sa >= 0, ub = sb >= 0, uc = sc >= 0
    if (ua === ub && ub === uc) continue
    if (ua !== ub) crossing(a, b, sa, sb)
    if (ub !== uc) crossing(b, c, sb, sc)
    if (uc !== ua) crossing(c, a, sc, sa)
  }
  return out.slice(0, used)
}
