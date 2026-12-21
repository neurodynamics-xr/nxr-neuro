import { vertexNormals } from './surfaceArrows'

/**
 * A FIELD DRAWN ON THE CELLS IT SITS ON (cell key, D92): which primal cell a key is drawn on, and the mesh that gives each cell one flat value for the Surface's GPU
 * colormap (the value goes in as the Surface's per-vertex `scalar`; nothing is coloured on the CPU).
 *
 * A DUAL cell is drawn on the primal cell the surface COUNTS it as (a dual k-cell counts as a primal (2 − k)-cell): a dual vertex ('0*', one in each face) on its face, a dual
 * edge ('1*') on its edge, a dual face ('2*', the patch around a vertex) on its vertex (the per-vertex scalar, interpolated).
 * A STACKED key ('0+1+2') or a product's ('0,0') is several fields (or a field on a product), never one picture: refused.
 */
export function primalRankOf(key: string): 0 | 1 | 2 {
  if (key.includes('+')) throw new Error(`cell key '${key}' is stacked (ranks 0, 1, 2 of one manifold in one array): a mixed form is several fields, draw each rank as its own field`)
  if (key.includes(',')) throw new Error(`cell key '${key}' is a product's (one part per factor): draw a field on one surface's cells`)
  const m = /^([0-2])(\*?)$/.exec(key)
  if (!m) throw new Error(`cell key '${key}' is not a rank 0 to 2 cell of a surface, with an optional '*' for the dual`)
  const rank = Number(m[1])
  return (m[2] ? 2 - rank : rank) as 0 | 1 | 2
}

export interface CellFieldMesh { positions: Float32Array; faces: Uint32Array; scalar: Float32Array }

/** ONE FLAT COLOUR PER FACE: every face its own three vertices (3F of them), each carrying the face's value. */
export function faceCellMesh(positions: ArrayLike<number>, faces: ArrayLike<number>, values: ArrayLike<number>): CellFieldMesh {
  const F = faces.length / 3
  if (values.length !== F) throw new Error(`faceCellMesh: ${values.length} values for ${F} faces`)
  const p = new Float32Array(9 * F), scalar = new Float32Array(3 * F), idx = new Uint32Array(3 * F)
  for (let f = 0; f < F; f++) for (let i = 0; i < 3; i++) {
    const v = faces[3 * f + i]!, c = 3 * f + i
    for (let k = 0; k < 3; k++) p[3 * c + k] = positions[3 * v + k]!
    scalar[c] = values[f]!; idx[c] = c
  }
  return { positions: p, faces: idx, scalar }
}

export interface EdgeCellOptions {
  /** the strip's width in the mesh's units (default 0.3% of the bounding diagonal) */
  width?: number
  /** how far it stands off the surface along the vertex normals (default 0.15% of the diagonal) */
  lift?: number
}

/** ONE FLAT COLOURED SEGMENT PER EDGE lying in the surface: `edges` [E × 2] vertex indices, a strip `width` wide in the tangent plane (4 vertices an edge, carrying the edge's value). */
export function edgeCellMesh(positions: ArrayLike<number>, faces: ArrayLike<number>, edges: ArrayLike<number>, values: ArrayLike<number>, opts: EdgeCellOptions = {}): CellFieldMesh {
  const E = edges.length / 2
  if (values.length !== E) throw new Error(`edgeCellMesh: ${values.length} values for ${E} edges`)
  const lo = [Infinity, Infinity, Infinity], hi = [-Infinity, -Infinity, -Infinity]
  for (let i = 0; i < positions.length; i++) { const k = i % 3; lo[k] = Math.min(lo[k]!, positions[i]!); hi[k] = Math.max(hi[k]!, positions[i]!) }
  const diagonal = Math.hypot(hi[0]! - lo[0]!, hi[1]! - lo[1]!, hi[2]! - lo[2]!)
  const half = (opts.width ?? 0.003 * diagonal) / 2, lift = opts.lift ?? 0.0015 * diagonal
  const normals = vertexNormals({ positions, faces } as Parameters<typeof vertexNormals>[0])
  const p = new Float32Array(12 * E), scalar = new Float32Array(4 * E), idx = new Uint32Array(6 * E)
  for (let e = 0; e < E; e++) {
    const a = edges[2 * e]!, b = edges[2 * e + 1]!
    const d = [0, 1, 2].map((k) => positions[3 * b + k]! - positions[3 * a + k]!)
    const length = Math.hypot(d[0]!, d[1]!, d[2]!) || 1
    const ends = [a, b].map((v) => [0, 1, 2].map((k) => positions[3 * v + k]! + lift * normals[3 * v + k]!))
    const n = [0, 1, 2].map((k) => normals[3 * a + k]! + normals[3 * b + k]!)
    const side = [d[1]! * n[2]! - d[2]! * n[1]!, d[2]! * n[0]! - d[0]! * n[2]!, d[0]! * n[1]! - d[1]! * n[0]!]   // d × n, in the tangent plane
    const s = half / (Math.hypot(side[0]!, side[1]!, side[2]!) || length)
    const corners = [[0, -1], [0, 1], [1, 1], [1, -1]] as const   // end, side
    corners.forEach(([end, sign], i) => {
      for (let k = 0; k < 3; k++) p[12 * e + 3 * i + k] = ends[end]![k]! + sign * s * side[k]!
      scalar[4 * e + i] = values[e]!
    })
    idx.set([0, 1, 2, 0, 2, 3].map((i) => 4 * e + i), 6 * e)
  }
  return { positions: p, faces: idx, scalar }
}
