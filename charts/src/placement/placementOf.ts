import { BufferAttribute, BufferGeometry } from 'three/webgpu'
import { gridPlacement, type GridPlacement } from './gridPlacement'
import { linePlacement, type LinePlacement } from './linePlacement'
import { meshPlacement, vertexNormals, type MeshPlacement } from './meshPlacement'
import { pointsPlacement, type PointsPlacement } from './pointsPlacement'
import { cellCount, checkManifold, type ManifoldDescription } from '../objects/describe'

/** A product's factors, in order (a series is points x line, a raster line x line), each made into its placement on request (with its own arrays). */
export interface ProductPlacement { readonly kind: 'product'; readonly factors: readonly ManifoldDescription[]; factor(index: number, arrays?: PlacementArrays): AnyPlacement }
export type AnyPlacement = PointsPlacement | LinePlacement | MeshPlacement | GridPlacement | ProductPlacement

/** The arrays a placement is placed by, when they have arrived: points' and a surface's `positions` [n x 3], a surface's `faces` [m x 3]. */
export interface PlacementArrays { positions?: Float32Array; faces?: Uint32Array }

/**
 * THE ONE CONVERSION of a volume's placement. The lattice is stored row-major, shape [ni, nj, nk], the last axis (k) fastest, and `voxel_to_mm`
 * (row-major 4 x 4) takes a voxel's index (i, j, k) to millimetres. A grid placement is first-axis-fastest, so its (x, y, z) are (k, j, i): the
 * placement has nx = nk, ny = nj, nz = ni, a voxel's centre at its index (each axis from -1/2 to n - 1/2), and its placement is `voxel_to_mm` with the
 * columns of i and k exchanged. Nothing else converts a volume's placement.
 */
export function latticeToWorld(shape: readonly number[], voxelToMm: readonly (readonly number[])[]): GridPlacement {
  if (shape.length !== 3) throw new Error(`latticeToWorld: a volume's shape [ni, nj, nk], got [${shape.join(', ')}]`)
  if (voxelToMm.length !== 4 || voxelToMm.some((r) => r.length !== 4)) throw new Error('latticeToWorld: voxel_to_mm is 4 x 4, row-major')
  const [ni, nj, nk] = shape as [number, number, number]
  const toWorld = voxelToMm.flatMap((r) => [r[2]!, r[1]!, r[0]!, r[3]!])
  return gridPlacement({ nx: nk, ny: nj, nz: ni, x: [-0.5, nk - 0.5], y: [-0.5, nj - 0.5], z: [-0.5, ni - 0.5], toWorld })
}

/**
 * THE ONE PLACE a description becomes a placement. A placement whose arrays have not arrived is made from the attributes alone where it can be (a line, a
 * volume, a sized but unmeasured surface); points need their positions. Every count is the description's, checked against an array that comes.
 */
export function placementOf(d: ManifoldDescription, arrays: PlacementArrays = {}): AnyPlacement {
  checkManifold(d)
  const n = cellCount(d, 0)
  switch (d.kind) {
    case 'points': {
      if (!arrays.positions) throw new Error(`placementOf: points ${d.name} are placed by their positions, which have not arrived`)
      if (n !== undefined && arrays.positions.length !== 3 * n) throw new Error(`placementOf: points ${d.name} are ${n}, positions hold ${arrays.positions.length / 3}`)
      return pointsPlacement(arrays.positions)
    }
    case 'line':
      return linePlacement({ count: n!, origin: d.origin!, spacing: d.spacing!, unit: d.unit ?? '', dimension: d.dimension ?? '' })
    case 'volume':
      if (!d.voxel_to_mm) throw new Error(`placementOf: volume ${d.name} states no voxel_to_mm; place it by its transition (latticeToWorld)`)
      return latticeToWorld(d.shape!, d.voxel_to_mm)
    case 'surface': {
      const faces = cellCount(d, 2)
      if (n === undefined || faces === undefined) throw new Error(`placementOf: surface ${d.name} states no count of vertices and faces`)
      const geometry = new BufferGeometry(), positions = arrays.positions ?? new Float32Array(3 * n)
      if (positions.length !== 3 * n) throw new Error(`placementOf: surface ${d.name} has ${n} vertices, positions hold ${positions.length / 3}`)
      if (arrays.faces && arrays.faces.length !== 3 * faces) throw new Error(`placementOf: surface ${d.name} has ${faces} faces, the index holds ${arrays.faces.length / 3}`)
      geometry.setAttribute('position', new BufferAttribute(positions, 3))
      if (arrays.faces) {
        geometry.setIndex(new BufferAttribute(arrays.faces, 1))
        if (arrays.positions) geometry.setAttribute('normal', new BufferAttribute(vertexNormals(positions, arrays.faces), 3))   // lit vertex by vertex
      }
      geometry.computeBoundingSphere()
      return meshPlacement(geometry, { unmeasured: !arrays.positions })
    }
    case 'product':
      return { kind: 'product', factors: d.factors!, factor: (index, arrays = {}) => placementOf(d.factors![index]!, arrays) }
    default:
      throw new Error(`placementOf: no placement for a ${d.kind} (${d.name})`)
  }
}
