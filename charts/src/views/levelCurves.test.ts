import { describe, expect, it } from 'vitest'
import { invertAffine, levelSegments, voxelCoordinates } from './levelCurves'

// an octahedron of radius 10 around the origin
const P = Float64Array.from([10, 0, 0, -10, 0, 0, 0, 10, 0, 0, -10, 0, 0, 0, 10, 0, 0, -10])
const F = Int32Array.from([0, 2, 4, 2, 1, 4, 1, 3, 4, 3, 0, 4, 2, 0, 5, 1, 2, 5, 3, 1, 5, 0, 3, 5])
// 2 mm voxels, voxel (0, 0, 0) at (-20, -20, -20) mm
const VOXEL_TO_MM = [2, 0, 0, -20, 0, 2, 0, -20, 0, 0, 2, -20, 0, 0, 0, 1]

describe('the level curve of a surface on a volume plane (L-DR03)', () => {
  it('inverts the voxel-to-mm map', () => {
    const inv = invertAffine(VOXEL_TO_MM)
    expect(inv.slice(0, 4)).toEqual([0.5, 0, 0, 10])
    const rotated = [0, -1, 0, 5, 1, 0, 0, -3, 0, 0, 3, 7, 0, 0, 0, 1], back = invertAffine(rotated)
    const p = [2, 5, -1], mm = [0, 1, 2].map((r) => rotated[4 * r]! * p[0]! + rotated[4 * r + 1]! * p[1]! + rotated[4 * r + 2]! * p[2]! + rotated[4 * r + 3]!)
    const again = [0, 1, 2].map((r) => back[4 * r]! * mm[0]! + back[4 * r + 1]! * mm[1]! + back[4 * r + 2]! * mm[2]! + back[4 * r + 3]!)
    again.forEach((v, r) => expect(v).toBeCloseTo(p[r]!, 12))
  })

  it('cuts the octahedron above its equator in a square, one segment a crossing face', () => {
    const coordinates = voxelCoordinates(P, invertAffine(VOXEL_TO_MM))
    expect(Array.from(coordinates.slice(0, 3))).toEqual([15, 10, 10])   // (10, 0, 0) mm is voxel (15, 10, 10)
    const k = levelSegments(P, F, coordinates, 2, 12.5)                    // z = 5 mm: the four upper faces cross it, at half the radius
    expect(k.length).toBe(4 * 6)
    for (let s = 0; s < k.length; s += 3) {
      expect(k[s + 2]).toBeCloseTo(5, 6)
      expect(Math.abs(k[s]!) + Math.abs(k[s + 1]!)).toBeCloseTo(5, 6)    // on the square |x| + |y| = 5
    }
  })

  it('finds no segment off the surface', () => {
    const coordinates = voxelCoordinates(P, invertAffine(VOXEL_TO_MM))
    expect(levelSegments(P, F, coordinates, 0, 18).length).toBe(0)        // x = 16 mm, past the surface
  })
})
