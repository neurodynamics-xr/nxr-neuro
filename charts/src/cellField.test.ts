import { describe, expect, it } from 'vitest'
import { edgeCellMesh, faceCellMesh, primalRankOf } from './cellField'

const positions = Float32Array.from([0, 0, 0, 1, 0, 0, 0, 1, 0, 1, 1, 0])
const faces = Uint32Array.from([0, 1, 2, 1, 3, 2])

describe('primalRankOf', () => {
  it('draws a dual cell on the primal cell it counts as', () => {
    expect(['0', '1', '2', '0*', '1*', '2*'].map(primalRankOf)).toEqual([0, 1, 2, 2, 1, 0])
  })
  it('refuses a stacked key and a product key, naming why', () => {
    expect(() => primalRankOf('0+1+2')).toThrow(/stacked.*several fields/)
    expect(() => primalRankOf('0,0')).toThrow(/product/)
    expect(() => primalRankOf('3')).toThrow(/rank 0 to 2/)
  })
})

describe('cell meshes', () => {
  it('gives each face its own three vertices carrying its value', () => {
    const m = faceCellMesh(positions, faces, [5, 7])
    expect(m.positions.length).toBe(18)
    expect(Array.from(m.scalar)).toEqual([5, 5, 5, 7, 7, 7])
    expect(() => faceCellMesh(positions, faces, [1])).toThrow(/2 faces/)
  })
  it('gives each edge a strip of four vertices in the surface plane carrying its value', () => {
    const m = edgeCellMesh(positions, faces, [0, 1, 1, 2], [3, 4], { width: 0.1, lift: 0 })
    expect(m.faces.length).toBe(12)
    expect(Array.from(m.scalar)).toEqual([3, 3, 3, 3, 4, 4, 4, 4])
    expect(m.positions[2]).toBeCloseTo(0)
    expect(Math.abs(m.positions[1]! - m.positions[4]!)).toBeCloseTo(0.1)
  })
})
