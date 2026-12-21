import { describe, it, expect } from 'vitest'
import { polarPlacement, sectorBounds } from './polarPlacement'

describe('polarPlacement', () => {
  it('a full disc is framed by its radius', () => {
    const b = sectorBounds([0, 1], [0, 2 * Math.PI], [0, 0])
    expect(b.xlim[0]).toBeCloseTo(-1); expect(b.xlim[1]).toBeCloseTo(1)
    expect(b.ylim[0]).toBeCloseTo(-1); expect(b.ylim[1]).toBeCloseTo(1)
  })
  it('a quarter sector is framed by its corners and the axes it crosses, not the disc', () => {
    const b = sectorBounds([0.5, 2], [0, Math.PI / 2], [0, 0])
    expect(b.xlim[0]).toBeCloseTo(0); expect(b.xlim[1]).toBeCloseTo(2)
    expect(b.ylim[0]).toBeCloseTo(0); expect(b.ylim[1]).toBeCloseTo(2)
  })
  it('a sweep across +y reaches the outer radius there, and the pole offsets the frame', () => {
    const b = sectorBounds([0, 1], [Math.PI / 4, (3 * Math.PI) / 4], [10, 20])
    expect(b.ylim[1]).toBeCloseTo(21)
    expect(b.xlim[0]).toBeCloseTo(10 - Math.SQRT1_2)
  })
  it('counts angle x radius, is not affine, and refuses a non-integer shape', () => {
    const p = polarPlacement([8, 3])
    expect(p.count).toBe(24); expect(p.affine).toBe(false)
    expect(() => polarPlacement([2.5, 3])).toThrow(/positive integers/)
    expect(() => polarPlacement([0, 3])).toThrow(/positive integers/)
  })
})
