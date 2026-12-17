import { describe, it, expect } from 'vitest'
import { packSprites } from './PointSprites'

describe('packSprites', () => {
  it('packs position+radius and colours, parks unused slots at radius 0, drops past capacity', () => {
    const s = (x: number) => ({ position: [x, 2, 3] as const, radius: 5, core: [1, 1, 1, 1] as const, casing: [0, 0, 0, 1] as const })
    const p = packSprites([s(1), s(2), s(3)], 2)
    expect(p.count).toBe(2)
    expect([...p.pos.slice(0, 4)]).toEqual([1, 2, 3, 5])
    expect([...p.pos.slice(4, 8)]).toEqual([2, 2, 3, 5])
    expect([...p.casing.slice(0, 4)]).toEqual([0, 0, 0, 1])
    expect(packSprites([s(1)], 3).pos[7]).toBe(0)
  })
  it('packs the shape code', () => {
    const s = { position: [0, 0, 0] as const, radius: 5, core: [1, 1, 1, 1] as const, casing: [0, 0, 0, 1] as const }
    const p = packSprites([s, { ...s, shape: 'square' }, { ...s, shape: 'cross' }], 3)
    expect([p.dims[2], p.dims[6], p.dims[10]]).toEqual([0, 1, 2])
  })
})
