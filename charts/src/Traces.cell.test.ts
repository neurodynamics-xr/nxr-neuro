/**
 * A Traces drawable's CELLS (D94): values on the Line's vertices join as a polyline; values on its EDGES are a
 * STEP — flat across their cell, a riser between. Pinned on the geometry, which is what decides it
 * (a shader cannot be unit-tested; the x arithmetic reads the `aX` slots these carry).
 */
import { describe, it, expect } from 'vitest'
import { buildGeometry } from './Traces'

const attrs = (g: ReturnType<typeof buildGeometry>) => ({
  idx: Array.from(g.getAttribute('aIdx').array as Float32Array),
  x: Array.from(g.getAttribute('aX').array as Float32Array),
})

describe('Traces geometry by cell', () => {
  it("'0' — vertices: a polyline, each vertex at its own sample (unchanged)", () => {
    const { idx, x } = attrs(buildGeometry(2, 3, '0'))
    expect(idx).toEqual([0, 1, 1, 2, 3, 4, 4, 5])
    expect(x).toEqual([0, 1, 1, 2, 0, 1, 1, 2])
  })

  it("'1' — edges: each value flat across its cell [k, k+1), a riser to the next; n values span n + 1 slots", () => {
    const { idx, x } = attrs(buildGeometry(1, 3, '1'))
    //            value 0 across    riser 0→1     value 1 across    riser 1→2     value 2 across
    expect(idx).toEqual([0, 0, 0, 1, 1, 1, 1, 2, 2, 2])
    expect(x).toEqual([0, 1, 1, 1, 1, 2, 2, 2, 2, 3])
    const two = attrs(buildGeometry(2, 3, '1'))
    expect(two.idx.slice(10)).toEqual([3, 3, 3, 4, 4, 4, 4, 5, 5, 5])            // channel 1 reads its own row
    expect(two.x.slice(10)).toEqual([0, 1, 1, 1, 1, 2, 2, 2, 2, 3])              // at the same LOCAL slots
  })

  it('the default is vertices', () => {
    expect(attrs(buildGeometry(1, 4)).idx).toEqual([0, 1, 1, 2, 2, 3])
  })
})
