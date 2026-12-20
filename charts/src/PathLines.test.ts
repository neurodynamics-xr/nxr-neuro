import { describe, it, expect } from 'vitest'
import { segmentPairs } from './PathLines'

describe('segmentPairs', () => {
  it('makes n − 1 segments from n points, and none from fewer than two', () => {
    const p = segmentPairs([[0, 0, 0, 1, 0, 0, 1, 1, 0], [5, 5, 5], [2, 2, 2, 3, 3, 3]])
    expect(p.length).toBe(3 * 6)
    expect([...p.slice(0, 12)]).toEqual([0, 0, 0, 1, 0, 0, 1, 0, 0, 1, 1, 0])
    expect([...p.slice(12)]).toEqual([2, 2, 2, 3, 3, 3])
  })
})

import { PathLines, segmentColors } from './PathLines'
import type { Axes } from './Axes'

describe('PathLines options', () => {
  const axes = { figure: { requestRender() {} }, invalidate() {} } as unknown as Axes
  it('takes world units and dash options, and the dash offset is live', () => {
    const d = new PathLines(axes, { width: 0.2, worldUnits: true, dashed: true, dashSize: 2, gapSize: 1 })
    const m = (d as any)._material
    expect([m.worldUnits, m.dashed, m.dashSize, m.gapSize, m.linewidth]).toEqual([true, true, 2, 1, 0.2])
    expect(m.dashOffset).toBeGreaterThan(0)                      // wired into the shader
    d.dashOffset = 5; expect(m.dashOffset).toBe(5)
    d.set([[0, 0, 0, 3, 0, 0, 3, 4, 0]])
    expect(Array.from((d as any)._lines.geometry.attributes.instanceDistanceEnd.data.array)).toEqual([0, 3, 3, 7])   // distance runs on along the strip
    d.setStyle({ dashed: false, worldUnits: false, width: 2 }); expect(m.dashed).toBe(false); expect(m.linewidth).toBe(2)
  })
  it('gives each segment its two ends colours', () => {
    expect([...segmentColors([[0, 0, 0, 1, 0, 0, 2, 0, 0]], [[1, 0, 0, 0, 1, 0, 0, 0, 1]])]).toEqual([1, 0, 0, 0, 1, 0, 0, 1, 0, 0, 0, 1])
  })
  it('states the range its colours were taken from to the colorbar, while it draws them', () => {
    const d = new PathLines(axes, { colorKey: [2, 9] })
    expect(d.colorKey()).toBeNull()                                     // nothing drawn yet
    d.set([[0, 0, 0, 1, 0, 0]], [[1, 0, 0, 0, 1, 0]])
    expect(d.colorKey()).toEqual([2, 9])
    d.set([[0, 0, 0, 1, 0, 0]], [[1, 0, 0, 0, 1, 0]], [-1, 3])
    expect(d.colorKey()).toEqual([-1, 3])
    d.set([[0, 0, 0, 1, 0, 0]])                                         // one colour of its own: no key
    expect(d.colorKey()).toBeNull()
    const keyless = new PathLines(axes)
    keyless.set([[0, 0, 0, 1, 0, 0]], [[1, 0, 0, 0, 1, 0]])
    expect(keyless.colorKey()).toBeNull()
    keyless.setColorKey([0, 1]); expect(keyless.colorKey()).toEqual([0, 1])
  })
})
