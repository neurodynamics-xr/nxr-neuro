import { describe, it, expect } from 'vitest'
import { Axes } from './Axes'
import type { Limits } from './limits'
import { pixelsPerDataUnit, placedLimits, placementFromAttributes } from './axisPlacement'

/**
 * An axis PLACED in screen length (`axisPlacement.ts`): a time axis at a paper speed shows the seconds a plot box holds
 * at that speed. Tested on the real `Axes` prototype against a stand-in, as `Axes.dataAspect.test.ts` does.
 */
const MARGINS = { top: 16, right: 18, bottom: 44, left: 52 }
function host(o: { w: number; h: number; xlim: Limits; ylim: Limits; placement?: unknown; dataAspect?: number | null }) {
  return Object.assign(Object.create(Axes.prototype) as object, {
    margins: MARGINS, colorbar: false, title: '', titleVisible: false, projection: '2d',
    dataAspect: o.dataAspect ?? null, placement: o.placement ?? null,
    _xdata: o.xlim, _ydata: o.ylim,
    viewportPx: () => ({ left: 0, top: 0, w: o.w, h: o.h }),
  }) as unknown as Axes
}
const at = (h: Axes, x: number, y: number): [number, number] =>
  (Axes.prototype.dataToScreen as (this: Axes, x: number, y: number) => [number, number]).call(h, x, y)

describe('axis placement', () => {
  it('reads a placement from the core attributes and converts its target to CSS pixels', () => {
    const p = placementFromAttributes({ axes: [{ scale: 30, unit: 'mm/s', offset: 0 }], from_unit: 's', to_unit: 'mm' })
    expect(p).toEqual({ scale: 30, unit: 'mm/s' })
    expect(pixelsPerDataUnit(p!)).toBeCloseTo(30 * 96 / 25.4, 9)
    expect(pixelsPerDataUnit({ scale: 120, unit: 'px/s' })).toBe(120)
    expect(() => pixelsPerDataUnit({ scale: 1, unit: 'uV/s' })).toThrow()
    expect(placementFromAttributes(null)).toBeNull()
  })

  it('keeps the lower limit and spans the box at the speed', () => {
    expect(placedLimits([2, 5], 600, 120)).toEqual([2, 7])
  })

  it('places the time axis at 120 px/s: pixels per second measured off the mapping', () => {
    const plotWidth = 600 - MARGINS.left - MARGINS.right
    const h = host({ w: 600, h: 300, xlim: [0, 100], ylim: [0, 1], placement: { x: { scale: 120, unit: 'px/s' } } })
    const [x0] = at(h, 0, 0)
    const [x1] = at(h, 1, 0)
    expect(x1 - x0).toBeCloseTo(120, 6)
    const [xEnd] = at(h, plotWidth / 120, 0)
    expect(xEnd - x0).toBeCloseTo(plotWidth, 6)
  })

  it('dataAspect is the ratio of two placements: placing x and locking the aspect gives y the same pixels per unit', () => {
    const h = host({ w: 600, h: 300, xlim: [0, 10], ylim: [0, 10], placement: { x: { scale: 20, unit: 'px/s' } }, dataAspect: 1 })
    const [x0, y0] = at(h, 0, 0)
    const [x1, y1] = at(h, 1, 1)
    expect(x1 - x0).toBeCloseTo(20, 6)   // the placement holds
    expect(y0 - y1).toBeCloseTo(20, 6)   // and the lock gives y the same
  })
})
