import { describe, it, expect } from 'vitest'
import { boxPlotLayers } from './boxPlot'

describe('boxPlotLayers', () => {
  const stats = [{ low: 0, q1: 2, median: 5, q3: 8, high: 10 }, { low: 1, q1: 3, median: 4, q3: 6, high: 9 }]
  it('normalises every layer onto the shared value span', () => {
    const { lo, hi, layers } = boxPlotLayers(stats)
    expect([lo, hi]).toEqual([0, 10])
    expect(Array.from(layers.boxes.baseline)).toEqual([0.2, 0.3].map(Math.fround))
    expect(layers.boxes.size[0]).toBeCloseTo(0.6)
    expect(layers.whiskers.size[1]).toBeCloseTo(0.8)
    expect(layers.medians.baseline[0]).toBeCloseTo(0.5)
  })
  it('refuses unordered statistics and an empty plot', () => {
    expect(() => boxPlotLayers([{ low: 0, q1: 5, median: 2, q3: 8, high: 10 }])).toThrow(/not ordered/)
    expect(() => boxPlotLayers([])).toThrow(/no groups/)
  })
})
