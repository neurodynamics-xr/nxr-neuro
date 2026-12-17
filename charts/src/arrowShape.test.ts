import { describe, expect, it } from 'vitest'
import { arrowGeometry, glyphPoint } from './arrowShape'

describe('arrowGeometry', () => {
  it('is the ink arrow alone with no pad', () => {
    const g = arrowGeometry()
    expect(g.getAttribute('position').count).toBe(9)
    expect([...(g.getAttribute('ink').array as Float32Array)]).toEqual(Array(9).fill(1))
  })
  it('puts a halo, one pad wide all round, before the ink', () => {
    const pad = 0.05, g = arrowGeometry(pad), p = g.getAttribute('position').array as Float32Array, ink = g.getAttribute('ink').array as Float32Array
    expect([...ink]).toEqual([...Array(9).fill(0), ...Array(9).fill(1)])
    const xs = (from: number) => Array.from({ length: 9 }, (_, i) => p[3 * (from + i)]!), ys = (from: number) => Array.from({ length: 9 }, (_, i) => p[3 * (from + i) + 1]!)
    expect(Math.min(...xs(0))).toBeCloseTo(-pad)                      // the tail, one pad back
    expect(Math.max(...xs(0))).toBeGreaterThan(1 + pad)               // the tip, past one pad (a sharp corner)
    expect(Math.max(...ys(0))).toBeGreaterThan(Math.max(...ys(9)) + pad * 0.99)
    /* the tip's halo is one pad from the head's slanted side: distance from (tip, 0) to the line through (0.5, 0.18)–(1, 0) */
    const tip = Math.max(...xs(0)), [x1, y1, x2, y2] = [0.5, 0.18, 1, 0]
    const dist = Math.abs((y2 - y1) * tip - (x2 - x1) * 0 + x2 * y1 - y2 * x1) / Math.hypot(y2 - y1, x2 - x1)
    expect(dist).toBeCloseTo(pad, 6)
  })
})

describe('a fixed head: only the shaft stretches (glyphPoint, 2026-11-12)', () => {
  const head = { length: 1.2, headWidth: 0.9, shaftWidth: 0.25 }
  it('proportional without a head: the shape × s', () => { const [x, y] = glyphPoint(1, 0.18, 1, 5); expect(x).toBe(5); expect(y).toBeCloseTo(0.9) })
  it('the head keeps its size whatever the length', () => {
    for (const s of [3, 5, 10]) {
      const tip = glyphPoint(1, 0, 1, s, head), base = glyphPoint(0.5, 0.18, 1, s, head)
      expect(tip[0]).toBeCloseTo(s); expect(tip[0] - base[0]).toBeCloseTo(1.2); expect(base[1]).toBeCloseTo(0.45)
      expect(glyphPoint(0, 0.05, 0, s, head)).toEqual([0, 0.125])                       // the shaft's tail, its half width
      expect(glyphPoint(0.6, 0, 0, s, head)[0]).toBeCloseTo(s - 1.2 + 0.24)             // the shaft runs into the head by a fifth of it
    }
  })
  it('an arrow shorter than twice its head: the head shrinks with it', () => {
    const s = 1, tip = glyphPoint(1, 0, 1, s, head), base = glyphPoint(0.5, 0.18, 1, s, head)
    expect(tip[0] - base[0]).toBeCloseTo(0.5); expect(base[1]).toBeCloseTo(0.45 * (0.5 / 1.2))
  })
})
