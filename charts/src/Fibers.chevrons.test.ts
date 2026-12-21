import { describe, it, expect } from 'vitest'
import { chevronSegments, chevronColours, wideSegments } from './Fibers'

// two straight 1 m-spaced fibres along +x (3 points, 2 m long, metres): fibre 0 flows +x, fibre 1 flows −x, fibre 2 no value
const P = Float32Array.from([0,0,0, 1,0,0, 2,0,0,  0,1,0, 1,1,0, 2,1,0,  0,2,0, 1,2,0, 2,2,0])
describe('chevron notches', () => {
  it('one tip every spacing (first at half), four wing segments each, none for an unsigned fibre', () => {
    const s = chevronSegments(P, 3, [1, -1, 0], { spacingMm: 1000, sizeMm: 100 })
    expect(s.length / 24).toBe(4)               // 2 fibres × tips at 0.5 and 1.5 m
  })
  it('points along the flow: the wings trail behind the tip by the size', () => {
    const f = (sg: number) => chevronSegments(P.subarray(0, 9), 3, [sg], { spacingMm: 2000, sizeMm: 100 })
    const a = f(1), b = f(-1)
    expect(a[0]).toBeCloseTo(1); expect(a[3]).toBeLessThan(a[0]!)    // tip at x=1, wing end behind (smaller x)
    expect(b[3]).toBeGreaterThan(b[0]!)                                // reversed: wings ahead
    expect(Math.hypot(a[3]! - a[0]!, a[4]! - a[1]!, a[5]! - a[2]!)).toBeCloseTo(0.1 * Math.sqrt(1 + 0.25 ** 2), 4)   // openness 0.25 by default
  })
  it('refuses a non-positive spacing', () => { expect(() => chevronSegments(P, 3, [1], { spacingMm: 0, sizeMm: 1 })).toThrow() })
})

describe('chevron notches: the line\'s own colour and defaults', () => {
  it('records the source fibre of every vertex, so a notch takes its fibre\'s colour', () => {
    const ids: number[] = []
    const s = chevronSegments(P, 3, [1, 0, -1], { spacingMm: 2000, sizeMm: 100 }, ids)
    expect(ids.length).toBe(s.length / 3)
    expect(new Set(ids)).toEqual(new Set([0, 2]))
  })
  it('spacing and size default to 15 mm and 1.2 mm', () => {
    const mm = Float32Array.from([0, 0, 0, 40, 0, 0])       // a 40 mm fibre, points in mm
    const s = chevronSegments(mm, 2, [1], { metresPerUnit: 0.001 })
    expect(s.length / 24).toBe(3)                           // tips at 7.5, 22.5, 37.5 mm
    expect(Math.hypot(s[3]! - s[0]!, s[4]! - s[1]!, s[5]! - s[2]!)).toBeCloseTo(1.2 * Math.sqrt(1 + 0.25 ** 2), 3)
  })
})

describe('chevron openness', () => {
  const wing = (open?: number) => { const a = chevronSegments(P.subarray(0, 9), 3, [1], { spacingMm: 2000, sizeMm: 100, ...(open ? { openness: open } : {}) }); return Math.hypot(a[4]! - a[1]!, a[5]! - a[2]!) }
  it('the wing\'s half-width is openness × length: 0.25 by default (a closed, acute tip), 0.5 when asked', () => {
    expect(wing()).toBeCloseTo(0.025, 5); expect(wing(0.5)).toBeCloseTo(0.05, 5)
  })
  it('refuses a non-positive openness', () => { expect(() => chevronSegments(P, 3, [1], { openness: 0 })).toThrow() })
})

describe('the line\'s colour at a notch', () => {
  it('a notch takes the colour of its line\'s point nearest the tip, exactly', () => {
    const colors = Float32Array.from({ length: 27 }, (_, i) => i / 27)            // a distinct colour a point
    const at: number[] = [], seg = chevronSegments(P, 3, [1, -1, 0], { spacingMm: 1000, sizeMm: 100 }, undefined, at)
    expect(at.length).toBe(seg.length / 3)
    const c = chevronColours(colors, at)
    for (let i = 0; i < at.length; i++) {
      expect(Array.from(c.subarray(3 * i, 3 * i + 3))).toEqual(Array.from(colors.subarray(3 * at[i]!, 3 * at[i]! + 3)))
      const tip = seg.subarray(6 * Math.floor(i / 2), 6 * Math.floor(i / 2) + 3), v = at[i]!
      expect(Math.hypot(tip[0]! - P[3 * v]!, tip[1]! - P[3 * v + 1]!, tip[2]! - P[3 * v + 2]!)).toBeLessThanOrEqual(0.5 + 1e-6)   // the nearest point
    }
    expect(new Set(at.map((v) => Math.floor(v / 3)))).toEqual(new Set([0, 1]))
  })
})

describe('wide lines: the segments and their colours', () => {
  const colors = Float32Array.from({ length: 27 }, (_, i) => i / 27)
  it('each kept fibre\'s consecutive point pairs, the ends coloured by their points', () => {
    const w = wideSegments(P, 3, colors, null)
    expect(w.positions.length).toBe(3 * 2 * 6)                       // 3 fibres × 2 segments × two ends
    expect(Array.from(w.positions.subarray(0, 6))).toEqual([0, 0, 0, 1, 0, 0])
    expect(Array.from(w.colors.subarray(0, 6))).toEqual(Array.from(colors.subarray(0, 6)))
  })
  it('only the fibres shown (a subset), every stride-th of them', () => {
    const w = wideSegments(P, 3, colors, [2, 0], 1)
    expect(w.positions.length).toBe(2 * 2 * 6)
    expect(Array.from(w.positions.subarray(0, 3))).toEqual([0, 2, 0])  // fibre 2 first, as listed
    expect(wideSegments(P, 3, colors, null, 2).positions.length).toBe(2 * 2 * 6)   // fibres 0 and 2
  })
})
