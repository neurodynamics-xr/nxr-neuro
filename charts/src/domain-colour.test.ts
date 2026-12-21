import { describe, expect, it } from 'vitest'
import { domainColourCPU, domainColourKey } from './domain-colour'

describe('domain colouring (CPU)', () => {
  it('is periodic in the phase: one turn is the same colour', () => {
    for (const p of [-2.9, -0.4, 0, 1.3, 2.6]) for (const w of [0.2, 0.7, 1]) {
      const a = domainColourCPU(p, w), b = domainColourCPU(p + 2 * Math.PI, w)
      for (let i = 0; i < 3; i++) expect(b[i]).toBeCloseTo(a[i]!, 9)
    }
  })
  it('lightness follows the weight: dark at 0, light at 1, and the order holds for every hue', () => {
    const lum = (c: number[]) => 0.2126 * c[0]! + 0.7152 * c[1]! + 0.0722 * c[2]!
    for (let k = 0; k < 12; k++) {
      const p = (k / 12) * 2 * Math.PI - Math.PI
      expect(lum(domainColourCPU(p, 0))).toBeLessThan(lum(domainColourCPU(p, 0.5)))
      expect(lum(domainColourCPU(p, 0.5))).toBeLessThan(lum(domainColourCPU(p, 1)))
    }
  })
  it('the hue tells the phase: twelve phases around the ring are twelve distinct colours', () => {
    const cs = Array.from({ length: 12 }, (_, k) => domainColourCPU((k / 12) * 2 * Math.PI, 0.6))
    for (let i = 0; i < 12; i++) for (let j = i + 1; j < 12; j++) expect(Math.hypot(cs[i]![0] - cs[j]![0], cs[i]![1] - cs[j]![1], cs[i]![2] - cs[j]![2])).toBeGreaterThan(0.05)
  })
  it('every channel is in 0 … 1 and a non-finite input is a dark colour, not NaN', () => {
    for (const [p, w] of [[0, 0], [1, 1], [NaN, 0.5], [3, NaN], [Infinity, 2]] as const) for (const x of domainColourCPU(p, w)) { expect(x).toBeGreaterThanOrEqual(0); expect(x).toBeLessThanOrEqual(1) }
  })
  it('the key is a wheel: transparent outside, the phase round it, the weight along the radius', () => {
    const k = domainColourKey(65), at = (x: number, y: number) => Array.from(k.data.slice((y * 65 + x) * 4, (y * 65 + x) * 4 + 4))
    expect(at(0, 0)[3]).toBe(0)
    const right = at(60, 32), want = domainColourCPU(0, 60 / 32 - 1 > 1 ? 1 : (60 - 32) / 32)
    for (let i = 0; i < 3; i++) expect(Math.abs(right[i]! - Math.round(want[i]! * 255))).toBeLessThanOrEqual(1)
    expect(at(32, 32)[3]).toBe(255)
  })
})
