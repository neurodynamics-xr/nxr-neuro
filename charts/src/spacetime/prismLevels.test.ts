import { describe, expect, it } from 'vitest'
import { prismLevelSurface } from './prismLevels'

/** a plane wave exp(i (k u - w t)) on a flat grid patch stacked over time: the level surface phase = 0 is the plane k u = w t (mod 2 pi), on its own branch */
describe('prismLevelSurface', () => {
  const side = 9, samples = 20, k = 2 * Math.PI / 6, w = 2 * Math.PI * 10, dt = 0.004
  const chart = new Float32Array(side * side * 2), triangles: number[] = []
  for (let y = 0; y < side; y++) for (let x = 0; x < side; x++) { chart[2 * (y * side + x)] = x - 4; chart[2 * (y * side + x) + 1] = y - 4 }
  for (let y = 0; y + 1 < side; y++) for (let x = 0; x + 1 < side; x++) {
    const a = y * side + x
    triangles.push(a, a + 1, a + side + 1, a, a + side + 1, a + side)
  }
  const heights = Float32Array.from({ length: samples }, (_, t) => t * dt)
  const values = new Float32Array(samples * side * side * 2)
  for (let t = 0; t < samples; t++) for (let v = 0; v < side * side; v++) {
    const phase = k * chart[2 * v]! - w * t * dt
    values[2 * (t * side * side + v)] = Math.cos(phase); values[2 * (t * side * side + v) + 1] = Math.sin(phase)
  }
  const input = { chart, triangles: Uint32Array.from(triangles), heights, values }

  it('lies on the phase level, on its branch only', () => {
    for (const level of [0, 1.2]) {
      const { positions, faces } = prismLevelSurface(input, level)
      expect(faces.length).toBeGreaterThan(0)
      let worst = 0
      for (const f of faces) {
        const u = positions[3 * f]!, h = positions[3 * f + 2]!
        let d = k * u - w * h - level
        d -= 2 * Math.PI * Math.round(d / (2 * Math.PI))
        worst = Math.max(worst, Math.abs(d))
      }
      // linear reads of a sine between vertices a unit apart (6 a wavelength) and samples 0.25 rad apart: within 0.06 rad
      expect(worst).toBeLessThan(0.06)
    }
  })

  it('draws nothing where the phase never takes the level', () => {
    const flat = { ...input, values: values.map((_, i) => (i % 2 === 0 ? 1 : 0)) }   // phase 0 everywhere: Im is 0, nothing strictly crosses
    expect(prismLevelSurface(flat, Math.PI / 2).faces.length).toBe(0)
  })
})
