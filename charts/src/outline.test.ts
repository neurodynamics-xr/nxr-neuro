import { describe, expect, it } from 'vitest'
import { outlineWorldWidth } from './Surface'

describe('the outline\'s width', () => {
  it('is N CSS pixels in world units on an orthographic camera, through a zoom and a resize', () => {
    const cam = { top: 0.1, bottom: -0.1, zoom: 1 }                          // 0.2 world units tall
    expect(outlineWorldWidth(cam, 800, 4)).toBeCloseTo(0.001, 12)           // 0.2 / 800 × 4
    expect(outlineWorldWidth({ ...cam, zoom: 2 }, 800, 4)).toBeCloseTo(0.0005, 12)   // zoomed in: half the world for the same pixels
    expect(outlineWorldWidth(cam, 400, 4)).toBeCloseTo(0.002, 12)           // a smaller stage: a pixel is more world
  })
  it('is a fixed fraction of the view at any zoom or size, given as one', () => {
    expect(outlineWorldWidth({ top: 0.1, bottom: -0.1, zoom: 1 }, 800, 99, 0.005)).toBeCloseTo(0.001, 12)
    expect(outlineWorldWidth({ top: 0.1, bottom: -0.1, zoom: 2 }, 123, 99, 0.005)).toBeCloseTo(0.0005, 12)
  })
  it('is nothing on a perspective camera, and never divides by a zero height', () => {
    expect(outlineWorldWidth(null, 800, 4)).toBe(0)
    expect(Number.isFinite(outlineWorldWidth({ top: 1, bottom: -1, zoom: 1 }, 0, 4))).toBe(true)
  })
})
