// @vitest-environment node
import { describe, it, expect } from 'vitest'
import { segmentOf, axisTaps, sampleVolume, withVoidValue } from './volumeSample'

describe('volumeSample — the read rule the raymarch implements', () => {
  it('a seam splits an axis into segments', () => {
    expect(segmentOf(3, 8)).toEqual([0, 7])
    expect(segmentOf(3, 8, [4])).toEqual([0, 3])
    expect(segmentOf(4, 8, [4])).toEqual([4, 7])
    expect(segmentOf(5, 12, [4, 8])).toEqual([4, 7])
  })
  it('trilinear taps never cross a seam — at the seam the read clamps to its own side', () => {
    /* voxel centres at (i + ½)/8; u = 4/8 is ON the boundary between voxels 3 and 4 */
    expect(axisTaps(4 / 8 - 1e-6, 8)).toMatchObject({ a: 3, b: 4 })
    expect(axisTaps(4 / 8 - 1e-6, 8, [4])).toMatchObject({ a: 3, b: 3 })
    expect(axisTaps(4 / 8 + 1e-6, 8, [4])).toMatchObject({ a: 4, b: 4 })
  })
  it('interpolates within a segment, and reproduces a linear ramp exactly', () => {
    const W = 8, H = 2, D = 2, values = new Float32Array(W * H * D)
    for (let z = 0; z < D; z++) for (let y = 0; y < H; y++) for (let x = 0; x < W; x++) values[z * H * W + y * W + x] = x
    const g = { values, W, H, D }
    for (const u of [0.1, 0.33, 0.5, 0.77]) expect(sampleVolume(g, u, 0.5, 0.5, true)).toBeCloseTo(Math.min(W - 1, Math.max(0, u * W - 0.5)), 5)
    expect(sampleVolume(g, 0.33, 0.5, 0.5, false)).toBe(2)
  })
  it('across a seam the two sides stay apart: a step stays a step', () => {
    const W = 8, H = 1, D = 1, values = Float32Array.from({ length: 8 }, (_, x) => (x < 4 ? 0 : 10))
    const plain = { values, W, H, D }, split = { values, W, H, D, seams: { x: [4] } }
    expect(sampleVolume(plain, 4 / 8 - 0.01, 0.5, 0.5, true)).toBeGreaterThan(0)
    expect(sampleVolume(split, 4 / 8 - 0.01, 0.5, 0.5, true)).toBe(0)
    expect(sampleVolume(split, 4 / 8 + 0.01, 0.5, 0.5, true)).toBe(10)
  })
})

describe('withVoidValue — a voxel that is not a number', () => {
  it('replaces NaN and infinities, on a copy', () => {
    const given = Float32Array.from([1, NaN, 3, Infinity, -Infinity])
    const read = withVoidValue(given, -5)
    expect(Array.from(read)).toEqual([1, -5, 3, -5, -5])
    expect(Number.isNaN(given[1])).toBe(true)
  })
  it('gives the array itself when every voxel is a number', () => {
    const given = Float32Array.from([1, 2, 3])
    expect(withVoidValue(given, 0)).toBe(given)
  })
})
