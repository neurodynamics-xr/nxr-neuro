import { describe, it, expect } from 'vitest'
import { clipSegments } from './PathLines'

describe('clipSegments', () => {
  it('cuts a segment to the box and interpolates its colours', () => {
    const { pairs, colors } = clipSegments(Float32Array.of(-1, 0.5, 0, 3, 0.5, 0), Float32Array.of(0, 0, 0, 1, 1, 1), [0, 2], [0, 1])
    expect(Array.from(pairs)).toEqual([0, 0.5, 0, 2, 0.5, 0])
    expect(colors![0]).toBeCloseTo(0.25); expect(colors![3]).toBeCloseTo(0.75)
  })
  it('drops a segment wholly outside and keeps one wholly inside', () => {
    const { pairs } = clipSegments(Float32Array.of(5, 5, 0, 6, 6, 0, 0.2, 0.2, 0, 0.8, 0.8, 0), null, [0, 1], [0, 1])
    expect(Array.from(pairs)).toEqual([0.2, 0.2, 0, 0.8, 0.8, 0].map(Math.fround))
  })
})
