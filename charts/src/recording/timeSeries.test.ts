import { describe, expect, it } from 'vitest'
import { chunkAmplitude, onSurface } from './timeSeries'

describe('a recording chunk', () => {
  // 3 channels × 4 samples, channel-major: value = 10 * channel + sample
  const chunk = { data: Float32Array.from({ length: 12 }, (_, i) => 10 * Math.floor(i / 4) + (i % 4)), channels: 3, samples: 4, first: 100 }

  it('is re-laid time-major for a surface whose vertices read the rows given', () => {
    const out = onSurface(chunk, [2, 0])                           // vertex 0 reads channel 2, vertex 1 channel 0
    expect(Array.from(out)).toEqual([20, 0, 21, 1, 22, 2, 23, 3])
  })

  it('takes its amplitude from the rows given only', () => {
    expect(chunkAmplitude(chunk, [0])).toBe(3)
    expect(chunkAmplitude(chunk, [2])).toBe(23)
  })
})
