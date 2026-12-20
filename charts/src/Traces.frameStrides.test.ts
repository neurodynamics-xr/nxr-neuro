/**
 * The strides of a frame belong to the buffer's channel count, not to the channels drawn: with a row map that draws a subset, a sample-major buffer is still strided by
 * every channel it holds (a 10-channel buffer where channel c holds the constant c: the drawn rows [3, 7] must read 3 and 7 at every sample).
 */
import { describe, it, expect } from 'vitest'
import { frameStrides } from './Traces'

const bufferChannels = 10, samples = 5
// a sample-major buffer: the channels of one sample are contiguous; channel c holds the constant c
const sampleMajor = Float32Array.from({ length: bufferChannels * samples }, (_, k) => k % bufferChannels)
const channelMajor = Float32Array.from({ length: bufferChannels * samples }, (_, k) => Math.floor(k / samples))

const read = (buffer: Float32Array, order: 'channel-major' | 'sample-major', row: number, sample: number, frame = 0) => {
  const s = frameStrides(order, bufferChannels, samples)
  return buffer[frame * s.frame + sample * s.sample + row * s.row]
}

describe('frameStrides', () => {
  it('a sample-major buffer drawn through a subset row map reads the buffer rows, at every sample', () => {
    for (const row of [3, 7]) for (let sample = 0; sample < samples; sample++) expect(read(sampleMajor, 'sample-major', row, sample)).toBe(row)
  })
  it('channel-major is unchanged', () => {
    for (const row of [3, 7]) for (let sample = 0; sample < samples; sample++) expect(read(channelMajor, 'channel-major', row, sample)).toBe(row)
    expect(frameStrides(undefined, bufferChannels, samples)).toEqual({ sample: 1, row: samples, frame: bufferChannels * samples })
  })
  it('a second frame starts a whole buffer later', () => {
    expect(frameStrides('sample-major', bufferChannels, samples).frame).toBe(50)
  })
})
