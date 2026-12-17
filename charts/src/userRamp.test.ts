// @vitest-environment node
/** A REGISTERED RAMP — the rule its row is written by; registration before the atlas loads is kept and resolves nothing yet. */
import { describe, it, expect } from 'vitest'
import { rampSample, writeRampRow, registerColormap, resolveColormapRow, colormapCatalog } from './colormap-node'

const BW = { stops: [{ at: 0, hex: '#000000' }, { at: 1, hex: '#ffffff' }] }

describe('rampSample', () => {
  it('is piecewise linear between its stops, clamped outside', () => {
    expect(rampSample(BW, 0)).toEqual([0, 0, 0])
    expect(rampSample(BW, 0.5)).toEqual([128, 128, 128])
    expect(rampSample(BW, 1)).toEqual([255, 255, 255])
    expect(rampSample(BW, -1)).toEqual([0, 0, 0])
    const three = { stops: [{ at: 0, hex: '#f00' }, { at: 0.5, hex: '#00ff00' }, { at: 1, hex: '#0000ff' }] }
    expect(rampSample(three, 0.25)).toEqual([128, 128, 0])
    expect(rampSample(three, 0.75)).toEqual([0, 128, 128])
  })
  it('reverses and bands', () => {
    expect(rampSample({ ...BW, reverse: true }, 0)).toEqual([255, 255, 255])
    const banded = { ...BW, steps: 3 }   // three flat colours: 0, ½, 1
    expect(rampSample(banded, 0.1)).toEqual([0, 0, 0])
    expect(rampSample(banded, 0.5)).toEqual([128, 128, 128])
    expect(rampSample(banded, 0.9)).toEqual([255, 255, 255])
  })
})

describe('writeRampRow', () => {
  it('writes one opaque row and nothing else', () => {
    const w = 4, data = new Uint8ClampedArray(w * 3 * 4)
    writeRampRow(data, w, 1, BW)
    expect([...data.slice(0, 16)].every((x) => x === 0)).toBe(true)
    expect([...data.slice(16, 20)]).toEqual([0, 0, 0, 255])
    expect([...data.slice(28, 32)]).toEqual([255, 255, 255, 255])
    expect([...data.slice(32)].every((x) => x === 0)).toBe(true)
  })
})

describe('registerColormap before the atlas', () => {
  it('keeps the ramp; nothing resolves and the catalog is unchanged', () => {
    registerColormap('mine', BW)
    expect(resolveColormapRow('mine')).toBeNull()
    expect(colormapCatalog()).toEqual([])
  })
})
