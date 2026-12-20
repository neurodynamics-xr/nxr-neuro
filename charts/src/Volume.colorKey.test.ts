/** A Volume states its colorbar range through `colorKey`, as PathLines and Surface do; none unless given, and not while hidden. */
import { describe, it, expect } from 'vitest'
import { Volume } from './Volume'

const key = (over: Record<string, unknown>) =>
  (Volume.prototype.colorKey as () => [number, number] | null).call({ visible: true, _key: [2, 9], ...over })

describe('Volume.colorKey', () => {
  it('is the key it was given, while visible', () => {
    expect(key({})).toEqual([2, 9])
  })
  it('is null when none was given or the volume is hidden', () => {
    expect(key({ _key: null })).toBeNull()
    expect(key({ visible: false })).toBeNull()
  })
})
