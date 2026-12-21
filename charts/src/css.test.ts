import { describe, it, expect } from 'vitest'
import { parseCssColor } from './css'

describe('parseCssColor', () => {
  // `getComputedStyle` returns different spellings per browser for the same token —
  // a `color-mix()` resolves to space-separated `rgb()` in Chromium — so the parser
  // has to take all of them rather than the one the token was authored in.
  it('takes both hex lengths, dropping any alpha pair', () => {
    expect(parseCssColor('#abc')).toBe(0xaabbcc)
    expect(parseCssColor('#1E90FF')).toBe(0x1e90ff)
    expect(parseCssColor('#1e90ff80')).toBe(0x1e90ff)
  })

  it('takes both rgb() spellings', () => {
    expect(parseCssColor('rgb(30, 144, 255)')).toBe(0x1e90ff)
    expect(parseCssColor('rgba(30,144,255,0.5)')).toBe(0x1e90ff)
    expect(parseCssColor('rgb(30 144 255 / 50%)')).toBe(0x1e90ff)
  })

  it('clamps and rounds out-of-gamut components rather than wrapping', () => {
    expect(parseCssColor('rgb(300 -10 255.6)')).toBe(0xff00ff)
  })

  it('returns null for what it cannot read, so the caller can fall back', () => {
    for (const bad of ['', 'oklch(0.7 0.1 200)', 'color(srgb 1 0 0)', 'nonsense']) {
      expect(parseCssColor(bad)).toBeNull()
    }
  })
})
