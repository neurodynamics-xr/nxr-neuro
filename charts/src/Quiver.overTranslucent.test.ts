import { describe, it, expect } from 'vitest'
import { readFileSync } from 'node:fs'
import { fileURLToPath } from 'node:url'

/**
 * Arrows OVER a see-through surface. A surface with opacity < 1 is drawn in three's transparent pass, after every opaque
 * drawable; the Quiver's material is opaque and writes no depth, so a see-through surface in front of it painted over the
 * arrows and tinted them (the sensor surface round the cortex, 2026-12-04). `overTranslucent` moves the arrows into the
 * transparent pass, ordered after the surfaces. A render test needs a WebGPU device: the gate is on the source.
 */
const SRC = readFileSync(fileURLToPath(new URL('./Quiver.ts', import.meta.url)), 'utf8')

describe('Quiver overTranslucent', () => {
  it('is an option', () => { expect(SRC).toMatch(/overTranslucent\?:\s*boolean/) })
  it('puts the material in the transparent pass', () => { expect(SRC).toMatch(/if \(opts\.overTranslucent\) material\.transparent = true/) })
  it('orders the arrows after the see-through surfaces', () => { expect(SRC).toMatch(/if \(opts\.overTranslucent\) mesh\.renderOrder = 1/) })
  it('keeps the arrows writing no depth', () => { expect(SRC).toMatch(/material\.depthWrite = false/) })
})
