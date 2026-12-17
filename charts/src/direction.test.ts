// @vitest-environment node
/** DIRECTION COLOUR's CPU half — the conventions the shader mirrors. */
import { describe, it, expect } from 'vitest'
import { hueRgb, wheelRgb, normalRgb } from './direction'

const near = (a: number[], b: number[]) => a.forEach((x, i) => expect(x).toBeCloseTo(b[i]!, 6))

describe('the wheel', () => {
  it('puts red on +x and turns counter-clockwise through green and blue', () => {
    near(wheelRgb(1, 0), [1, 0, 0])
    near(wheelRgb(Math.cos(Math.PI / 3), Math.sin(Math.PI / 3)), [1, 1, 0])
    near(wheelRgb(Math.cos(2 * Math.PI / 3), Math.sin(2 * Math.PI / 3)), [0, 1, 0])
    near(wheelRgb(-1, 0), [0, 1, 1])
    near(wheelRgb(Math.cos(-2 * Math.PI / 3), Math.sin(-2 * Math.PI / 3)), [0, 0, 1])
  })
  it('is dark at its centre: strength is the brightness', () => {
    near(wheelRgb(0, 1, 0), [0, 0, 0])
    near(wheelRgb(1, 0, 0.5), [0.5, 0, 0])
  })
  it('is continuous across the ±π seam', () => {
    near(hueRgb(-0.5), hueRgb(0.5))
  })
})

describe('the sphere (normal map)', () => {
  it('maps each axis to its channel, signed', () => {
    near(normalRgb(1, 0, 0), [1, 0.5, 0.5])
    near(normalRgb(0, -2, 0), [0.5, 0, 0.5])
    near(normalRgb(0, 0, 3), [0.5, 0.5, 1])
    near(normalRgb(0, 0, 0), [0.5, 0.5, 0.5])
  })
})
