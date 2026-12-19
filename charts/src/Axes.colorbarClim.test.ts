/**
 * The colorbar states the range of ANY layer that colours by the colormap (an Image, glyphs coloured by value, points given a colour key), the first visible
 * one; [0, 1] when none does.
 */
import { describe, it, expect } from 'vitest'
import { Axes } from './Axes'

const layer = (key: [number, number] | null, visible = true) => ({ visible, colorKey: () => key })
const clim = (drawables: unknown[]) => (Axes.prototype.colorbarClim as () => [number, number]).call({ _drawables: drawables })

describe('Axes.colorbarClim', () => {
  it('is the unit range with no layer that colours by the colormap', () => {
    expect(clim([])).toEqual([0, 1])
    expect(clim([layer(null)])).toEqual([0, 1])
  })
  it('takes the range of a layer that is not an Image (points, glyphs)', () => {
    expect(clim([layer(null), layer([-40, 120])])).toEqual([-40, 120])
  })
  it('skips a hidden layer', () => {
    expect(clim([layer([0, 5], false), layer([2, 9])])).toEqual([2, 9])
  })
})
