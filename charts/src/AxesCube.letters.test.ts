import { describe, expect, it } from 'vitest'
import { OrthographicCamera, Vector3 } from 'three/webgpu'
import { AxesCube, letterOf } from './AxesCube'

describe('orientation letters', () => {
  it('names a direction by its frame', () => {
    expect(letterOf([1, 0, 0], 'scs')).toBe('A')
    expect(letterOf([0, -1, 0], 'scs')).toBe('R')
    expect(letterOf([0, 1, 0], 'ras')).toBe('A')
    expect(letterOf([0, 0, -1], 'ras')).toBe('I')
  })
  it('leaves an oblique direction or an unknown frame blank', () => {
    expect(letterOf([0.6, 0.6, 0.5], 'ras')).toBe('')
    expect(letterOf([1, 0, 0], 'mni')).toBe('')
  })
  it('sits just outside the drawn data, not at the viewport edge', () => {
    /* the left view of an SCS head (+x anterior, +y left, +z up), seen from +y: data 2 wide in a 10-wide view, in a 400 px viewport */
    const camera = new OrthographicCamera(-5, 5, 5, -5, 0.1, 100)
    camera.position.set(0, 10, 0); camera.up.set(0, 0, 1); camera.lookAt(0, 0, 0)
    const axes = { frame: 'scs', title: '', titleVisible: false, xlim: [-1, 1], ylim: [-1, 1], zlim: [-1, 1], camera, viewportPx: () => ({ left: 0, top: 0, w: 400, h: 400 }) }
    const got = AxesCube.prototype.letters.call(Object.assign(Object.create(AxesCube.prototype), { _v: new Vector3() }), axes as never)
    const at = Object.fromEntries(got.map((o) => [o.text, o]))
    expect(Object.keys(at).sort()).toEqual(['A', 'P', 'S'])
    expect(at.A.x).toBeCloseTo(160 - 10); expect(at.A.align).toBe('right')     // the data spans x 160..240 px
    expect(at.P.x).toBeCloseTo(240 + 10); expect(at.P.align).toBe('left')
    expect(at.S.y).toBeCloseTo(160 - 5); expect(at.S.x).toBeCloseTo(200)
  })
})
