import { describe, expect, it } from 'vitest'
import { OrthographicCamera, Vector3 } from 'three'
import { frameOrthoCube, DEFAULT_ORBIT } from './camera3d'

describe('frameOrthoCube', () => {
  const center = { cx: 1, cy: 2, cz: 3, radius: 5 }
  // the centre's horizontal place on the viewport, from 0 (left) to 1 (right)
  const across = (cam: OrthographicCamera) => (new Vector3(center.cx, center.cy, center.cz).project(cam).x + 1) / 2

  it('centres the scene in the viewport when nothing is reserved', () => {
    const cam = new OrthographicCamera()
    frameOrthoCube(cam, center, DEFAULT_ORBIT, 1.5, 'z')
    expect(across(cam)).toBeCloseTo(0.5, 6)
  })

  it('centres the scene in its box, left of a reserved band, at the box\'s scale', () => {
    // a viewport 400 x 300 px with an 80 px band on the right: the box is 320 x 300
    const cam = new OrthographicCamera()
    frameOrthoCube(cam, center, DEFAULT_ORBIT, 320 / 300, 'z', 80 / 300)
    expect(across(cam)).toBeCloseTo(160 / 400, 6)
    expect(cam.top - cam.bottom).toBeCloseTo(2 * center.radius / DEFAULT_ORBIT.zoom, 6)
    expect((cam.right - cam.left) / (cam.top - cam.bottom)).toBeCloseTo(400 / 300, 6)
  })
})
