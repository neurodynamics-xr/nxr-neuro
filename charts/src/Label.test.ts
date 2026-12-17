import { describe, it, expect } from 'vitest'
import { OrthographicCamera } from 'three/webgpu'
import { Axes } from './Axes'

describe('axes.project (where a label is anchored)', () => {
  it('maps a point through the camera into the container\'s CSS px', () => {
    const camera = new OrthographicCamera(-1, 1, 1, -1, 0.1, 10); camera.position.set(0, 0, 5); camera.updateMatrixWorld(); camera.updateProjectionMatrix()
    const self: any = { camera, viewportPx: () => ({ left: 10, top: 20, w: 200, h: 100 }) }
    const project = (Axes.prototype as any).project.bind(self)
    expect(project([0, 0, 0])).toEqual({ x: 110, y: 70, behind: false })
    expect(project([1, 1, 0])).toEqual({ x: 210, y: 20, behind: false })
    expect(project([0, 0, -20]).behind).toBe(true)
  })
})
