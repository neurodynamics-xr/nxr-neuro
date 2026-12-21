import { describe, it, expect } from 'vitest'
import { BufferGeometry, BufferAttribute } from 'three/webgpu'
import { meshPlacement, vertexNormals } from './meshPlacement'

const VERTS = new Float32Array([0, 0, 0, 1, 0, 0, 0, 2, 0, 0, 0, -4])

/** A chart made from an object's attributes: the geometry sized from the counts, empty. Its extent is its first positions', not the empty buffer's
 *  point; after that the no-breathing rule (meshPlacement.gpu.test.ts) holds. */
describe('meshPlacement, unmeasured', () => {
  it('measures its extent from its FIRST positions, then holds it', () => {
    const g = new BufferGeometry()
    g.setAttribute('position', new BufferAttribute(new Float32Array(12), 3))
    const d = meshPlacement(g, { unmeasured: true })
    expect(d.measured).toBe(false)
    d.setPositions(VERTS)
    expect(d.measured).toBe(true)
    expect(d.bounds()).toEqual({ xlim: [0, 1], ylim: [0, 2], zlim: [-4, 0] })
    d.setPositions(VERTS.map((v) => v * 10))
    expect(d.bounds()).toEqual({ xlim: [0, 1], ylim: [0, 2], zlim: [-4, 0] })
  })
  it('a measured placement is measured from the start', () => {
    const g = new BufferGeometry()
    g.setAttribute('position', new BufferAttribute(VERTS.slice(), 3))
    expect(meshPlacement(g).measured).toBe(true)
  })
})

describe('meshPlacement, a padded storage buffer', () => {
  it('writes packed vec3 even after three re-laid the attribute out as vec4 (its update re-pads from packed), and measures from the input', () => {
    const g = new BufferGeometry()
    const attribute = new BufferAttribute(new Float32Array(12), 3)
    g.setAttribute('position', attribute)
    const d = meshPlacement(g, { unmeasured: true })
    attribute.array = new Float32Array(16); (attribute as { itemSize: number }).itemSize = 4   // what three's WebGPU upload does to a vec3 storage attribute
    d.setPositions(VERTS)
    expect(Array.from((attribute.array as Float32Array).subarray(0, 12))).toEqual(Array.from(VERTS))
    expect(d.bounds()).toEqual({ xlim: [0, 1], ylim: [0, 2], zlim: [-4, 0] })
  })
})

describe('vertexNormals', () => {
  it('gives the unit normal of a flat triangle at each corner', () => {
    const n = vertexNormals(new Float32Array([0, 0, 0, 1, 0, 0, 0, 1, 0]), [0, 1, 2])
    expect(Array.from(n)).toEqual([0, 0, 1, 0, 0, 1, 0, 0, 1])
  })
})
