import { describe, it, expect } from 'vitest'
import { labelBorderPaths, labelBorderRibbons, smoothPath } from './labelBorders'

/* a 3 × 2 strip: vertices 0 1 2 below, 3 4 5 above */
const P = [0, 0, 0, 1, 0, 0, 2, 0, 0, 0, 1, 0, 1, 1, 0, 2, 1, 0]
const F = [0, 1, 4, 0, 4, 3, 1, 2, 5, 1, 5, 4]

describe('labelBorderPaths', () => {
  it('has no border in a field of one label', () => { expect(labelBorderPaths(P, F, [7, 7, 7, 7, 7, 7])).toEqual([]) })

  it('chains the border between two tiles into ONE polyline', () => {
    const paths = labelBorderPaths(P, F, [0, 1, 1, 0, 1, 1])
    expect(paths).toHaveLength(1)
    expect(paths[0]!.length / 3).toBe(3)                       // two faces cross it: three edge midpoints, two segments
    for (let i = 0; i < paths[0]!.length; i += 3) { expect(paths[0]![i]).toBeGreaterThanOrEqual(0.4); expect(paths[0]![i]).toBeLessThanOrEqual(1.1) }
  })

  it('joins three labels at one triangle: three polylines, one per pair, meeting at the centroid', () => {
    const paths = labelBorderPaths(P, [0, 1, 4], [0, 1, 9, 9, 2, 9])
    expect(paths).toHaveLength(3)
    for (const p of paths) {
      expect(p.length).toBe(6)
      const ends = [[...p.slice(0, 3)], [...p.slice(3)]]
      expect(ends.some((e) => Math.abs(e[0]! - 2 / 3) < 1e-6 && Math.abs(e[1]! - 1 / 3) < 1e-6)).toBe(true)   // the triangle's centroid
    }
  })

  it('closes a loop: a label around one vertex of a fan', () => {
    const ring = [1, 2, 3, 4, 5, 6]
    const pos = [0, 0, 0, ...ring.flatMap((k) => [Math.cos((k * Math.PI) / 3), Math.sin((k * Math.PI) / 3), 0])]
    const faces = ring.flatMap((k, i) => [0, k, ring[(i + 1) % 6]!])
    const paths = labelBorderPaths(pos, faces, [1, 0, 0, 0, 0, 0, 0])
    expect(paths).toHaveLength(1)
    const p = paths[0]!
    expect(p.length / 3).toBe(7)
    expect([...p.slice(0, 3)]).toEqual([...p.slice(-3)])
  })

  it('lifts along the normals and reads a padded (4 floats a vertex) buffer', () => {
    const pad = (a: number[], w: number) => { const o: number[] = []; for (let i = 0; i < a.length; i += 3) o.push(a[i]!, a[i + 1]!, a[i + 2]!, ...(w === 4 ? [0] : [])); return o }
    const up = Array.from({ length: 18 }, (_, i) => (i % 3 === 2 ? 1 : 0))
    const paths = labelBorderPaths(pad(P, 4), F, [0, 1, 1, 0, 1, 1], { normals: pad(up, 4), lift: 0.25, stride: 4 })
    expect(paths).toHaveLength(1)
    for (let i = 2; i < paths[0]!.length; i += 3) expect(paths[0]![i]).toBeCloseTo(0.25)
  })
})

import { BufferGeometry, BufferAttribute } from 'three/webgpu'
import { Axes } from './Axes'
import { meshPlacement } from './placement/meshPlacement'

describe('axes.pathLines and axes.labelling', () => {
  const fake = () => { const self: any = { figure: { requestRender() {} }, addDrawable: (d: any) => d }; self.pathLines = (Axes.prototype as any).pathLines; return self }
  it('pathLines parents ONE drawable with the paths and the style', () => {
    const d = fake().pathLines([[0, 0, 0, 1, 0, 0], [0, 1, 0, 1, 1, 0]], { worldUnits: true, width: 0.5 })
    expect((d as any)._material.worldUnits).toBe(true)
    expect((d as any)._lines.geometry.attributes.instanceStart.count).toBe(2)
  })
  it('labelling draws a mesh placement\'s borders as ONE ribbon mesh, from the placement\'s packed positions (not a padded attribute)', () => {
    const g = new BufferGeometry()
    const padded = new Float32Array(6 * 4).fill(NaN)                    // what three leaves in the attribute: never read
    g.setAttribute('position', new BufferAttribute(padded, 4)); g.setIndex(new BufferAttribute(new Uint32Array(F), 1))
    const self = fake(); self.labelling = (Axes.prototype as any).labelling
    let drawn: any = null
    self.ribbons = (mesh: any, opts: any) => (drawn = { mesh, opts })
    self.labelling({ geometry: g, values: new Float32Array(P), bounds: () => ({ xlim: [0, 2], ylim: [0, 1], zlim: [0, 0] }) }, [0, 1, 1, 0, 1, 1], { width: 0.1, color: '#123456' })
    expect(Array.from(drawn.mesh.positions).every(Number.isFinite)).toBe(true)
    expect(drawn.mesh.faces.length / 3).toBe(4)   // one border of three points: two quads
    expect(drawn.opts.color).toBe('#123456')
  })
})

describe('smoothPath and labelBorderRibbons', () => {
  it('holds an open path\'s ends and straightens a staircase', () => {
    const stair = [0, 0, 0, 1, 0, 0, 1, 1, 0, 2, 1, 0, 2, 2, 0]
    const p = smoothPath(stair)
    expect([...p.slice(0, 3)]).toEqual([0, 0, 0]); expect([...p.slice(-3)]).toEqual([2, 2, 0])
    expect(Math.abs(p[3]! - p[4]!)).toBeLessThan(0.8)           // a corner of the staircase pulled toward the diagonal (it was 1 off)
    expect([...smoothPath(stair, 0)]).toEqual(stair)
  })
  it('smooths a closed loop all round and keeps it closed', () => {
    const square = [0, 0, 0, 1, 0, 0, 1, 1, 0, 0, 1, 0, 0, 0, 0]
    const p = smoothPath(square)
    expect([...p.slice(0, 3)]).toEqual([...p.slice(-3)])
    expect(p[0]).toBeGreaterThan(0)                              // the first corner moved too
  })
  it('lays a flat strip of the given width in the tangent plane, lifted along the normals', () => {
    const up = Array.from({ length: 18 }, (_, i) => (i % 3 === 2 ? 1 : 0))
    const m = labelBorderRibbons(P, F, [0, 1, 1, 0, 1, 1], { normals: up, lift: 0.25, width: 0.2, smooth: 0 })
    expect(m.positions.length / 3).toBe(6)
    for (let i = 2; i < m.positions.length; i += 3) expect(m.positions[i]).toBeCloseTo(0.25)
    expect(Math.hypot(m.positions[0]! - m.positions[3]!, m.positions[1]! - m.positions[4]!)).toBeCloseTo(0.2)
  })
  it('makes its own normals when none are given, and cuts dashes along the border', () => {
    const whole = labelBorderRibbons(P, F, [0, 1, 1, 0, 1, 1], { width: 0.1, smooth: 0 })
    expect(whole.faces.length / 3).toBe(4)
    const dashes = labelBorderRibbons(P, F, [0, 1, 1, 0, 1, 1], { width: 0.1, smooth: 0, dash: [0.2, 0.2] })
    expect(dashes.faces.length / 3).toBeGreaterThanOrEqual(4)   // two or three dashes along a border of length 1
  })
})
