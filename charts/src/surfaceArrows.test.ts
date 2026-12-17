import { describe, it, expect } from 'vitest'
import {
  buildTraceMesh, traceGeodesic, traceFromVertex, ribbon, flatHead, pathLength, arrowPieces, buildSurfaceArrows, vertexNormals, arrowLength, solidVertexColors, type Path, type V3,
} from './surfaceArrows'

const close = (a: ArrayLike<number>, b: number[]) => b.forEach((x, i) => expect(a[i]).toBeCloseTo(x, 5))
// a flat unit square in z = 0, two triangles
const flat = buildTraceMesh([0, 0, 0, 1, 0, 0, 1, 1, 0, 0, 1, 0], [0, 1, 2, 0, 2, 3])
// the same square folded 90 degrees along its diagonal-free middle: x in [0,1] at z = 0, then up the wall x = 1 (two triangles per half would be
// finer; one each is enough: face 0 = floor, face 1 = wall sharing the edge (1,0,0)-(1,1,0))
const fold = buildTraceMesh([0, 0, 0, 1, 0, 0, 1, 1, 0, 0, 1, 0, 1, 0, 1, 1, 1, 1], [0, 1, 2, 0, 2, 3, 1, 4, 5, 1, 5, 2])
const straightPath = (n: number): Path => ({
  points: Array.from({ length: n }, (_, i) => [i, 0, 0] as V3), normals: Array.from({ length: n }, () => [0, 0, 1] as V3),
})
const bent: Path = { points: [[0, 0, 0], [1, 0, 0], [1, 1, 0], [1, 2, 0]], normals: Array(4).fill([0, 0, 1]) }

describe('traceGeodesic', () => {
  it('goes straight across a flat mesh, over the shared edge', () => {
    const g = traceGeodesic(flat, 0, [0.9, 0.2, 0], [-1, 0.5, 0], 0.5)   // toward the diagonal 0-2, into face 1
    const d = Math.hypot(1, 0.5)
    close(g.point, [0.9 - 0.5 / d, 0.2 + 0.25 / d, 0])
    expect(g.rim).toBe(false)
    expect(pathLength(g.points)).toBeCloseTo(0.5, 6)
  })
  it('unfolds across a fold: the straight line turns up the wall', () => {
    const g = traceGeodesic(fold, 0, [0.5, 0.3, 0], [1, 0, 0], 1)
    close(g.point, [1, 0.3, 0.5])   // 0.5 along the floor, 0.5 up the wall
    expect(g.face).toBe(2)
    close(g.direction, [0, 0, 1])
    expect(pathLength(g.points)).toBeCloseTo(1, 6)
  })
  it('stops at an open rim', () => {
    const g = traceGeodesic(flat, 0, [0.5, 0.2, 0], [0, -1, 0], 5)
    expect(g.rim).toBe(true)
    close(g.point, [0.5, 0, 0])
  })
  it('starts from a vertex along a direction inside the incident triangle', () => {
    const g = traceFromVertex(flat, 0, [1, 0.2, 0], 0.5)!
    close(g.points[0], [0, 0, 0])
    expect(pathLength(g.points)).toBeCloseTo(0.5, 6)
    const e = g.points[g.points.length - 1]
    expect(e[1] / e[0]).toBeCloseTo(0.2, 5)
  })
})

describe('ribbon', () => {
  it('shares vertices between segments and is the stated width', () => {
    const r = ribbon(bent, 0.1)
    expect(r.positions.length / 3).toBe(8)            // two a point, not two a segment
    expect(r.faces.length).toBe(3 * 2 * 3)
    for (let i = 0; i < 4; i++) {
      const a = r.positions.slice(6 * i, 6 * i + 3), b = r.positions.slice(6 * i + 3, 6 * i + 6)
      expect(Math.hypot(a[0] - b[0], a[1] - b[1], a[2] - b[2])).toBeGreaterThanOrEqual(0.2 - 1e-9)
      expect(a[2]).toBe(0)
    }
    // a straight segment: exactly 0.2 across
    const s = ribbon(straightPath(3), 0.1)
    expect(s.positions[1]).toBeCloseTo(0.1, 6); expect(s.positions[4]).toBeCloseTo(-0.1, 6)
  })
})

describe('flatHead', () => {
  it('has its tip at the path end and its base one head-length back by arc length', () => {
    const h = flatHead(bent, 1.5, 0.3)   // 1.5 back from (1,2,0) along the bent path: 1 up the leg, 0.5 along the first leg's end
    close(h.positions.slice(0, 3), [1, 2, 0])
    const bm = [0, 1, 2].map((k) => (h.positions[3 + k] + h.positions[6 + k]) / 2)
    close(bm, [1, 0.5, 0])
    expect(Math.hypot(h.positions[3] - h.positions[6], h.positions[4] - h.positions[7])).toBeCloseTo(0.6, 6)
  })
  it('leaves no gap: the ribbon stops exactly at the head base', () => {
    const [shaft, head] = arrowPieces(bent, { lineWidth: 0.1, headWidth: 0.4, headLength: 1.5 })
    const n = shaft.positions.length / 3, end = [0, 1, 2].map((k) => (shaft.positions[3 * (n - 2) + k] + shaft.positions[3 * (n - 1) + k]) / 2)
    const bm = [0, 1, 2].map((k) => (head.positions[3 + k] + head.positions[6 + k]) / 2)
    close(end, bm)
  })
})

describe('extra heads', () => {
  const g = { lineWidth: 0.1, headWidth: 0.4, headLength: 1 }
  it('by spacing: every D by arc length from the tip, each with a head-length behind it', () => {
    // length 10: heads at 10 (tip), 7, 4 ; 1 is not > headLength
    expect(arrowPieces(straightPath(11), { ...g, headEvery: 3 }).length).toBe(1 + 3)
  })
  it('by segment: at the end of every k-th segment, with a head-length behind it', () => {
    // 11 points: ends at points 8, 6, 4, 2 for k = 2 (point 2 has length 2 > 1 behind it)
    expect(arrowPieces(straightPath(11), { ...g, headEverySegments: 2 }).length).toBe(1 + 1 + 4)
    const heads = arrowPieces(straightPath(11), { ...g, headEverySegments: 2 }).slice(2)
    expect(heads.map((p) => p.positions[0])).toEqual([8, 6, 4, 2])
  })
  it('an arrow too short for a second head gets one', () => {
    expect(arrowPieces(straightPath(2), { ...g, headEvery: 0.6 }).length).toBe(2)   // shaft + tip head; L = 1, head 0.5, next at 0.4 < 0.5
  })
})

describe('buildSurfaceArrows', () => {
  it('centres an arrow on its vertex, one mesh, one value an arrow', () => {
    const mesh = buildTraceMesh([0, 0, 0, 2, 0, 0, 2, 2, 0, 0, 2, 0, 1, 1, 0], [0, 1, 4, 1, 2, 4, 2, 3, 4, 3, 0, 4])
    const out = buildSurfaceArrows(mesh, [{ vertex: 4, direction: [1, 0, 0], magnitude: 1, value: 7 }, { vertex: 4, direction: [0, 1, 0], magnitude: 0, value: 1 }], { lineWidth: 0.05, headWidth: 0.2, headLength: 0.3 })
    expect(new Set(out.scalar)).toEqual(new Set([7]))
    const xs = Array.from({ length: out.positions.length / 3 }, (_, i) => out.positions[3 * i])
    expect(Math.min(...xs)).toBeCloseTo(0.5, 5); expect(Math.max(...xs)).toBeCloseTo(1.5, 5)   // tip at 1 + 0.5
    expect(Math.max(...out.faces)).toBeLessThan(out.positions.length / 3)
  })
  it('vertex normals of a flat mesh are the plane normal', () => {
    close(vertexNormals(flat), [0, 0, 1, 0, 0, 1, 0, 0, 1, 0, 0, 1])
  })
})

const wid = (p: { positions: number[] }, i: number, j: number) => Math.hypot(...[0, 1, 2].map((k) => p.positions[3 * i + k] - p.positions[3 * j + k]))
describe("the Quiver's head rule", () => {
  const g = { lineWidth: 0.1, headWidth: 0.4, headLength: 1 }
  it('a long arrow keeps its full head and widths', () => {
    const [shaft, head] = arrowPieces(straightPath(4), g)   // L = 3
    expect(wid(head, 1, 2)).toBeCloseTo(0.4, 6); expect(wid(shaft, 0, 1)).toBeCloseTo(0.1, 6)
    expect(head.positions[0] - head.positions[3]).toBeCloseTo(1, 6)
  })
  it('an arrow shorter than twice the head: head half the arrow, widths by k = h / headLength', () => {
    const [shaft, head] = arrowPieces({ points: [[0, 0, 0], [1, 0, 0]], normals: [[0, 0, 1], [0, 0, 1]] }, g)   // L = 1, h = 0.5, k = 0.5
    expect(head.positions[0] - head.positions[3]).toBeCloseTo(0.5, 6)
    expect(wid(head, 1, 2)).toBeCloseTo(0.2, 6); expect(wid(shaft, 0, 1)).toBeCloseTo(0.05, 6)
    const only = arrowPieces({ points: [[0, 0, 0], [0.2, 0, 0]], normals: [[0, 0, 1], [0, 0, 1]] }, g)   // k = 0.1
    expect(wid(only[1], 1, 2)).toBeCloseTo(0.04, 6)
  })
  it('extra heads use the same h and k', () => {
    const p = arrowPieces(straightPath(2), { ...g, headEvery: 0.3 })
    expect(p.length).toBe(3)   // L = 1, h = 0.5: shaft, tip head, one extra head at 0.7 (> h); the next, at 0.4, is not
    expect(wid(p[2], 1, 2)).toBeCloseTo(0.2, 6); expect(p[2].positions[0] - p[2].positions[3]).toBeCloseTo(0.5, 6)
  })
})

describe('arrowLength', () => {
  it('magnitude mode: |v| · scale, unbounded', () => {
    expect(arrowLength(3, { lineWidth: 1, headWidth: 1, headLength: 1, scale: 2 })).toBe(6)
    expect(arrowLength(3, { lineWidth: 1, headWidth: 1, headLength: 1 })).toBe(3)
  })
  it('clim mode: scale · clamp((|v| − d0)/(d1 − d0)), saturating', () => {
    const g = { lineWidth: 1, headWidth: 1, headLength: 1, lengthMode: 'clim' as const, scale: 10, lengthClim: [2, 4] as [number, number] }
    expect(arrowLength(3, g)).toBeCloseTo(5, 9); expect(arrowLength(99, g)).toBe(10); expect(arrowLength(1, g)).toBe(0)
  })
  it('hides an arrow below minLength × scale', () => {
    const g = { lineWidth: 1, headWidth: 1, headLength: 1, scale: 10, minLength: 0.1 }
    expect(arrowLength(0.05, g)).toBe(0); expect(arrowLength(0.2, g)).toBeCloseTo(2, 9)
  })
})

describe('colour', () => {
  const mesh = buildTraceMesh([0, 0, 0, 2, 0, 0, 2, 2, 0, 0, 2, 0, 1, 1, 0], [0, 1, 4, 1, 2, 4, 2, 3, 4, 3, 0, 4])
  const g = { lineWidth: 0.05, headWidth: 0.2, headLength: 0.3 }
  it('the scalar is the value, else the magnitude', () => {
    expect(new Set(buildSurfaceArrows(mesh, [{ vertex: 4, direction: [1, 0, 0], magnitude: 1, value: 7 }], g).scalar)).toEqual(new Set([7]))
    expect(new Set(buildSurfaceArrows(mesh, [{ vertex: 4, direction: [1, 0, 0], magnitude: 0.8 }], g).scalar)).toEqual(new Set([Math.fround(0.8)]))
  })
  it('a solid colour is its sRGB values, a row of four per vertex', () => {
    const c = solidVertexColors('#ff8000', 2)
    expect(Array.from(c).map((x) => +x.toFixed(4))).toEqual([1, 0.502, 0, 1, 1, 0.502, 0, 1])
  })
})
