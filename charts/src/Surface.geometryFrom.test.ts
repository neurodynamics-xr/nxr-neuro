/**
 * A SURFACE BUILDS ITS OWN GEOMETRY FROM VERTICES AND FACES.
 *
 * Charts accept the arrays and create the geometry internally. Every caller was assembling the same four steps,
 * one of which is a trap.
 *
 * ## The trap
 *
 * The store holds NO vertex normals, deliberately: the canonical CCW-outward winding is the
 * single source of truth (root CLAUDE.md §10.6), and a stored normal would be a second
 * statement that could disagree with it. So normals must be DERIVED — and a caller who builds
 * a `BufferGeometry` by hand and forgets lights the surface inside-out, which reads as a
 * rendering bug rather than as the data omission it is. Inside the primitive it cannot be
 * forgotten.
 *
 * ## Typed arrays, never the model's `Mesh`
 *
 * Positions and faces are GEOMETRY; a `Mesh` is a data-model type. The engine may know
 * the first and must not know the second — `@nxr/charts` peers only on `three`, and taking a
 * model type would make the Zarr library a dependency of the renderer.
 */
import { describe, it, expect } from 'vitest'
import { geometryFrom } from './Surface'

/** A tetrahedron: 4 vertices, 4 faces. Small enough to check every number. */
const POSITIONS = Float64Array.from([
  0, 0, 0,
  1, 0, 0,
  0, 1, 0,
  0, 0, 1,
])
const FACES = Int32Array.from([
  0, 2, 1,
  0, 1, 3,
  0, 3, 2,
  1, 2, 3,
])

describe('geometryFrom', () => {
  it('sets positions as a 3-component f32 attribute', () => {
    const g = geometryFrom(POSITIONS, FACES)
    expect(g.attributes.position.count).toBe(4)
    expect(g.attributes.position.itemSize).toBe(3)
    expect(g.attributes.position.array).toBeInstanceOf(Float32Array)
  })

  it('NARROWS f64 to f32 — the store is double because the OPERATORS want it', () => {
    /* The eigensolve, the mass matrix and the face gradients all run in f64; a vertex
       attribute is f32 on every GPU. Narrowing here keeps the model's positions the ones
       the math uses. */
    const g = geometryFrom(POSITIONS, FACES)
    expect(Array.from(g.attributes.position.array.slice(0, 3))).toEqual([0, 0, 0])
    expect(g.attributes.position.array[3]).toBe(1)
  })

  it('accepts f32 positions unchanged', () => {
    const g = geometryFrom(Float32Array.from(POSITIONS), FACES)
    expect(g.attributes.position.count).toBe(4)
  })

  it('sets the index from the faces, one component', () => {
    const g = geometryFrom(POSITIONS, FACES)
    expect(g.index?.count).toBe(12)
    expect(g.index?.itemSize).toBe(1)
    expect(Array.from(g.index!.array)).toEqual([...FACES])
  })

  it('DERIVES normals — the store has none, and a forgotten one lights inside-out', () => {
    const g = geometryFrom(POSITIONS, FACES)
    expect(g.attributes.normal, 'normals must be derived, never omitted').toBeDefined()
    expect(g.attributes.normal.count).toBe(4)
    /* Unit length, which is what `computeVertexNormals` guarantees and what a hand-built
       geometry that skipped it would not have. */
    const n = g.attributes.normal.array
    const len = Math.hypot(n[0]!, n[1]!, n[2]!)
    expect(len).toBeCloseTo(1, 6)
  })

  it('computes a bounding sphere, so the axes can frame it', () => {
    const g = geometryFrom(POSITIONS, FACES)
    expect(g.boundingSphere!.radius).toBeGreaterThan(0)
  })

  it('refuses a position array that is not a whole number of vertices', () => {
    expect(() => geometryFrom(Float64Array.from([0, 0, 0, 1, 0]), FACES))
      .toThrow(/3 values per vertex|position/i)
  })

  it('refuses a face array that is not a whole number of triangles', () => {
    expect(() => geometryFrom(POSITIONS, Int32Array.from([0, 1, 2, 0])))
      .toThrow(/3 indices per face|triangle/i)
  })

  it('refuses a face index past the last vertex — a plausible mesh with a hole', () => {
    /* Out of range, three draws garbage or nothing at that triangle rather than throwing.
       Cheap to check once at construction against reading it as a mesh defect later. */
    expect(() => geometryFrom(POSITIONS, Int32Array.from([0, 1, 9])))
      .toThrow(/9.*4 vertices|out of range/i)
  })
})
