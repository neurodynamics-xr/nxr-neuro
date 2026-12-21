import type { BufferGeometry } from 'three/webgpu'
import type { Bounds } from '../limits'
import type { Placement } from './Placement'
import { pointsPlacement, type PointsPlacement } from './pointsPlacement'

/** A mesh placement — `pointsPlacement`'s addressing, plus the geometry whose index
 *  buffer carries the topology. */
export interface MeshPlacement extends Placement {
  readonly geometry: BufferGeometry
  /** The positions, packed [n x 3] on the CPU: what to read back, never the position attribute (three may have re-laid it out as vec4). */
  readonly values: Float32Array
  /**
   * Move every vertex — the shared half of a display morph (smoothing, inflation).
   *
   * ONE write that every drawable on this placement follows, which is the correctness
   * this type exists for. Before it, inflating a cortex meant calling
   * `Surface.setPositions`, `Quiver.setAnchors` and `Particles.setPositions` in
   * step, because each held its own copy of the same vertices; miss one and its
   * glyphs stay at the folded position and visibly float off the moved surface.
   *
   * Writes the geometry's own attribute too, so the surface and the glyphs move
   * together. NORMALS are not recomputed here — a lit `Surface` must reshade, but
   * that is a rendering concern of the drawable and a point cloud on the same
   * placement has no normals at all. `Surface.setPositions` handles it.
   */
  setPositions(p: Float32Array): void
  dispose(): void
  /** False while a placement made `unmeasured` waits for its first positions: it has no extent yet, so it frames nothing. */
  readonly measured: boolean
}

/** `meshPlacement`'s options. `unmeasured`: the geometry is SIZED but its positions are not written yet (a chart made from an object's attributes, its
 *  arrays still on the way): the extent is measured from the FIRST `setPositions`, not from the empty buffer, and from then on held as always. */
export interface MeshPlacementOptions { unmeasured?: boolean }

/**
 * The placement of a triangulated mesh.
 *
 * **The extent is fixed at construction and `setPositions` does NOT re-derive
 * it.** Deliberate, and inherited from `Surface.setPositions`, whose own note
 * explains why: the axes framed the folded mesh, and re-framing on every tick of a
 * smoothing slider makes the surface appear to breathe rather than to inflate.
 *
 * Bounds come from the geometry's bounding box rather than from a scan of the
 * points, so a geometry that already computed one does not pay twice.
 */
/** The extent of packed positions [n x 3]. */
export function extentOf(p: ArrayLike<number>): Bounds {
  const lo = [Infinity, Infinity, Infinity], hi = [-Infinity, -Infinity, -Infinity]
  for (let i = 0; i < p.length; i += 3) for (let k = 0; k < 3; k++) { const x = p[i + k]!; if (x < lo[k]!) lo[k] = x; if (x > hi[k]!) hi[k] = x }
  return { xlim: [lo[0]!, hi[0]!], ylim: [lo[1]!, hi[1]!], zlim: [lo[2]!, hi[2]!] }
}

/** Area-weighted vertex normals [n x 3] of packed positions and a triangle index: what `computeVertexNormals` gives, without reading an attribute three
 *  may have re-laid out. */
export function vertexNormals(p: ArrayLike<number>, index: ArrayLike<number>): Float32Array {
  const n = new Float32Array(p.length)
  for (let t = 0; t < index.length; t += 3) {
    const a = 3 * index[t]!, b = 3 * index[t + 1]!, c = 3 * index[t + 2]!
    const ux = p[b]! - p[a]!, uy = p[b + 1]! - p[a + 1]!, uz = p[b + 2]! - p[a + 2]!
    const vx = p[c]! - p[a]!, vy = p[c + 1]! - p[a + 1]!, vz = p[c + 2]! - p[a + 2]!
    const nx = uy * vz - uz * vy, ny = uz * vx - ux * vz, nz = ux * vy - uy * vx
    for (const o of [a, b, c]) { n[o] += nx; n[o + 1] += ny; n[o + 2] += nz }
  }
  for (let i = 0; i < n.length; i += 3) { const l = Math.hypot(n[i]!, n[i + 1]!, n[i + 2]!) || 1; n[i] /= l; n[i + 1] /= l; n[i + 2] /= l }
  return n
}

export function meshPlacement(geometry: BufferGeometry, opts: MeshPlacementOptions = {}): MeshPlacement {
  const attr = geometry.attributes.position
  if (!attr) throw new Error('meshPlacement: geometry has no position attribute')

  const points: PointsPlacement = pointsPlacement(attr.array as Float32Array)

  let measured = !opts.unmeasured
  let extent: Bounds = { xlim: [0, 0], ylim: [0, 0], zlim: [0, 0] }
  const measure = (fresh: boolean) => {
    if (fresh || !geometry.boundingBox) geometry.computeBoundingBox()
    const bb = geometry.boundingBox!
    extent = { xlim: [bb.min.x, bb.max.x], ylim: [bb.min.y, bb.max.y], zlim: [bb.min.z, bb.max.z] }
  }
  if (measured) measure(false)

  return {
    geometry,
    count: points.count,
    get measured() { return measured },
    get values() { return points.values },
    bounds: () => extent,
    positionAt: (index) => points.positionAt(index),

    setPositions(p: Float32Array): void {
      if (p.length !== points.count * 3) {
        throw new Error(`meshPlacement.setPositions: ${p.length / 3} vertices != ${points.count}`)
      }
      points.setPositions(p)
      /* ALWAYS PACKED, vec3 a vertex. three's WebGPU backend re-lays a vec3 storage attribute out as vec4 at its first upload (array and itemSize
         replaced), and its UPDATE re-pads again from a packed vec3 every time (WebGPUAttributeUtils.updateAttribute reads i * 3), so a write at the
         padded stride after the first upload put every vertex in the wrong place (2026-12-15: a page whose positions came after its first frame).
         So nothing derived here or in a drawable reads the attribute back: the extent, normals and bounding sphere come from `p` (vertexNormals). */
      ;(attr.array as Float32Array).set(p)
      attr.needsUpdate = true
      if (!measured) { extent = extentOf(p); measured = true }   // an unmeasured placement's first positions: its extent, once
    },

    dispose: () => points.dispose(),
  }
}
