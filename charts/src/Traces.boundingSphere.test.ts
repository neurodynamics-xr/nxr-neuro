import { describe, it, expect } from 'vitest'
import { Vector3 } from 'three/webgpu'

import { buildGeometry } from './Traces'

/**
 * A LINE'S GEOMETRY MUST CARRY ITS BOUNDING SPHERE, OR THE RENDERER WALKS 4.4 M ZEROS.
 *
 * This is the zoom stutter, measured. A paced zoom over the traces produced 3-5 long
 * tasks of 60-96 ms each (~241-630 ms a gesture), and a CPU profile put the time in
 * `computeBoundingSphere` → `fromBufferAttribute` / `min` / `max` / `expandByPoint`,
 * called from `WebGPURenderer._projectObject` inside `Figure.renderFrame`:
 *
 *   if (!object.frustumCulled || frustum.intersectsObject(object, camera)) {
 *     if (this.sortObjects === true) {
 *       if (geometry.boundingSphere === null) geometry.computeBoundingSphere()
 *
 * Two things about that condition are why this went unfound for so long. `Traces`
 * ALREADY sets `mesh.frustumCulled = false` — and that flag does not protect this
 * call, because the sphere is wanted for the renderer's object SORTING, which is a
 * separate concern and defaults on. And the geometry is REBUILT whenever the envelope's
 * bucket count changes, so every rung a zoom crosses hands the renderer a geometry
 * whose `boundingSphere` is null again.
 *
 * THE WALK IS ALSO MEANINGLESS, which is what makes precomputing it exactly
 * equivalent rather than a trade. `buildGeometry` fills `position` with
 * `new Float32Array(n * 3)` — all zeros, commented "overridden by positionNode" —
 * because the real vertex positions are computed in the shader from the storage
 * buffer. So the O(n) walk derives a sphere at the origin with radius 0, every time,
 * from 4.4 million zeros. Assigning that same sphere at build time is the identical
 * value at O(1), which the first test below pins by construction rather than by
 * assertion-of-intent.
 *
 * The earlier diagnosis blamed a synchronous `reduceLevel` (spec §2) and was wrong:
 * that read is awaited I/O, never formed one blocking task, and moving it to a worker
 * did not move the block. The lesson worth keeping is that `frustumCulled = false`
 * reads like it disables all per-object geometry work in the render loop, and does not.
 */
describe('buildGeometry', () => {
  it('carries a bounding sphere IDENTICAL to the one the renderer would compute', () => {
    const g = buildGeometry(4, 8)

    /* Non-null is the whole point: three's guard is `=== null`, so a present sphere is
       what skips the walk. */
    expect(g.boundingSphere).not.toBeNull()

    /* And it must be the SAME sphere, or this is a behaviour change wearing a
       performance fix's clothes. Recomputing from the real (zero) positions must land
       on what was precomputed — center at the origin, radius 0. */
    const precomputed = {
      center: g.boundingSphere!.center.clone(),
      radius: g.boundingSphere!.radius,
    }
    g.computeBoundingSphere()
    expect(g.boundingSphere!.center.equals(precomputed.center)).toBe(true)
    expect(g.boundingSphere!.radius).toBe(precomputed.radius)
    expect(precomputed.center.equals(new Vector3(0, 0, 0))).toBe(true)
    expect(precomputed.radius).toBe(0)
  })

  it('still carries one at the sizes the traces actually rebuild at', () => {
    /* 270 channels at 4096 envelope slots is the measured default arm — 2,211,300
       vertices; the next rung out doubles it. Those are the two geometries the probe
       caught recomputing, so they are the two sizes worth naming. A regression here
       does not fail visibly: it costs 60-96 ms of main thread per rung and looks like
       a stutter, which is why the assertion is on the CHEAP invariant and not on a
       timing. */
    for (const [channels, slots] of [[270, 4096], [270, 8192]] as const) {
      const g = buildGeometry(channels, slots)
      expect(g.boundingSphere, `${channels}x${slots}`).not.toBeNull()
      expect(g.getAttribute('position').count).toBe(channels * (slots - 1) * 2)
    }
  })
})
