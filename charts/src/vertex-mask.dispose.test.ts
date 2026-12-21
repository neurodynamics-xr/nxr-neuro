/**
 * A MASK OWNS A GPU BUFFER, AND `dispose()` FREED NOTHING.
 *
 * `DORMANT.md` §6 recorded the leak and judged it unreachable — "no live caller
 * passes `opts.mask`". `ScalogramChart` is one, at 34 MB a build, rebuilding on
 * every page turn; `AnatomyChart` constructs Surface, Quiver and Particles with
 * masks too.
 *
 * The fix that was claimed first was `(owned.value as { dispose?: () => void })
 * .dispose?.()`, and **three has no such method** — `BufferAttribute` declares
 * none and `StorageBufferAttribute` adds none — so the optional call
 * short-circuited and freed nothing. The test that covered it mocked
 * `attributeArray` to return `{ value: { dispose: spy } }`, a shape three never
 * produces, so it asserted forwarding to a method that does not exist and would
 * have passed with the feature wholly inert.
 *
 * So this suite does two things differently, and both are what make it able to
 * fail against that no-op:
 *   1. **No mock of `three/tsl`.** The real `attributeArray` runs, so `.value`
 *      is a real `StorageBufferAttribute` — the object whose missing `dispose`
 *      was the whole defect. The first test pins that premise against the
 *      installed three, so if a future three grows one, this says so.
 *   2. The spy is `backend.destroyAttribute`, reached through a fake renderer —
 *      the ONLY route to the buffer.
 */
import { describe, it, expect, vi } from 'vitest'
import { StorageBufferAttribute } from 'three/webgpu'
import type { WebGPURenderer } from 'three/webgpu'
import { createVertexMask } from './vertex-mask'

/**
 * A renderer with just the backend surface a free needs.
 *
 * `uploaded: false` is the attribute three never dispatched — `backend.has` is
 * false for a fresh buffer as well as a freed one, so a destroy must not be
 * attempted. `queue: true` adds `onSubmittedWorkDone`, which is the path the
 * real app takes: the destroy is deferred until submitted GPU work completes.
 */
function fakeRenderer(opts: { uploaded?: boolean; queue?: boolean } = {}) {
  const uploaded = opts.uploaded ?? true
  const destroyAttribute = vi.fn()
  let settle: () => void = () => {}
  const submitted = new Promise<void>((res) => { settle = res })
  const backend = {
    has: () => uploaded,
    get: () => (uploaded ? { buffer: {} } : undefined),
    destroyAttribute,
    device: opts.queue ? { queue: { onSubmittedWorkDone: () => submitted } } : undefined,
  }
  return {
    renderer: { backend } as unknown as WebGPURenderer,
    destroyAttribute,
    /** Let the fake GPU finish; resolve the microtask queue too. */
    async finishGpuWork(): Promise<void> { settle(); await submitted; await Promise.resolve() },
  }
}

describe('createVertexMask', () => {
  it('THE PREMISE: three offers no dispose() on the attribute a mask allocates', () => {
    // If this ever fails, three grew a `dispose()` and the backend route below
    // could be simplified — until then, `handle.value.dispose?.()` is a no-op.
    expect(typeof (StorageBufferAttribute.prototype as { dispose?: unknown }).dispose)
      .toBe('undefined')
  })

  it('OWNS a buffer built from a typed array, and frees it through the backend', () => {
    const { renderer, destroyAttribute } = fakeRenderer()
    const m = createVertexMask(new Float32Array(8).fill(1), 8)
    expect(m.owned).toBe(true)
    m.dispose(renderer)
    expect(destroyAttribute).toHaveBeenCalledTimes(1)
    // The ATTRIBUTE, not the node — the backend keys buffers off the attribute.
    expect(destroyAttribute.mock.calls[0][0]).toBeInstanceOf(StorageBufferAttribute)
  })

  it('waits for submitted GPU work before destroying, when a queue is reachable', async () => {
    const { renderer, destroyAttribute, finishGpuWork } = fakeRenderer({ queue: true })
    const m = createVertexMask(new Float32Array(8).fill(1), 8)
    m.dispose(renderer)
    /* A rAF count cannot bound a compute submit; destroying before the queue
       drains is what produces `used in submit while destroyed`. */
    expect(destroyAttribute).not.toHaveBeenCalled()
    await finishGpuWork()
    expect(destroyAttribute).toHaveBeenCalledTimes(1)
  })

  it('does NOT own an external storage node, and disposing it frees nothing', () => {
    const { renderer, destroyAttribute } = fakeRenderer()
    const external = { element: () => ({}) }
    const m = createVertexMask(external, 8)
    expect(m.owned).toBe(false)
    m.dispose(renderer)
    expect(destroyAttribute).not.toHaveBeenCalled()
  })

  it('dispose is idempotent — a drawable disposed twice frees exactly once', () => {
    const { renderer, destroyAttribute } = fakeRenderer()
    const m = createVertexMask(new Float32Array(4), 4)
    m.dispose(renderer)
    expect(() => m.dispose(renderer)).not.toThrow()
    expect(destroyAttribute).toHaveBeenCalledTimes(1)
  })

  it('never destroys an attribute the backend has not uploaded', () => {
    const { renderer, destroyAttribute } = fakeRenderer({ uploaded: false })
    createVertexMask(new Float32Array(4), 4).dispose(renderer)
    expect(destroyAttribute).not.toHaveBeenCalled()
  })

  it('is safe with no renderer and with a renderer that has no backend', () => {
    // The headless path — a Figure whose context is already gone, or a unit test.
    const m1 = createVertexMask(new Float32Array(4), 4)
    expect(() => m1.dispose(null)).not.toThrow()
    const m2 = createVertexMask(new Float32Array(4), 4)
    expect(() => m2.dispose({} as unknown as WebGPURenderer)).not.toThrow()
  })
})
