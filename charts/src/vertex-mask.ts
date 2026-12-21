/**
 * `VertexMask` — per-vertex visibility for a mesh drawable.
 *
 * A mask is one float per vertex: >= 0.5 draws, < 0.5 is discarded in the
 * fragment stage. Because it is a *buffer* and not a draw range, it expresses
 * any subset at all — an arbitrary set of hemispheres/components, a cortical
 * ROI, or a thresholded statistic — where a draw range can only express one
 * contiguous span of the index buffer.
 *
 * Interpolation is the useful behaviour here: on a mesh whose components are
 * disconnected (two cortical hemispheres), no triangle spans the boundary, so
 * component masking is exact. On a mask that *does* cut through a triangle (an
 * ROI edge), the 0.5 crossing lands inside the triangle and the boundary comes
 * out smooth rather than stair-stepped.
 *
 * Two sources, one node:
 *   - a typed array — this owns a small GPU buffer and re-uploads on `set()`
 *   - an external storage node — a GPU pass produces the mask; `set()` throws
 *
 * Lives apart from `Surface` on purpose: the glyph drawables (`Quiver`,
 * `Particles`) need the same masking when a viewport hides a hemisphere, and
 * they should share this rather than each growing their own.
 */

// @ts-ignore — three/tsl runtime types are looser than the build-time export
import { attributeArray } from 'three/tsl'
import type { WebGPURenderer } from 'three/webgpu'
import { asReadOnly } from './storage-access'

/**
 * Free the `GPUBuffer` behind a `StorageBufferAttribute` (or any attribute the backend uploaded).
 *
 * **three has no `dispose()` on one.** `BufferAttribute` declares none and
 * `StorageBufferAttribute` (0.183) adds none, so the idiom
 * `(handle.value as { dispose?: () => void }).dispose?.()` — which this file
 * shipped, and which three sibling call sites in this package still ship (see
 * `DORMANT.md` §13) — short-circuits and frees NOTHING. It reads like a
 * teardown and is a no-op.
 *
 * The only route to the buffer is the BACKEND that uploaded the attribute, which
 * is why a free needs a renderer and cannot be done from the handle alone. This
 * is a self-contained twin of an application-side `disposeStorageAttribute`: `@nxr/charts`
 * is general and imports no application code.
 *
 * Two properties it inherits from that twin, both load-bearing:
 *   - **wait for the GPU, not for a frame.** `queue.onSubmittedWorkDone()`
 *     resolves once all ALREADY-SUBMITTED work has completed, which is exactly
 *     the precondition a destroy needs; a rAF count cannot bound a compute
 *     submit, and betting on one is what produces
 *     `used in submit while destroyed`. Synchronous when the queue is
 *     unreachable (headless, a lost context) — there is no in-flight work to
 *     outlast, and a destroy that never happens is a leak.
 *   - **never throw from a teardown path.** Best-effort by construction, and a
 *     no-op on an attribute the backend never uploaded.
 */
export function destroyStorageAttribute(
  renderer: WebGPURenderer | null | undefined,
  attr: object | null | undefined,
): void {
  if (!renderer || !attr) return
  const backend = (renderer as unknown as {
    backend?: {
      has(o: object): boolean
      get(o: object): { buffer?: unknown } | undefined
      destroyAttribute(a: object): void
      device?: { queue?: { onSubmittedWorkDone?: () => Promise<void> } }
    }
  }).backend
  /* No backend to destroy a GPU buffer through (headless, or a context already
     gone). Unlike `storage.ts` there is no CPU mirror to release here: a mask
     RETAINS its `values` for host picking, so the CPU copy's lifetime is the
     mask object's, not the attribute's. */
  if (!backend || typeof backend.has !== 'function' || typeof backend.destroyAttribute !== 'function') return
  const destroy = (): void => {
    try {
      if (backend.has(attr) && backend.get(attr)?.buffer) backend.destroyAttribute(attr)
    } catch {
      /* teardown is best-effort; never throw from a dispose path */
    }
  }
  const queue = backend.device?.queue
  const done = queue?.onSubmittedWorkDone
  if (typeof done !== 'function') { destroy(); return }
  try { done.call(queue).then(destroy, destroy) } catch { destroy() }
}

/** What a drawable accepts as a mask: per-vertex values, or an external node. */
export type MaskSource = Uint8Array | Float32Array | unknown

export interface VertexMask {
  /** Read-only storage node — index it with `vertexIndex` in a shader. */
  readonly node: any // eslint-disable-line @typescript-eslint/no-explicit-any
  /** The CPU-side values when this mask owns its buffer, else `null` (the mask
   *  lives only on the GPU). Hosts read this to keep picking consistent with
   *  what is drawn — a discarded fragment is still a raycast hit. */
  readonly values: Float32Array | null
  /** True when this mask allocated its own buffer and is therefore responsible for
   *  freeing it. False for an externally-owned storage node. */
  readonly owned: boolean
  /** Replace the mask values. Throws if the buffer is externally owned. */
  set(m: Uint8Array | Float32Array): void
  /**
   * Free the buffer, when this mask owns one. A no-op otherwise, and idempotent.
   *
   * A drawable's `dispose()` MUST call this. None of the four did, and the largest
   * mask in the app is the scalogram's 34 MB lane/cone field, rebuilt per page turn.
   *
   * **The renderer is REQUIRED, not a convenience.** three offers no `dispose()`
   * on a `StorageBufferAttribute`, so the buffer is reachable only through the
   * backend that uploaded it (`destroyStorageAttribute`, above). A required
   * parameter is what makes that enforceable: every caller is a `Drawable`, where
   * `this.axes.figure.renderer` is one property access away, and a call site that
   * forgets fails to compile instead of silently freeing nothing. Pass `null`
   * only where there genuinely is no renderer.
   */
  dispose(renderer: WebGPURenderer | null | undefined): void
}

function isTypedMask(v: unknown): v is Uint8Array | Float32Array {
  return v instanceof Uint8Array || v instanceof Float32Array
}

/**
 * Wrap a mask source for a mesh of `count` vertices. Typed arrays are copied
 * into a GPU buffer this owns; anything else is treated as an external storage
 * node and only read.
 */
export function createVertexMask(source: MaskSource, count: number): VertexMask {
  if (isTypedMask(source)) {
    if (source.length !== count) {
      throw new Error(`vertex mask: length ${source.length} != vertex count ${count}`)
    }
    const values = Float32Array.from(source)
    const owned = (attributeArray as (d: unknown, t: string) => any)(values, 'float')
    const node = asReadOnly(owned)
    let freed = false
    return {
      node,
      values,
      owned: true,
      set(m) {
        if (m.length !== count) {
          throw new Error(`vertex mask: length ${m.length} != vertex count ${count}`)
        }
        values.set(m)
        // `attributeArray` keeps its StorageBufferAttribute on `.value`; flagging
        // it re-uploads on the next frame — the buffer itself is not reallocated,
        // so every node already bound to it stays valid.
        const attr = (owned as { value?: { needsUpdate: boolean } }).value
        if (attr) attr.needsUpdate = true
      },
      dispose(renderer: WebGPURenderer | null | undefined): void {
        /* Idempotent: a drawable disposed twice, or a `setMask` replacing a mask
           already freed by a teardown, must not double-destroy. */
        if (freed) return
        freed = true
        destroyStorageAttribute(renderer, (owned as { value?: object }).value ?? null)
      },
    }
  }

  const node = asReadOnly(source)
  return {
    node,
    values: null,
    owned: false,
    set() {
      throw new Error('vertex mask: buffer is externally owned — write it on the GPU instead')
    },
    dispose(): void { /* not ours — the GPU pass that produced it owns the free */ },
  }
}
