/**
 * THE SESSION IN A WEB WORKER: the core's browser module loaded in a worker, so a long geometry step (the repair of a white and pial pair, the thickness)
 * runs there and the page stays alive. Surfaces go in and out as plain arrays (positions, faces), because a made object is the module's own memory and does
 * not cross threads; the page makes the surface again from the arrays (`Manifold.surface`). The browser module has no threads (the repair runs single-threaded);
 * the worker is what keeps the page responsive, not a speed-up.
 *
 * The worker's file is this one: `new Worker(new URL('./sessionWorker.ts', import.meta.url), { type: 'module' })`, then `SessionWorker.start(worker, moduleUrl)`.
 */
/* eslint-disable @typescript-eslint/no-explicit-any */

export interface SurfaceArrays { positions: Float32Array; faces: Int32Array }
export interface RepairResult { white: SurfaceArrays; pial: SurfaceArrays }

type Request =
  | { id: number; kind: 'init'; module: string }
  | { id: number; kind: 'repair'; white: SurfaceArrays; pial: SurfaceArrays; gap: number; options?: Record<string, unknown> }
  | { id: number; kind: 'thickness'; white: SurfaceArrays; pial: SurfaceArrays; cap: number }

type DistributiveOmit<T, K extends PropertyKey> = T extends unknown ? Omit<T, K> : never

/** a made surface from plain arrays: positions [n x 3], faces [m x 3] */
export function madeSurface(nxr: any, a: SurfaceArrays, name: string): any {
  return nxr.Manifold.surface({ data: a.positions, shape: [a.positions.length / 3, 3] }, { data: a.faces, shape: [a.faces.length / 3, 3] }, name)
}

/** the page's side: calls a worker and waits for each answer */
export class SessionWorker {
  #next = 1
  #waiting = new Map<number, { resolve: (v: any) => void; reject: (e: Error) => void }>()

  private constructor(private readonly worker: Worker) {
    worker.onmessage = (e: MessageEvent) => {
      const w = this.#waiting.get(e.data.id)
      if (!w) return
      this.#waiting.delete(e.data.id)
      if (e.data.error) w.reject(new Error(e.data.error)); else w.resolve(e.data.result)
    }
    worker.onerror = (e) => { for (const w of this.#waiting.values()) w.reject(new Error(e.message)); this.#waiting.clear() }
  }

  /** `module`: the URL of the core's browser module (web.mjs) */
  static async start(worker: Worker, module: string): Promise<SessionWorker> {
    const w = new SessionWorker(worker)
    await w.#call({ kind: 'init', module })
    return w
  }

  #call(request: DistributiveOmit<Request, 'id'>, transfer: Transferable[] = []): Promise<any> {
    const id = this.#next++
    return new Promise((resolve, reject) => { this.#waiting.set(id, { resolve, reject }); this.worker.postMessage({ ...request, id }, transfer) })
  }

  repair(white: SurfaceArrays, pial: SurfaceArrays, gap: number, options?: Record<string, unknown>): Promise<RepairResult> {
    return this.#call({ kind: 'repair', white, pial, gap, options })
  }

  thickness(white: SurfaceArrays, pial: SurfaceArrays, cap: number): Promise<Float32Array> {
    return this.#call({ kind: 'thickness', white, pial, cap })
  }

  terminate(): void { this.worker.terminate() }
}

// ── the worker's side ──
const inWorker = typeof (globalThis as any).WorkerGlobalScope !== 'undefined' && self instanceof (globalThis as any).WorkerGlobalScope
if (inWorker) {
  let nxr: any
  const surfaceOf = (a: SurfaceArrays, name: string, session: any) => session.put_made(madeSurface(nxr, a, name))
  const arraysOf = (m: any): SurfaceArrays => ({ positions: Float32Array.from(m.array('positions')), faces: Int32Array.from(m.array('faces')) })
  self.onmessage = async (e: MessageEvent<Request>) => {
    const r = e.data
    try {
      if (r.kind === 'init') {
        nxr = await (await import(/* @vite-ignore */ r.module)).nxrSession()
        ;(self as any).postMessage({ id: r.id, result: true })
        return
      }
      const session = new nxr.Session()
      const white = surfaceOf(r.white, 'white', session), pial = surfaceOf(r.pial, 'pial', session)
      if (r.kind === 'repair') {
        const made = session.repair_white_pial(white, pial, r.gap, r.options ?? {}).arguments.made
        const out = { white: arraysOf(session.object(made.white)), pial: arraysOf(session.object(made.pial)) }
        ;(self as any).postMessage({ id: r.id, result: out }, [out.white.positions.buffer, out.pial.positions.buffer, out.white.faces.buffer, out.pial.faces.buffer])
      } else {
        const made = session.thickness(white, pial, r.cap).arguments.made
        const values = Float32Array.from(session.object(made.thickness).array('values'))
        ;(self as any).postMessage({ id: r.id, result: values }, [values.buffer])
      }
    } catch (error) {
      ;(self as any).postMessage({ id: r.id, error: error instanceof Error ? error.message : String(error) })
    }
  }
}
