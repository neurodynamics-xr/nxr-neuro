/**
 * A PIPELINE RUNNER: named steps run in order, each reporting where it ran and how long it took, so a page shows per-step progress and a long step does not
 * look like a hang. A step is a function of the context the earlier steps filled; it says where it runs (`engine`: the TSL engine on the device, the core's
 * session on the page, a worker's session, the core's native session on the machine (a local server), or the page's own code moving results). Swapping a pipeline for another is handing the runner other steps, by name.
 *   Steps run one after another (each needs the last one's result); the page is not blocked by a step run in a worker, and between steps the runner yields to
 *   the page so the progress paints.
 */
export type StepEngine = 'device' | 'session' | 'worker' | 'native' | 'page'

export interface Step<Context> {
  name: string
  engine: StepEngine
  run(context: Context): Promise<void> | void
}

export type StepState = 'waiting' | 'running' | 'done' | 'failed'

export interface StepProgress { name: string; engine: StepEngine; state: StepState; ms: number | null; error?: string }

export class PipelineRunner<Context> {
  readonly progress: StepProgress[]
  #listeners: ((progress: readonly StepProgress[]) => void)[] = []

  constructor(readonly steps: readonly Step<Context>[]) {
    this.progress = steps.map((s) => ({ name: s.name, engine: s.engine, state: 'waiting', ms: null }))
  }

  onProgress(listener: (progress: readonly StepProgress[]) => void): () => void {
    this.#listeners.push(listener)
    return () => { this.#listeners = this.#listeners.filter((l) => l !== listener) }
  }

  #emit(): void { for (const l of this.#listeners) l(this.progress) }

  /** run every step on `context`; stops at the first failure (its message in the step's progress) and rethrows */
  async run(context: Context): Promise<readonly StepProgress[]> {
    for (const p of this.progress) Object.assign(p, { state: 'waiting', ms: null, error: undefined })
    this.#emit()
    for (let k = 0; k < this.steps.length; k++) {
      const p = this.progress[k]!
      p.state = 'running'
      this.#emit()
      await new Promise((r) => setTimeout(r, 0))   // let the page paint the running state
      const started = performance.now()
      try {
        await this.steps[k]!.run(context)
        p.state = 'done'
      } catch (error) {
        p.state = 'failed'
        p.error = error instanceof Error ? error.message : String(error)
        p.ms = performance.now() - started
        this.#emit()
        throw error
      }
      p.ms = performance.now() - started
      this.#emit()
    }
    return this.progress
  }
}
