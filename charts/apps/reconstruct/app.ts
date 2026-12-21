/**
 * THE RECONSTRUCTION APP's logic, apart from the page's markup so a check can drive it: open a subject's volume from a folder, run a pipeline through the
 * session, see the surfaces on the slices, save them back. Built from the charts' reusable components (`src/views`): the volume viewer, the surface overlay,
 * the pipeline runner, the session worker and the save component.
 */
import { ChartSession } from '../../src/ChartSession'
import { createFigure, type Figure } from '../../src/Figure'
import type { Axes } from '../../src/Axes'
import type { Manifold, Field } from '../../src/objects/core'
import { VolumeSlices } from '../../src/views/volumeSlices'
import { SurfaceOverlay } from '../../src/views/surfaceOverlay'
import { PipelineRunner, type StepProgress } from '../../src/views/pipelineRunner'
import { SessionWorker } from '../../src/views/sessionWorker'
import { SaveResults, type SaveItem } from '../../src/views/saveResults'
import { stepsFor, type ReconstructionContext } from './standinPipeline'
import type { NativeSession } from './nativeSession'
import type { NativeOptions } from './nativePipelines'

/* eslint-disable @typescript-eslint/no-explicit-any */
type Nxr = any

export interface Panels { slices: [HTMLElement, HTMLElement, HTMLElement]; view3d: HTMLElement }

export interface OpenChoice { subject: string; volume: string; field: string }

export class ReconstructApp {
  figures: Figure[] = []
  viewer: VolumeSlices | null = null
  overlay: SurfaceOverlay | null = null
  context: ReconstructionContext | null = null
  progress: readonly StepProgress[] = []
  #root = ''
  #subject = ''
  native: NativeSession | null = null
  options: Partial<NativeOptions> = {}
  #listeners: ((progress: readonly StepProgress[]) => void)[] = []

  private constructor(readonly nxr: Nxr, readonly chart: ChartSession, readonly panels: Panels, readonly worker: SessionWorker, public pipeline: string) {}

  static async create(nxr: Nxr, chart: ChartSession, panels: Panels, moduleUrl: string, worker: Worker, pipeline = 'standin'): Promise<ReconstructApp> {
    // `pipeline`: a name stepsFor knows (standin, network, fit)
    return new ReconstructApp(nxr, chart, panels, await SessionWorker.start(worker, moduleUrl), pipeline)
  }

  onProgress(listener: (progress: readonly StepProgress[]) => void): void { this.#listeners.push(listener) }

  /** what a granted folder holds: the subjects, and for each the volumes and the fields on them */
  async inventory(root: string): Promise<{ subject: string; volumes: { name: string; fields: string[] }[] }[]> {
    const dataset = await this.nxr.open_dataset_io(root)
    const out = []
    for (const subject of await dataset.subjects_io()) {
      const manifolds = (await subject.manifolds_io()) as Manifold[]
      const fields = (await subject.fields_io()) as Field[]
      const volumes = manifolds.filter((m) => (m.properties() as any).kind === 'volume')
        .map((v) => ({ name: v.name, fields: fields.filter((f) => (f as any).row?.value_type && (f as any).row.manifold_id === v.id).map((f) => f.name) }))
      out.push({ subject: subject.name as string, volumes })
    }
    return out
  }

  /** open the chosen volume: the viewer on three slices and a 3-D view */
  async open(root: string, choice: OpenChoice): Promise<void> {
    this.#root = root; this.#subject = choice.subject
    const dataset = await this.nxr.open_dataset_io(root)
    const subject = await dataset.subject_io(choice.subject)
    const volume = await subject.manifold_io(choice.volume), field = await subject.field_io(choice.field)
    await this.#show(volume, field)
  }

  /** open the chosen volume from the core's native session (serve.py): its attributes and values read back, made in the page's session; nothing picked */
  async openFromNative(native: NativeSession, subject: string, fieldName: string): Promise<void> {
    this.native = native; this.#subject = subject
    const objects = await native.objects(subject)
    const field = objects.fields.find((f) => f.name === fieldName)
    if (!field) throw new Error(`no field '${fieldName}' in ${subject}`)
    const lattice = objects.manifolds.find((m) => m.id === field.manifold)
    if (!lattice || lattice.properties.kind !== 'volume') throw new Error(`'${fieldName}' does not lie on a volume`)
    await native.open(subject)
    const values = await native.array(field.id, 'values')
    const { shape, voxel_to_mm } = lattice.properties as { shape: number[]; voxel_to_mm: number[][] }
    const volume = this.nxr.Manifold.volume(shape, { voxel_to_mm: voxel_to_mm.flat(), name: lattice.name }) as Manifold
    const made = this.nxr.Field.made(volume, Float32Array.from(values.values as Float32Array), field.name) as Field
    await this.#show(volume, made)
  }

  /** open a volume and a field made in the page (the runtime container): nothing to read */
  async openMade(volume: Manifold, field: Field): Promise<void> {
    if ((volume.properties() as any).kind !== 'volume') throw new Error(`'${volume.name}' is no lattice volume`)
    await this.#show(volume, field)
  }

  async #show(volume: Manifold, field: Field): Promise<void> {
    this.close()
    this.figures = await Promise.all([...this.panels.slices, this.panels.view3d].map((container) => createFigure({ container, session: this.chart, backgroundColor: 0xffffff })))
    const axes = this.figures.map((f) => f.axes({ projection: '3d', upAxis: 'z' })) as Axes[]
    const session = new this.nxr.Session()
    this.viewer = await VolumeSlices.open(this.nxr, this.chart.renderer, session, volume, field, [axes[0]!, axes[1]!, axes[2]!], axes[3]!)
    this.overlay = new SurfaceOverlay(this.viewer)
    this.context = { nxr: this.nxr, renderer: this.chart.renderer, session, volume: this.viewer.lattice, worker: this.worker,
      native: this.native ?? undefined, subject: this.#subject }
    this.chart.start()
  }

  /** run the pipeline; the surfaces appear on the slices when it ends */
  async run(): Promise<readonly StepProgress[]> {
    if (!this.context || !this.overlay) throw new Error('open a volume first')
    const runner = new PipelineRunner<ReconstructionContext>(stepsFor(this.pipeline, this.options))
    runner.onProgress((p) => { this.progress = p; for (const l of this.#listeners) l(p) })
    await runner.run(this.context)
    if (this.context.surfaces) for (const s of this.context.surfaces) this.overlay.set(s.name, s.manifold, s.colour)
    else {
      this.overlay.set('white', this.context.white!, '#ff5a36')
      this.overlay.set('pial', this.context.pial!, '#3fa7ff')
    }
    return runner.progress
  }

  /** what to save: the thickness field (on the pial) first, then the two surfaces, each with the producer of this run */
  items(): SaveItem[] {
    const c = this.context
    if (!c?.white || !c.pial || !c.thickness) throw new Error('run the pipeline first')
    const producer = { app: 'reconstruct', pipeline: this.pipeline, steps: this.progress.map((p) => p.name) }
    const thickness = c.session.put_made(this.nxr.Field.made(c.pial, c.thickness, 'thickness'))
    return [
      { object: thickness, name: 'thickness', producer },
      { object: c.pial, name: 'pial', producer },
      { object: c.white, name: 'white', producer },
    ]
  }

  saver(): SaveResults {
    if (!this.context) throw new Error('open a volume first')
    return new SaveResults(this.nxr, this.context.session, this.#root, this.#subject)
  }

  close(): void {
    this.overlay?.dispose(); this.overlay = null
    this.viewer = null
    for (const f of this.figures) f.dispose()
    this.figures = []
  }
}
