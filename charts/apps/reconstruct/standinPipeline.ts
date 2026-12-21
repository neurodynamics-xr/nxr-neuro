/**
 * THE STAND-IN PIPELINE: what the page runs until the released network's reader is in the core. It is a list of named steps for the pipeline runner and
 * nothing else in the page knows its content, so swapping it is handing the runner another list (`stepsFor('standin')` -> `stepsFor('released')`).
 * From the volume's attributes alone (shape and voxel-to-mm, never its values):
 *   1. white      a sphere made by the session's parametric manifold (icosahedral cells), centred in the volume, a third of its smaller extent wide;
 *   2. pial       the white pushed outward by a smooth bump, the scale a formula in the white's coordinates run by the TSL engine on the device;
 *   3. repair     the white and pial pair repaired (L-M29) in the worker's session;
 *   4. thickness  the cortex's thickness (L-ME18) in the worker's session.
 */
import type { WebGPURenderer } from 'three/webgpu'
import type { Manifold } from '../../src/objects/core'
import { positionsOf, facesOf } from '../../src/objects/fromManifold'
import { runOnDevice } from '../../src/engine/tsl/compositionObjects'
import type { Step } from '../../src/views/pipelineRunner'
import { madeSurface, type SessionWorker, type SurfaceArrays } from '../../src/views/sessionWorker'
import type { Described, NativeSession } from './nativeSession'
import { fitOnlySteps, networkSteps, type NativeOptions, type PageRun } from './nativePipelines'

/* eslint-disable @typescript-eslint/no-explicit-any */
export interface ReconstructionContext {
  nxr: any
  renderer: WebGPURenderer
  session: any
  volume: Manifold
  worker: SessionWorker
  /** the core's native session (serve.py) and the subject it reads, for the native pipelines */
  native?: NativeSession
  subject?: string
  /** what the steps fill */
  white?: Manifold
  pial?: Manifold
  thickness?: Float32Array
  /** every surface to draw (a pipeline with more than one pair): name, the page's made surface, colour */
  surfaces?: { name: string; manifold: Manifold; colour: string }[]
  /** the repair's flow on the page: each hemisphere's record (the TSL engine's, with the crossings checked) */
  repairRecords?: Record<string, unknown>[]
  /** the native session's objects the steps pass on (described, by id) */
  packageName?: string
  vertices?: Described
  /** the page engine's path: the image's field and the registration's transition in the native session; the network's run on the page (held fields, values read back) */
  image?: Described
  transition?: Described
  pageRun?: PageRun
  nativeSurfaces?: Described[]
  nativeThickness?: Described[]
  /** each native step's record (the steps computed and found, seconds) */
  record?: Record<string, unknown>
}

export interface StandinOptions { gap: number; cap: number; subdivisions: number }
export const STANDIN_DEFAULTS: StandinOptions = { gap: 0.5, cap: 8, subdivisions: 4 }

const arrays = (m: Manifold): SurfaceArrays => ({ positions: Float32Array.from(positionsOf(m)), faces: Int32Array.from(facesOf(m)) })

/** the centre and the radius (mm) of the sphere the stand-in makes, from the volume's attributes */
export function placement(volume: Manifold): { centre: [number, number, number]; radius: number } {
  const { shape, voxel_to_mm } = volume.properties() as { shape: number[]; voxel_to_mm: number[][] }
  const m = voxel_to_mm.flat()
  const at = (v: number[]) => [0, 1, 2].map((r) => m[4 * r]! * v[0]! + m[4 * r + 1]! * v[1]! + m[4 * r + 2]! * v[2]! + m[4 * r + 3]!)
  const lo = at([-0.5, -0.5, -0.5]), hi = at([shape[0]! - 0.5, shape[1]! - 0.5, shape[2]! - 0.5])
  const extent = [0, 1, 2].map((r) => Math.abs(hi[r]! - lo[r]!))
  return { centre: [0, 1, 2].map((r) => (lo[r]! + hi[r]!) / 2) as [number, number, number], radius: Math.min(...extent) / 3 }
}

export function standinSteps(options: Partial<StandinOptions> = {}): Step<ReconstructionContext>[] {
  const o = { ...STANDIN_DEFAULTS, ...options }
  return [
    { name: 'white surface from the volume', engine: 'session', run(c) {
      const { centre, radius } = placement(c.volume)
      const made = c.session.parametric({ icosahedral: { subdivisions: o.subdivisions } }, [0, 1, 2].map((r) => `${radius}*${'xyz'[r]}+${centre[r]}`), null, 'white')
      c.white = c.session.object(made.arguments.made.surface)
    } },
    { name: 'pial surface by a formula', engine: 'device', async run(c) {
      const { centre, radius } = placement(c.volume), white = c.white!
      const scale = `1.12 + 0.05 * sin(5 * (x - ${centre[0]}) / ${radius}) * cos(4 * (y - ${centre[1]}) / ${radius})`
      const op = c.nxr.Operator.function('expression', white, white, { expression: scale }, {}, 'pial_scale')
      const run = runOnDevice(c.nxr, c.renderer, { steps: [{ operator: op, output: 'scale' }], held: ['scale'] }, { nodes: [white], manifolds: [white] })
      const factor = await run.engine.read('scale')
      run.engine.dispose()
      const p = Float32Array.from(positionsOf(white))
      for (let v = 0; v < factor.length; v++) for (let r = 0; r < 3; r++) p[3 * v + r] = centre[r]! + (p[3 * v + r]! - centre[r]!) * factor[v]!
      c.pial = c.session.put_made(madeSurface(c.nxr, { positions: p, faces: Int32Array.from(facesOf(white)) }, 'pial'))
    } },
    { name: 'repair white and pial', engine: 'worker', async run(c) {
      const repaired = await c.worker.repair(arrays(c.white!), arrays(c.pial!), o.gap)
      c.white = c.session.put_made(madeSurface(c.nxr, repaired.white, 'white'))
      c.pial = c.session.put_made(madeSurface(c.nxr, repaired.pial, 'pial'))
    } },
    { name: 'cortical thickness', engine: 'worker', async run(c) {
      c.thickness = await c.worker.thickness(arrays(c.white!), arrays(c.pial!), o.cap)
    } },
  ]
}

/** the pipeline by name, the one place a pipeline is chosen: `standin` (in the page), `network` (the released model package, then the fit, in the native
 *  session), `fit` (the fit from start surfaces in the subject, in the native session) */
export function stepsFor(name: string, options: Partial<StandinOptions> & Partial<NativeOptions> = {}): Step<ReconstructionContext>[] {
  if (name === 'standin') return standinSteps(options)
  if (name === 'network') return networkSteps(options)
  if (name === 'fit') return fitOnlySteps(options)
  throw new Error(`no pipeline named '${name}'`)
}
