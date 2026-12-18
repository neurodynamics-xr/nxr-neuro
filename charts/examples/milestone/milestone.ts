/**
 * The two checks of the charts on nxr-neuro's classes, drawn into one figure:
 *   A. objects made from attributes and formulas, with no file: a sphere (the session's parametric manifold: the icosahedral cells, L-M27, with positions
 *      given by formulas) and a volume (Manifold.volume), each
 *      with a field whose values are a formula in the manifold's own coordinates (an `expression` operator, run by operations.execute);
 *   B. objects read from a dataset: a subject's surface and a field on it, opened from a folder (the browser's file system) through the core.
 * Every object is the core's own class from its WebAssembly face; the charts choose each drawing from the object's attributes (`axes.draw`).
 */
import { createFigure, type Figure } from '../../src/Figure'
import type { ChartSession } from '../../src/ChartSession'
import type { Axes } from '../../src/Axes'

type Nxr = any   // the browser face (bindings/wasm-io/js/web.d.ts): the core's session and classes

export interface Drawn { axes: Axes; what: string; values: number }

/** A: a sphere made by parametric (icosahedral cells, positions 50 x, 50 y, 50 z) and a volume, each with a field by formula */
export function drawAnalytic(nxr: Nxr, sphereAxes: Axes, volumeAxes: Axes): Drawn[] {
  const session = new nxr.Session()
  const made = session.parametric({ icosahedral: { subdivisions: 4 } }, ['50*x', '50*y', '50*z'], null, 'sphere')
  const sphere = session.object(made.arguments.made.surface)
  const wave = nxr.Operator.function('expression', sphere, sphere, { expression: 'z / 50 * cos(3 * atan2(y, x))' }, {}, 'wave')
  const volume = nxr.Manifold.volume([24, 24, 24], { voxel_to_mm: [4, 0, 0, -46, 0, 4, 0, -46, 0, 0, 4, -46, 0, 0, 0, 1], name: 'lattice' })
  const blob = nxr.Operator.function('expression', volume, volume, { expression: 'exp(-((x - 10)^2 + y^2 + (z + 5)^2) / 450)' }, {}, 'blob')
  const out = nxr.operations.execute({ steps: [{ operator: wave, output: 'wave' }, { operator: blob, output: 'blob' }], held: ['wave', 'blob'] })
  sphereAxes.draw(out.wave, { on: sphere, colormap: 'viridis' })
  volumeAxes.draw(out.blob, { on: volume, colormap: 'inferno' })
  return [
    { axes: sphereAxes, what: `a field by formula on a parametric sphere (${sphere.properties().n_vertices} vertices)`, values: out.wave.values.length },
    { axes: volumeAxes, what: 'a field by formula on a volume (24 x 24 x 24 voxels)', values: out.blob.values.length },
  ]
}

/** B: a subject's surface and volume, each with a field on it, read from a dataset in a folder the page was granted */
export async function drawFromDataset(nxr: Nxr, folder: FileSystemDirectoryHandle, surfaceAxes: Axes, volumeAxes: Axes,
  names = { subject: 'S1', surface: 'sphere', surfaceField: 'pattern', volume: 'lattice', volumeField: 'blob' }): Promise<Drawn[]> {
  const grant = await nxr.grant(folder, { mode: 'read' })
  const dataset = await nxr.open_dataset_io(grant.root)
  const subject = await dataset.subject_io(names.subject)
  const surface = await subject.manifold_io(names.surface), pattern = await subject.field_io(names.surfaceField)
  const volume = await subject.manifold_io(names.volume), blob = await subject.field_io(names.volumeField)
  await surfaceAxes.drawAsync(pattern, { on: surface, colormap: 'cividis' })
  await volumeAxes.drawAsync(blob, { on: volume, colormap: 'inferno' })
  const shape = (volume.properties().shape as number[]).join(' x ')
  return [
    { axes: surfaceAxes, what: `a field read from a dataset, on its subject's surface (${surface.properties().n_vertices} vertices)`, values: Number(pattern.properties().n_values) },
    { axes: volumeAxes, what: `a field read from a dataset, on its subject's volume (${shape} voxels)`, values: Number(blob.properties().n_values) },
  ]
}

/** figures side by side, one 3-D axes each, on one chart session (its multiple-canvas mode): `containers` are their three elements */
export async function layout(chart: ChartSession, containers: HTMLElement[]): Promise<{ figures: Figure[]; axes: Axes[] }> {
  const figures = await Promise.all(containers.map((container) => createFigure({ container, session: chart, backgroundColor: 0xffffff })))
  return { figures, axes: figures.map((f) => f.axes({ projection: '3d', upAxis: 'z' })) }
}
