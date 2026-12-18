/**
 * The two checks of the charts on nxr-neuro's classes, drawn into one figure:
 *   A. objects made from attributes and formulas, with no file: a sphere (the session's parametric manifold: the icosahedral cells, L-M27, with positions
 *      given by formulas) and a volume (Manifold.volume), each
 *      with a field whose values are a formula in the manifold's own coordinates (an `expression` operator, run by operations.execute);
 *   B. objects read from a dataset: a subject's surface and a field on it, opened from a folder (the browser's file system) through the core;
 *   C. a dataset's volume field as its three slices (one across each axis, at the centre), each slice made by the session as a restriction of the volume to
 *      the product of its two remaining lines, placed in millimetres, and drawn as an image plane in one 3-D axes.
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

/** C: a volume's field as its three slices, across k, j and i at the centre of each axis, each made through the session and drawn in `axes` (one
 *  colour range for the three). The volume handed in is the dataset's; the session works on a volume made from its attributes (shape and voxel-to-mm) */
export async function drawSlices(nxr: Nxr, volume: any, field: any, axes: Axes): Promise<Drawn> {
  const { shape, voxel_to_mm } = volume.properties() as { shape: number[]; voxel_to_mm: number[][] }
  const lattice = nxr.Manifold.volume(shape, { voxel_to_mm: voxel_to_mm.flat(), name: volume.name })
  const values = Float32Array.from(await field.array_io('values') as ArrayLike<number>)
  const intensity = nxr.Field.made(lattice, values, field.name)
  const session = new nxr.Session()
  session.put_made(lattice); session.put_made(intensity)
  const across = [['k', 2], ['j', 1], ['i', 0]] as const
  const planes = across.map(([axis, position]) => {
    const made = session.slice(lattice, axis, Math.floor(shape[position]! / 2)).arguments.made
    return { made, lines: [session.object(made.first_line), session.object(made.second_line)], plane: session.object(made.manifold), operator: session.object(made.operator) }
  })
  const out = nxr.operations.execute({
    fields: [intensity],
    steps: planes.map((p, n) => ({ operator: p.operator, inputs: { x: intensity.id }, output: `slice${n}` })),
    held: planes.map((_, n) => `slice${n}`),
  })
  let low = Infinity, high = -Infinity
  for (let n = 0; n < planes.length; n++) for (const v of Array.from(out[`slice${n}`].values as ArrayLike<number>)) { if (v < low) low = v; if (v > high) high = v }
  planes.forEach((p, n) => axes.draw(out[`slice${n}`], { on: p.plane, factors: p.lines, colormap: 'inferno', clim: [low, high] }))
  return { axes, what: `a dataset volume's three slices, across k, j and i at the centre, restrictions made by the session (${planes.map((p) => p.plane.properties().n_vertices).join(', ')} voxels)`, values: planes.length }
}

/** B: a subject's surface and volume, each with a field on it, read from a dataset in a folder the page was granted */
export async function drawFromDataset(nxr: Nxr, folder: FileSystemDirectoryHandle, surfaceAxes: Axes, volumeAxes: Axes,
  slicesAxes?: Axes, names = { subject: 'S1', surface: 'sphere', surfaceField: 'pattern', volume: 'lattice', volumeField: 'blob' }): Promise<Drawn[]> {
  const grant = await nxr.grant(folder, { mode: 'read' })
  const dataset = await nxr.open_dataset_io(grant.root)
  const subject = await dataset.subject_io(names.subject)
  const surface = await subject.manifold_io(names.surface), pattern = await subject.field_io(names.surfaceField)
  const volume = await subject.manifold_io(names.volume), blob = await subject.field_io(names.volumeField)
  await surfaceAxes.drawAsync(pattern, { on: surface, colormap: 'cividis' })
  await volumeAxes.drawAsync(blob, { on: volume, colormap: 'inferno' })
  const shape = (volume.properties().shape as number[]).join(' x ')
  const slices = slicesAxes ? [await drawSlices(nxr, volume, blob, slicesAxes)] : []
  return [
    { axes: surfaceAxes, what: `a field read from a dataset, on its subject's surface (${surface.properties().n_vertices} vertices)`, values: Number(pattern.properties().n_values) },
    { axes: volumeAxes, what: `a field read from a dataset, on its subject's volume (${shape} voxels)`, values: Number(blob.properties().n_values) },
    ...slices,
  ]
}

/** figures side by side, one 3-D axes each, on one chart session (its multiple-canvas mode): `containers` are their elements */
export async function layout(chart: ChartSession, containers: HTMLElement[]): Promise<{ figures: Figure[]; axes: Axes[] }> {
  const figures = await Promise.all(containers.map((container) => createFigure({ container, session: chart, backgroundColor: 0xffffff })))
  return { figures, axes: figures.map((f) => f.axes({ projection: '3d', upAxis: 'z' })) }
}
