/**
 * THE RUNTIME CONTAINER: objects made in the page's session from expressions and session operations, with no stored data. It answers the same questions
 * as the native session (its objects from their attributes, an array by name), so the tree, the icons and the views treat its objects as any others.
 *
 * Every maker is an existing session operation or constructor; every number it uses is a field of its form, shown filled in (no hidden defaults).
 */
import type { ChartSession } from '../../src/ChartSession'
import { runOnDevice } from '../../src/engine/tsl/compositionObjects'
import type { ContainerObjects, Described, NativeArray, ObjectSource } from './nativeSession'

/* eslint-disable @typescript-eslint/no-explicit-any */
export const RUNTIME = 'runtime (made in the page)'

export class RuntimeSource implements ObjectSource {
  readonly session: any
  readonly made = new Map<string, any>()
  constructor(readonly nxr: any) { this.session = new nxr.Session() }

  async open(): Promise<void> {}

  /** an instance of the four classes kept in the container (put in the session) */
  keep(instance: any): any {
    const held = this.session.object(instance.id) ?? this.session.put_made(instance)
    this.made.set(held.id, held)
    return held
  }
  instance(id: string): any { return this.made.get(id) ?? this.session.object(id) }

  classOf(o: any): string {
    const n = this.nxr
    if (o instanceof n.Manifold) return 'manifold'
    if (o instanceof n.Field) return 'field'
    if (o instanceof n.Operator) return 'operator'
    if (o instanceof n.Selection) return 'selection'
    return 'unknown'
  }

  describe(o: any): Described {
    const properties = { ...(o.properties?.() ?? {}) } as Record<string, any>
    const arrays = (o.array_names?.() ?? []).map((name: string) => { const s = o.array_source(name); return { name, shape: s.shape, dtype: String(s.dtype) } })
    const out: Described = { id: o.id, name: o.name, class: this.classOf(o), properties, arrays }
    const manifold = properties.manifold_id ?? o.manifold?.id
    if (manifold) out.manifold = manifold
    if (properties.from_manifold_id) out.from_manifold = properties.from_manifold_id
    if (properties.to_manifold_id) out.to_manifold = properties.to_manifold_id
    return out
  }

  async objects(): Promise<ContainerObjects> {
    const all = [...this.made.values()].map((o) => this.describe(o))
    const of = (c: string) => all.filter((o) => o.class === c)
    return { manifolds: of('manifold'), fields: of('field'), operators: of('operator'), selections: of('selection') }
  }

  async array(id: string, name: string): Promise<NativeArray> {
    const o = this.instance(id)
    if (!o) throw new Error(`no object ${id} in the runtime container`)
    const s = o.array_source(name)
    const raw = o.array(name) as any
    const values = raw.data ?? raw
    return { values, shape: s.shape, dtype: String(s.dtype) }
  }

  /** a session operation applied in the page's session; its made objects kept */
  applied(name: string, args: Record<string, unknown>): Record<string, any> {
    const done = this.session.apply(this.session.propose(name, args))
    if (done.result !== 'applied') throw new Error(`${name}: ${done.reason ?? done.result}`)
    const made = done.arguments.made ?? (done.arguments.id ? { selection: done.arguments.id } : {})
    const out: Record<string, any> = {}
    for (const [role, id] of Object.entries(made)) { const o = this.session.object(id as string); if (o) out[role] = this.keep(o) }
    return out
  }
}

// ── THE MAKERS ─────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────
export interface Parameter { key: string; label: string; value: string; kind?: 'number' | 'text' | 'manifold' | 'field' | 'operator' | 'choice'; choices?: string[] }
export interface Maker {
  name: string
  group: 'new manifold' | 'new field' | 'new selection' | 'apply'
  /** the operation or constructor it is, and its library row */
  operation: string
  parameters: Parameter[]
  make(values: Record<string, string>, runtime: RuntimeSource, chart: ChartSession): Promise<any[]>
}

const num = (v: string, what: string) => { const x = Number(v); if (!Number.isFinite(x)) throw new Error(`${what}: '${v}' is not a number`); return x }
const frame = (unit: string) => ({ name: `model ${unit}`, unit })

export const MAKERS: Maker[] = [
  {
    name: 'sphere', group: 'new manifold', operation: 'parametric, icosahedral domain (L-M27)',
    parameters: [{ key: 'subdivisions', label: 'subdivisions', value: '4' }, { key: 'radius', label: 'radius', value: '50' },
      { key: 'unit', label: 'unit', value: 'mm', kind: 'choice', choices: ['mm', 'm'] }, { key: 'name', label: 'name', value: 'sphere', kind: 'text' }],
    async make(v, r) {
      const R = num(v.radius!, 'radius')
      const made = r.session.parametric({ icosahedral: { subdivisions: num(v.subdivisions!, 'subdivisions') } }, [`${R}*x`, `${R}*y`, `${R}*z`], frame(v.unit!), v.name)
      return [r.keep(r.session.object(made.arguments.made.surface))]
    },
  },
  {
    name: 'torus (a lattice periodic along both axes)', group: 'new manifold', operation: 'parametric, lattice domain (L-M26), periodic [true, true]',
    parameters: [{ key: 'nu', label: 'vertices around the tube axis', value: '96' }, { key: 'nv', label: 'vertices around the tube', value: '48' },
      { key: 'R', label: 'major radius', value: '40' }, { key: 'r', label: 'minor radius', value: '15' },
      { key: 'unit', label: 'unit', value: 'mm', kind: 'choice', choices: ['mm', 'm'] }, { key: 'name', label: 'name', value: 'torus', kind: 'text' }],
    async make(v, r) {
      const nu = num(v.nu!, 'vertices'), nv = num(v.nv!, 'vertices'), R = num(v.R!, 'major radius'), s = num(v.r!, 'minor radius')
      const made = r.session.parametric({ lattice: { vertices: [nu, nv], origin: [0, 0], spacing: [(2 * Math.PI) / nu, (2 * Math.PI) / nv], periodic: [true, true] } },   // a periodic axis keeps its vertices distinct: the period is vertices x spacing, no seam
        [`(${R}+${s}*cos(v))*cos(u)`, `(${R}+${s}*cos(v))*sin(u)`, `${s}*sin(v)`], frame(v.unit!), v.name)
      return [r.keep(r.session.object(made.arguments.made.surface))]
    },
  },
  {
    name: 'plane', group: 'new manifold', operation: 'parametric, lattice domain (L-M26)',
    parameters: [{ key: 'nu', label: 'vertices along u', value: '64' }, { key: 'nv', label: 'vertices along v', value: '64' }, { key: 'spacing', label: 'spacing', value: '1' },
      { key: 'unit', label: 'unit', value: 'mm', kind: 'choice', choices: ['mm', 'm'] }, { key: 'name', label: 'name', value: 'plane', kind: 'text' }],
    async make(v, r) {
      const h = num(v.spacing!, 'spacing')
      const made = r.session.parametric({ lattice: { vertices: [num(v.nu!, 'vertices'), num(v.nv!, 'vertices')], origin: [0, 0], spacing: [h, h] } }, ['u', 'v', '0'], frame(v.unit!), v.name)
      return [r.keep(r.session.object(made.arguments.made.surface))]
    },
  },
  {
    name: 'volume (a lattice)', group: 'new manifold', operation: 'Manifold.volume',
    parameters: [{ key: 'n', label: 'voxels along each axis', value: '48' }, { key: 'voxel', label: 'voxel size (mm)', value: '2' }, { key: 'name', label: 'name', value: 'volume', kind: 'text' }],
    async make(v, r) {
      const n = num(v.n!, 'voxels'), h = num(v.voxel!, 'voxel size'), o = -h * (n - 1) / 2
      return [r.keep(r.nxr.Manifold.volume([n, n, n], { voxel_to_mm: [h, 0, 0, o, 0, h, 0, o, 0, 0, h, o, 0, 0, 0, 1], name: v.name }))]
    },
  },
  {
    name: 'line', group: 'new manifold', operation: 'Manifold.line',
    parameters: [{ key: 'count', label: 'samples', value: '1000' }, { key: 'spacing', label: 'spacing', value: '0.001' }, { key: 'unit', label: 'unit', value: 's', kind: 'text' },
      { key: 'origin', label: 'origin', value: '0' }, { key: 'dimension', label: 'dimension', value: 'time', kind: 'text' }, { key: 'name', label: 'name', value: 'time', kind: 'text' }],
    async make(v, r) {
      return [r.keep(r.nxr.Manifold.line(num(v.count!, 'samples'), num(v.spacing!, 'spacing'), v.unit, num(v.origin!, 'origin'), v.name, v.dimension))]
    },
  },
  {
    name: 'product of two manifolds', group: 'new manifold', operation: 'product (L-M40)',
    parameters: [{ key: 'a', label: 'first factor', value: '', kind: 'manifold' }, { key: 'b', label: 'second factor', value: '', kind: 'manifold' }],
    async make(v, r) { return [r.keep(r.nxr.product(r.instance(v.a!), r.instance(v.b!)))] },
  },
  {
    name: 'by formula (TSL engine)', group: 'new field', operation: 'expression (L-P11), run by the TSL engine',
    parameters: [{ key: 'manifold', label: 'on', value: '', kind: 'manifold' }, { key: 'expression', label: 'formula of the manifold\'s coordinates', value: 'sin(0.2*x)*cos(0.15*y)', kind: 'text' },
      { key: 'name', label: 'name', value: 'formula', kind: 'text' }],
    async make(v, r, chart) {
      const m = r.instance(v.manifold!)
      const op = r.nxr.Operator.function('expression', m, m, { expression: v.expression }, {}, v.name)
      const run = runOnDevice(r.nxr, chart.renderer as any, { steps: [{ operator: op, output: 'value' }], held: ['value'] } as any, { nodes: [m], manifolds: [m] })
      const values = Float32Array.from(await run.engine.read('value'))
      run.engine.dispose()
      return [r.keep(r.nxr.Field.made(m, values, v.name))]
    },
  },
  {
    name: 'spectrally on a lattice: a gain of the gain library on noise or a delta', group: 'new field', operation: 'noise_field / delta_field (L-C04), lattice_fourier (L-B01), lattice_bank (L-F02)',
    parameters: [{ key: 'volume', label: 'on the lattice', value: '', kind: 'manifold' }, { key: 'source', label: 'applied to', value: 'noise', kind: 'choice', choices: ['noise', 'delta'] },
      { key: 'seed', label: 'noise seed (uniform in [-1, 1])', value: '1' }, { key: 'shape', label: 'gain (the library\'s shape)', value: 'log_gabor', kind: 'text' },
      { key: 'parameters', label: 'its parameters (JSON)', value: '{"centre": 0.08, "kappa": 0.6}', kind: 'text' }, { key: 'multiplier', label: 'multiplier', value: '1' },
      { key: 'name', label: 'name', value: 'band', kind: 'text' }],
    async make(v, r) {
      const volume = r.instance(v.volume!)
      const shape = volume.properties().shape as number[]
      const label = `${v.name} input (${v.source === 'noise' ? `noise, seed ${v.seed}` : 'delta at the centre'})`
      const centre = ((shape[0]! >> 1) * shape[1]! + (shape[1]! >> 1)) * shape[2]! + (shape[2]! >> 1)   // the centre voxel
      const made = v.source === 'noise'
        ? r.applied('noise_field', { manifold: volume.id, seed: num(v.seed!, 'seed'), distribution: 'uniform', low: -1, high: 1, name: label })
        : r.applied('delta_field', { manifold: volume.id, cell: centre, amplitude: 1, name: label })
      const input = Object.values(made)[0]
      const forward = r.applied('lattice_fourier', { direction: 'forward', field: input.id })
      const bank = r.applied('lattice_bank', { spectrum: forward.spectrum.id, volume: volume.id, members: [{ shape: v.shape, parameters: JSON.parse(v.parameters!), multiplier: num(v.multiplier!, 'multiplier') }], riesz_order: 0 })
      return [input, ...Object.values(forward), ...Object.values(bank)]
    },
  },
  {
    name: 'spectrally on a surface: a gain of the gain library on noise or a delta, through the eigenmodes', group: 'new field', operation: 'eigensolve (L-M01), exterior_calculus (the vertex mass), noise_field / delta_field (L-C04), eigenmode_gain (L-F02 through L-B05)',
    parameters: [{ key: 'surface', label: 'on the surface', value: '', kind: 'manifold' }, { key: 'modes', label: 'eigenmodes solved', value: '300' },
      { key: 'source', label: 'applied to', value: 'delta', kind: 'choice', choices: ['noise', 'delta'] }, { key: 'seed', label: 'noise seed (normal, mean 0, standard deviation 1)', value: '1' },
      { key: 'cell', label: 'delta at vertex', value: '0' }, { key: 'shape', label: 'gain (a shape of lambda, 1/length^2)', value: 'heat', kind: 'text' },
      { key: 'parameters', label: 'its parameters (JSON; t in length^2)', value: '{"t": 25}', kind: 'text' }, { key: 'name', label: 'name', value: 'spectral', kind: 'text' }],
    async make(v, r) {
      const surface = r.instance(v.surface!)
      const modes = r.applied('eigensolve', { surface: surface.id, modes: num(v.modes!, 'modes') })
      const calculus = r.applied('exterior_calculus', { surface: surface.id, mesh: 'intrinsic' })   // the intrinsic mesh the solve is on: the same vertex mass
      const label = `${v.name} input (${v.source === 'noise' ? `noise, seed ${v.seed}` : `delta at vertex ${v.cell}`})`
      const made = v.source === 'noise'
        ? r.applied('noise_field', { manifold: surface.id, seed: num(v.seed!, 'seed'), distribution: 'normal', mean: 0, standard_deviation: 1, name: label })
        : r.applied('delta_field', { manifold: surface.id, cell: num(v.cell!, 'vertex'), amplitude: 1, name: label })
      const input = Object.values(made)[0]
      const gain = r.applied('eigenmode_gain', { field: input.id, eigenvalues: modes.eigenvalues.id, kinds: modes.kinds.id, eigenvectors: modes.eigenvectors.id, mass: calculus.hodge0.id,
        shape: v.shape, parameters: JSON.parse(v.parameters!), name: v.name })
      return [input, ...Object.values(gain)]
    },
  },
  {
    name: 'distance ball', group: 'new selection', operation: 'make_selection, distance form (L-S05, heat distance L-ME13)',
    parameters: [{ key: 'manifold', label: 'on', value: '', kind: 'manifold' }, { key: 'centre', label: 'centre vertex', value: '0' }, { key: 'radius', label: 'radius (the positions\' unit)', value: '15' },
      { key: 't', label: 'heat time coefficient', value: '1' }, { key: 'boundary', label: 'boundary', value: 'neumann', kind: 'choice', choices: ['neumann', 'dirichlet'] },
      { key: 'mass', label: 'mass', value: 'lumped', kind: 'choice', choices: ['lumped', 'consistent'] }, { key: 'name', label: 'name', value: 'ball', kind: 'text' }],
    async make(v, r) {
      const made = r.applied('make_selection', { manifold: v.manifold, name: v.name,
        distance: { centre: num(v.centre!, 'centre'), radius: num(v.radius!, 'radius'), time_coefficient: num(v.t!, 't'), boundary: v.boundary, mass: v.mass } })
      return Object.values(made)
    },
  },
  {
    name: 'span on a line', group: 'new selection', operation: 'Selection.spans (L-S05)',
    parameters: [{ key: 'line', label: 'on the line', value: '', kind: 'manifold' }, { key: 'start', label: 'start (the line\'s unit)', value: '0.2' }, { key: 'stop', label: 'stop', value: '0.4' },
      { key: 'name', label: 'name', value: 'span', kind: 'text' }],
    async make(v, r) {
      return [r.keep(r.nxr.Selection.spans(r.instance(v.line!), { data: new Float64Array([num(v.start!, "start"), num(v.stop!, "stop")]), shape: [1, 2] }, [v.name], v.name))]
    },
  },
  {
    name: 'exterior calculus of a surface (d0, d1, the Hodge stars)', group: 'apply', operation: 'exterior_calculus (d0 L-D01, d1 L-D02, the Hodge stars)',
    parameters: [{ key: 'surface', label: 'surface', value: '', kind: 'manifold' }, { key: 'mesh', label: 'mesh', value: 'embedded', kind: 'choice', choices: ['embedded', 'intrinsic'] }],
    async make(v, r) { return Object.values(r.applied('exterior_calculus', { surface: v.surface, mesh: v.mesh })) },
  },
  {
    name: 'an operator to a field', group: 'apply', operation: 'a composition run by the C++ engine in the page (operations.execute)',
    parameters: [{ key: 'operator', label: 'operator', value: '', kind: 'operator' }, { key: 'field', label: 'field', value: '', kind: 'field' }, { key: 'name', label: 'name', value: 'applied', kind: 'text' }],
    async make(v, r) {
      const op = r.instance(v.operator!), field = r.instance(v.field!)
      const out = r.nxr.operations.execute({ fields: [field], steps: [{ operator: op, inputs: { x: field.id }, output: 'y', name: v.name }], held: ['y'] })
      return [r.keep(out.y)]
    },
  },
]
