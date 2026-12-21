/**
 * THE PLAN of a described composition (nxr-neuro `session/describe.h`, the schema's `$defs.description`), made before anything is made on a device and with no
 * GPU: every step's shapes checked against its fields, each elementwise step fused into the step that makes its input, each intermediate field given a buffer
 * from a pool that takes it back after its last read, and the device bytes stated. A form this engine does not run is refused here, by name.
 *
 * Values are [cells x channels], channels fastest (the description's layout): the value of channel `ch` of cell `c` is at `c * channels + ch`.
 */
import { parseFormula } from './formula'

/* the document, as the core writes it: only what the plan reads */
export interface DocumentManifold { id?: string; kind: string; shape?: number[]; count?: number; cells?: (number | null)[] | null }
export interface DocumentField {
  id: string; name?: string; manifold: DocumentManifold; rank: number; channels: number; value_type?: string | null; unit?: string; frame?: string
}
export interface DocumentOperator {
  id: string; name?: string; form: string; library?: string; from?: string; to?: string; inputs: Record<string, string>; params: Record<string, any>
  output: string; cpu_only?: boolean
}
export interface DocumentArray { id: string; dtype: string; shape: number[] }
export interface CompositionDocument {
  kind: 'description'; version: number; arrays: DocumentArray[]; fields: DocumentField[]; operators: DocumentOperator[]; held: string[]; bytes?: Record<string, unknown>
  composed?: unknown[]
}

/** the forms this engine realises, by name. A form not here is refused at plan with its name; a coming form is added to this set with its kernel
 *  (`compositionKernels.ts`) and its shape check (`CHECKS` below) together. */
export const REALISED_FORMS = ['expression', 'threshold', 'add', 'multiply', 'maximum', 'dense', 'neighbour_sum', 'restriction', 'channel_map', 'convolution', 'sample_at_points', 'reduce'] as const
/** the pointwise forms: a step of one of these whose input only it reads is applied in the epilogue of the step that makes the input */
export const POINTWISE_FORMS = new Set(['add', 'multiply', 'maximum', 'threshold'])
/** an array read as indices (int32); every other array is read as float32 */
const INTEGER_ROLES = new Set(['table'])

export interface PlannedField { id: string; name: string; manifold: DocumentManifold; rank: number; channels: number; cells: number; size: number; valueType: string | null }
/** a step: a form's operator and the pointwise operators applied to its value in the same thread (`role`: which of x, y the running value is) */
export interface PlannedStep {
  /** the step's operator: what its program computes before the epilogue */
  operator: DocumentOperator
  /** a channel_map step: the neighbour sum whose value is its `add`, read in the same thread as the sum over the table's neighbours (never written) */
  gather: DocumentOperator | null
  /** a channel_map step: the channel_maps after it, each adding its map of another input to the running value (its `add`): one matrix product over the stacked inputs */
  stacked: DocumentOperator[]
  /** the pointwise operators applied to its value in the same thread (`role`: which of x, y the running value is) */
  epilogue: { operator: DocumentOperator; role: 'x' | 'y' }[]
  output: string
  /** the storage buffers its program binds: its output, its operands (fields and arrays), the other operand of each fused step, and its own scratch buffer */
  storageBuffers: number
}

/** the fields and arrays a step reads or writes through a buffer, in an order that depends on its structure only: its output; the operator's operands by role;
 *  the gathered neighbour sum's (x, table); each stacked map's (by role); the other operand of each fused pointwise step. A value fused away (the neighbour sum's,
 *  each running sum) has no buffer and is not listed. */
export function stepOperands(step: Pick<PlannedStep, 'operator' | 'gather' | 'stacked' | 'epilogue' | 'output'>): string[] {
  const fusedAway = new Set<string>([...(step.gather ? [step.gather.output] : []), step.operator.output, ...step.stacked.map((m) => m.output), ...step.epilogue.map((e) => e.operator.output)])
  fusedAway.delete(step.output)
  const byRole = (op: DocumentOperator) => Object.keys(op.inputs).sort().map((role) => op.inputs[role]!)
  const ids = [step.output, ...byRole(step.operator), ...(step.gather ? byRole(step.gather) : []), ...step.stacked.flatMap(byRole),
    ...step.epilogue.flatMap((e) => { const o = e.role === 'x' ? e.operator.inputs.y : e.operator.inputs.x; return o === undefined ? [] : [o] })]
  return [...new Set(ids.filter((id) => !fusedAway.has(id)))]
}
export interface PlanBytes { arrays: number; inputs: number; held: number; pool: number; /** the partial results of the reductions (small, a program's own, outside the peak) */ scratch: number; peak: number; /** every made field a buffer of its own */ unpooled: number }
export interface CompositionPlan {
  fields: Map<string, PlannedField>
  steps: PlannedStep[]
  /** the pool's buffers, in float32 elements */
  slots: number[]
  /** field id -> pool slot; held and input fields are not in the pool, nor is a field fused away */
  slotOf: Map<string, number>
  inputs: string[]
  held: string[]
  /** array id -> how it is read */
  arrayKinds: Map<string, 'float' | 'int'>
  arrays: Map<string, DocumentArray>
  bytes: PlanBytes
}
export interface PlanOptions {
  /** device bytes the run may hold; over it the plan is refused */
  budgetBytes?: number
  /** the storage buffers a program may bind on the device (its `maxStorageBuffersPerShaderStage`): a fused step stops before it would bind more, and a step that
   *  binds more on its own is refused. The default is WebGPU's default limit, 8, which every device offers */
  storageBuffers?: number
}

/** WebGPU's default `maxStorageBuffersPerShaderStage`: every device offers it */
export const DEFAULT_STORAGE_BUFFERS = 8

const product = (shape: number[]): number => shape.reduce((a, b) => a * b, 1)

/** a manifold's count of cells of a rank (a lattice's voxels are its only cells) */
export function cellsOf(m: DocumentManifold, rank: number): number {
  if (m.kind === 'lattice') {
    if (rank !== 0) throw new Error(`a lattice's cells are its voxels (rank 0), not cells of rank ${rank}`)
    return product(m.shape ?? [])
  }
  if (rank === 0) return m.count as number
  const n = m.cells?.[rank]
  if (typeof n !== 'number') throw new Error(`the manifold '${m.id}' does not record its count of cells of rank ${rank}`)
  return n
}

/** how an array of `length` values broadcasts over a field of `channels` and `cells`: one a channel, one a cell or one an element (`over` settles a tie) */
export function broadcastOf(length: number, channels: number, cells: number, over?: string): 'channels' | 'cells' | 'elements' | undefined {
  const ways = { channels, cells, elements: channels * cells } as const
  if (over === 'channels' || over === 'cells' || over === 'elements') return ways[over] === length ? over : undefined
  const hits = (Object.keys(ways) as (keyof typeof ways)[]).filter((k) => ways[k] === length)
  if (hits.length > 1) throw new Error(`an array of ${length} values broadcasts over [${cells} cells, ${channels} channels] more than one way: say params.over`)
  return hits[0]
}

/** how a field `other` read with a field `x` by add, multiply or maximum is read at x's element: element for element (x's shape), its one cell's channels over every
 *  cell of x ('channels'), or its one value over every element ('value'); undefined when it is none of these. The C++ engine's rule (session/src/cpu_engine.cpp) */
export function fieldBroadcastOf(other: PlannedField, x: PlannedField): 'elements' | 'channels' | 'value' | undefined {
  if (other.size === x.size) return 'elements'
  if (other.cells !== 1) return undefined
  if (other.channels === x.channels) return 'channels'
  return other.channels === 1 ? 'value' : undefined
}

/** the threads of a workgroup, and the workgroups a reduction over `cells` cells uses (each thread takes cells a whole grid apart; at most 256 workgroups, so 16,384 threads) */
export const WORKGROUP_THREADS = 64
export const reduceWorkgroups = (cells: number): number => Math.min(256, Math.max(1, Math.ceil(cells / WORKGROUP_THREADS)))

/** a convolution's output extent along one axis of `n` voxels (torch's conv3d, and conv_transpose3d when `transpose`); 0 when the lattice is smaller than the kernel */
export function convolutionExtent(n: number, kernel: number, stride: number, pad: number, transpose: boolean): number {
  if (transpose) return (n - 1) * stride - 2 * pad + kernel
  return n + 2 * pad < kernel ? 0 : Math.floor((n + 2 * pad - kernel) / stride) + 1
}

/** check the document and plan its buffers; nothing is made on a device. Throws on a form the engine lacks or a shape that does not fit, naming the operator. */
export function planComposition(doc: CompositionDocument, options: PlanOptions = {}): CompositionPlan {
  if (doc?.kind !== 'description' || doc.version !== 1) throw new Error(`not a description of version 1 (${doc?.kind}, ${doc?.version})`)
  const fields = new Map<string, PlannedField>()
  for (const f of doc.fields) {
    const cells = cellsOf(f.manifold, f.rank)
    fields.set(f.id, { id: f.id, name: f.name ?? f.id, manifold: f.manifold, rank: f.rank, channels: f.channels, cells, size: cells * f.channels, valueType: f.value_type ?? null })
  }
  const arrays = new Map(doc.arrays.map((a) => [a.id, a]))
  for (const id of fields.keys()) if (arrays.has(id)) throw new Error(`'${id}' names both a field and an array`)
  const arrayKinds = new Map<string, 'float' | 'int'>()
  const made = new Set<string>()
  const lastRead = new Map<string, number>()
  let scratchElements = 0

  doc.operators.forEach((op, i) => {
    const where = `operator '${op.id}' (${op.form}${op.name ? `, ${op.name}` : ''}): `
    const fail = (why: string): never => { throw new Error(where + why) }
    if (op.cpu_only) fail('is run by the CPU engine only (a sparse operator); it is not realised on the TSL engine')
    if (!(REALISED_FORMS as readonly string[]).includes(op.form)) fail(`the form '${op.form}' is not realised on the TSL engine yet`)
    const field = (role: string): PlannedField => fields.get(op.inputs[role]!) ?? fail(`its '${role}' (${op.inputs[role]}) is not a field of the document`)
    const array = (role: string): DocumentArray => arrays.get(op.inputs[role]!) ?? fail(`its '${role}' (${op.inputs[role]}) is not an array of the document`)
    const out = fields.get(op.output) ?? fail(`its output '${op.output}' is not a field of the document`)
    if (made.has(op.output)) fail(`'${op.output}' is written twice`)
    const p = op.params ?? {}
    for (const [role, id] of Object.entries(op.inputs)) {
      if (fields.has(id)) lastRead.set(id, i)
      else if (arrays.has(id)) {
        const kind = INTEGER_ROLES.has(role) ? 'int' : 'float'
        if (arrayKinds.get(id) && arrayKinds.get(id) !== kind) fail(`the array '${id}' is read both as indices and as values`)
        arrayKinds.set(id, kind)
      } else fail(`its '${role}' (${id}) is neither a field nor an array of the document`)
    }
    switch (op.form) {
      case 'expression': {
        if ((p.frame ?? doc.fields.find((f) => f.id === op.output)?.frame) === 'tangent') fail('a field in a surface\'s tangent frame is not realised on the TSL engine yet (it needs the surface\'s tangent frame)')
        const texts: string[] = typeof p.expression === 'string' ? [p.expression] : p.expression
        if (!Array.isArray(texts) || texts.length === 0) fail('it has no formula (params.expression)')
        if (texts.length !== out.channels) fail(`${texts.length} formula(s) make ${out.channels} component(s)`)
        // a formula reads its manifold's coordinates and, by role, its step's input fields (every input but the positions array): a field on the expression's manifold is
        // read at each cell, a field of one cell (a reduction's output) at every cell; one channel each (the C++ engine's rule, session/src/description.cpp)
        const coordinates = new Set<string>(p.coordinates?.names ?? [])
        const bound = new Set<string>()
        for (const [role, id] of Object.entries(op.inputs)) {
          if (role === 'positions' && arrays.has(id)) continue
          if (role === 'positions') fail(`'positions' names the manifold's positions array: another name for the field '${id}'`)
          if (coordinates.has(role)) fail(`'${role}' is both a coordinate its manifold offers (${[...coordinates].join(', ')}) and an input field: name the input otherwise`)
          const read = field(role)
          if (read.channels !== 1) fail(`the field '${role}' (${id}) has ${read.channels} channels: a formula reads one number a cell`)
          if (read.rank !== 0) fail(`the field '${role}' lies on cells of rank ${read.rank}: a formula is evaluated at rank 0`)
          if (read.cells !== 1 && (read.cells !== out.cells || (read.manifold.id !== undefined && out.manifold.id !== undefined && read.manifold.id !== out.manifold.id))) {
            fail(`the field '${role}' lies on ${read.manifold.id ?? read.manifold.kind}, neither the manifold the expression is on nor one of one cell (a value broadcast to every cell)`)
          }
          bound.add(role)
        }
        const readByAFormula = new Set<string>()
        texts.forEach((t, k) => {
          let parsed
          try { parsed = parseFormula(t) } catch (e) { return fail(`formula ${k}: ${(e as Error).message}`) }
          for (const v of parsed.variables) {
            if (bound.has(v)) readByAFormula.add(v)
            else if (!coordinates.has(v)) fail(`formula ${k} reads '${v}', which is neither a coordinate its manifold offers (${[...coordinates].join(', ')}) nor an input field (${[...bound].join(', ') || 'none'})`)
          }
        })
        for (const role of bound) if (!readByAFormula.has(role)) fail(`the input field '${role}' is read by no formula`)
        if (!p.coordinates) fail('it carries no coordinates of its manifold')
        if (out.rank !== 0) fail(`a formula is evaluated at points (rank 0), not at cells of rank ${out.rank}`)
        if (p.coordinates.count !== out.cells) fail(`its coordinates are ${p.coordinates.count} points, its output has ${out.cells} cells`)
        break
      }
      case 'threshold': {
        const x = field('x')
        if (x.size !== out.size) fail('the output is not the input\'s shape')
        if ((p.low !== undefined || p.high !== undefined) === (p.codes !== undefined)) fail('states either an interval (low, high) or codes, not both nor neither')
        break
      }
      case 'add': case 'multiply': case 'maximum': {
        const x = field('x')
        if (x.size !== out.size) fail('the output is not the input\'s shape')
        const y = op.inputs.y
        if (y === undefined) { if (typeof p.c !== 'number') fail('neither y nor a constant c') }
        else if (fields.has(y)) {
          // x's shape, or a ONE-CELL field (a reduction's result) of x's channels or of one channel, broadcast over every cell (and channel) of x: the C++ engine's rule
          if (fieldBroadcastOf(fields.get(y)!, x) === undefined) fail('y is not x\'s shape (nor one cell of x\'s channels, or of one channel, to broadcast)')
        }
        else {
          const length = product(array('y').shape)
          try { if (!broadcastOf(length, x.channels, x.cells, p.over)) fail(`the array y (${length}) is neither one a channel, one a cell nor one an element`) } catch (e) { fail((e as Error).message) }
        }
        break
      }
      case 'dense': {
        const x = field('x'), values = array('values')
        if (values.shape.length !== 2) fail(`its matrix [${values.shape}] is not two-dimensional`)
        if (p.over === 'channels' || p.over === undefined) {
          if (values.shape[1] !== x.channels || values.shape[0] !== out.channels || out.cells !== x.cells) fail(`[${values.shape}] times the field's ${x.channels} channels is not the output [${out.cells} cells, ${out.channels} channels]`)
        } else {
          if (out.channels !== x.channels) fail('the TSL engine applies a matrix over the cells with one row an output cell (the channels are kept)')
          if (values.shape[0] !== out.cells || values.shape[1] !== x.cells) fail(`[${values.shape}] is not [${out.cells}, ${x.cells}] (output cells, input cells)`)
        }
        break
      }
      case 'convolution': {
        const x = field('x'), weights = array('weights')
        if (x.manifold.kind !== 'lattice' || out.manifold.kind !== 'lattice') fail('reads and writes lattices (a volume\'s voxels)')
        const whole = (key: string, least: number): number => {
          if (!Number.isInteger(p[key]) || p[key] < least) fail(`params.${key} is a whole number of at least ${least}, not ${JSON.stringify(p[key])}`)
          return p[key]
        }
        const k = whole('kernel', 1), stride = whole('stride', 1), pad = whole('pad', 0)
        for (const flag of ['transpose', 'relu']) if (typeof p[flag] !== 'boolean') fail(`params.${flag} is true or false, not ${JSON.stringify(p[flag])}`)
        const ws = weights.shape, inFirst = p.transpose as boolean
        if (ws.length !== 5 || ws[inFirst ? 0 : 1] !== x.channels || ws[2] !== k || ws[3] !== k || ws[4] !== k) {
          fail(`weights [${ws}] are not [${inFirst ? `${x.channels}, out` : `out, ${x.channels}`}, ${k}, ${k}, ${k}]`)
        }
        if (out.channels !== ws[inFirst ? 1 : 0]) fail(`its weights make ${ws[inFirst ? 1 : 0]} channels, its output has ${out.channels}`)
        const grid = x.manifold.shape!.map((n) => convolutionExtent(n, k, stride, pad, inFirst))
        if (grid.some((n) => n < 1)) fail(`the input lattice [${x.manifold.shape}] is smaller than its kernel`)
        if (grid.join() !== out.manifold.shape!.join()) fail(`makes the lattice [${grid}], its output lies on [${out.manifold.shape}]`)
        if (op.inputs.bias !== undefined && product(array('bias').shape) !== out.channels) fail(`the bias [${array('bias').shape}] is not one a channel (${out.channels})`)
        if (op.inputs.add !== undefined && field('add').size !== out.size) fail('the added field is not the output\'s shape (the voxels of its output volume, its channels)')
        break
      }
      case 'sample_at_points': {
        const x = field('x')
        if (x.manifold.kind !== 'lattice') fail('reads a lattice (a volume\'s voxels)')
        if (p.outside !== 'clamp' && p.outside !== 'zero') fail(`params.outside is 'clamp' or 'zero', not ${JSON.stringify(p.outside)}`)
        if (out.channels !== x.channels) fail(`its output has ${out.channels} channels, the volume ${x.channels}`)
        if (out.manifold.kind === 'lattice') {   // the patch read: every voxel of the output lattice at the voxel the affine map gives
          if (op.inputs.points !== undefined) fail('a read onto a lattice\'s voxels takes params.affine, not a points field')
          if (!Array.isArray(p.affine) || p.affine.length !== 16 || p.affine.some((v: unknown) => typeof v !== 'number' || !Number.isFinite(v))) fail('params.affine is the 16 numbers of a 4 x 4 map (row-major) from a voxel of the output lattice to a voxel of the volume')
          if (p.affine[12] !== 0 || p.affine[13] !== 0 || p.affine[14] !== 0 || p.affine[15] !== 1) fail('params.affine\'s last row is 0 0 0 1 (an affine map)')
        } else {
          if (out.manifold.kind !== 'points' && out.manifold.kind !== 'surface') fail(`reads at the points of a points manifold or a surface, or at the voxels of a lattice, not at a ${out.manifold.kind}`)
          if (!['mm', 'voxel', 'normalised'].includes(p.coordinates)) fail(`params.coordinates is 'mm', 'voxel' or 'normalised', not ${JSON.stringify(p.coordinates)}`)
          if (p.coordinates === 'mm') {
            const m = p.voxel_to_mm as number[] | number[][] | undefined
            if (!Array.isArray(m) || m.flat().length !== 16) fail('it reads in millimetres and states no 4 x 4 voxel-to-mm transform of its volume')
          }
          if (op.inputs.points !== undefined) {
            const q = field('points')
            if (q.channels !== 3 || q.cells !== out.cells) fail(`the points field holds three coordinates a point (${q.cells} points, ${q.channels} channels), the output has ${out.cells} points`)
          } else {
            if (p.coordinates !== 'mm') fail(`the positions of its output manifold are in millimetres: params.coordinates is 'mm', not ${JSON.stringify(p.coordinates)}`)
            const positions = op.inputs.positions === undefined ? fail('it states neither a points field nor the positions of its output manifold') : array('positions')
            if (positions.shape.length !== 2 || positions.shape[1] !== 3 || positions.shape[0] !== out.cells) fail(`the positions [${positions.shape}] are not [${out.cells}, 3]`)
          }
        }
        break
      }
      case 'reduce': {
        const x = field('x')
        if (p.rule !== 'minimum' && p.rule !== 'maximum') fail(`params.rule is 'minimum' or 'maximum', not ${JSON.stringify(p.rule)}`)
        if (x.valueType === 'complex') fail('a complex field has no order: reduce its modulus or a part of it')
        if (out.cells !== 1 || out.channels !== x.channels) fail(`its result is one value a channel: its output has ${out.cells} cells and ${out.channels} channels, the field ${x.channels} channels`)
        if (x.cells < 1) fail('the field has no cell to reduce over')
        scratchElements += reduceWorkgroups(x.cells) * x.channels
        break
      }
      case 'channel_map': {
        const x = field('x'), weights = array('weights')
        if (typeof p.relu !== 'boolean') fail(`params.relu is true or false, not ${JSON.stringify(p.relu)}`)
        if (weights.shape.length !== 2 || weights.shape[1] !== x.channels) fail(`its weights [${weights.shape}] are not [out, ${x.channels}] (one column a channel of the field)`)
        if (out.channels !== weights.shape[0] || out.cells !== x.cells) fail(`[${weights.shape}] on ${x.channels} channels is not the output [${out.cells} cells, ${out.channels} channels]`)
        if (op.inputs.bias !== undefined && product(array('bias').shape) !== out.channels) fail(`the bias [${array('bias').shape}] is not one a channel (${out.channels})`)
        if (op.inputs.add !== undefined && field('add').size !== out.size) fail('the added field is not the output\'s shape (the field\'s cells, the output\'s channels)')
        break
      }
      case 'neighbour_sum': {
        const x = field('x'), table = array('table')
        if (table.dtype !== 'int32' || table.shape.length !== 2 || table.shape[0] !== x.cells) fail(`the table [${table.shape}] ${table.dtype} is not int32 [${x.cells}, K]`)
        if (x.size !== out.size) fail('the output is not the input\'s shape')
        break
      }
      case 'restriction': {
        const x = field('x')
        if (x.manifold.kind !== 'lattice') fail('reads a lattice (a volume\'s voxels)')
        const lattice = x.manifold.shape!, fixed = p.axis_position
        if (![0, 1, 2].includes(fixed)) fail(`params.axis_position is 0, 1 or 2, not ${fixed}`)
        if (!Number.isInteger(p.index) || p.index < 0 || p.index >= lattice[fixed]!) fail(`params.index ${p.index} is not a voxel of axis ${fixed} of [${lattice}]`)
        if (out.cells !== lattice.reduce((a, b, k) => (k === fixed ? a : a * b), 1) || out.channels !== x.channels) fail('its output is not the two remaining axes of the lattice')
        break
      }
    }
    made.add(op.output)
  })

  for (const id of doc.held) if (!fields.has(id)) throw new Error(`the held field '${id}' is not a field of the document`)
  const held = new Set(doc.held)
  // the inputs: fields read before any operator makes them (a held input is read back from its own buffer)
  const inputs = doc.fields.filter((f) => !made.has(f.id) && (lastRead.has(f.id) || held.has(f.id))).map((f) => f.id)

  // FUSE, so that no value is written and read again when one thread can carry it (each only when the value has one reader, is not held, and every other operand of
  // the joined operator is made before the step's place):
  //   GATHER    a neighbour sum read only by a channel_map, as its `add`: the map's thread sums the neighbours (the sparse product inside the dense one);
  //   STACK     a channel_map whose `add` is this channel_map's value, with no rectifier between: W1 x1 + W2 x2 + ... is one product over the stacked inputs;
  //   EPILOGUE  a pointwise step (add, multiply, maximum, threshold) on the value.
  // A step stops growing before it would bind more storage buffers than the device allows.
  const readers = new Map<string, number[]>(), madeAt = new Map<string, number>()
  doc.operators.forEach((op, i) => {
    madeAt.set(op.output, i)
    for (const id of Object.values(op.inputs)) if (fields.has(id)) readers.set(id, [...(readers.get(id) ?? []), i])
  })
  // a step binds one storage buffer for each distinct field or array it reads or writes (a fused-away running value has none; two distinct fields alive together
  // never share a buffer, and an output never shares one with its step's operands), plus its scratch buffer (a reduction's partial results)
  const limit = options.storageBuffers ?? DEFAULT_STORAGE_BUFFERS
  if (!Number.isInteger(limit) || limit < 1) throw new Error(`options.storageBuffers is a whole number of at least 1, not ${limit}`)
  const scratchBuffers = (op: DocumentOperator) => (op.form === 'reduce' ? 1 : 0)
  const buffersOf = (step: Omit<PlannedStep, 'storageBuffers'>) => stepOperands(step).length + scratchBuffers(step.operator)
  /** a field made before the operator at `i` (or an input, or an array): a step placed at `i` may read it */
  const madeBefore = (id: string | undefined, i: number) => id === undefined || !fields.has(id) || (madeAt.get(id) ?? -1) < i
  const steps: PlannedStep[] = [], absorbed = new Set<number>()
  doc.operators.forEach((op, i) => {
    if (absorbed.has(i)) return
    const step: PlannedStep = { operator: op, gather: null, stacked: [], epilogue: [], output: op.output, storageBuffers: 0 }
    const onlyReader = (id: string): number | undefined => { const r = readers.get(id) ?? []; return r.length === 1 && !held.has(id) ? r[0] : undefined }
    // GATHER: a neighbour sum whose value only a channel_map reads, as its `add`, is summed in that map's thread: the map is placed here, at the neighbour sum
    if (op.form === 'neighbour_sum') {
      const k = onlyReader(op.output), c = k === undefined ? undefined : doc.operators[k]!
      if (c && c.form === 'channel_map' && c.inputs.add === op.output && c.inputs.x !== op.output && Object.values(c.inputs).every((id) => id === op.output || madeBefore(id, i))) {
        const grown = { ...step, operator: c, gather: op, output: c.output }
        if (buffersOf(grown) <= limit) { Object.assign(step, grown); absorbed.add(k!) }
      }
    }
    for (;;) {
      const k = onlyReader(step.output)
      if (k === undefined) break
      const m = doc.operators[k]!
      // STACK: a channel_map adding its map of another input to this channel_map's value (no rectifier between): one product over the stacked inputs
      if (step.operator.form === 'channel_map' && step.epilogue.length === 0 && m.form === 'channel_map' && m.inputs.add === step.output && m.inputs.x !== step.output
        && !(step.stacked.at(-1) ?? step.operator).params.relu && Object.values(m.inputs).every((id) => id === step.output || madeBefore(id, i))) {
        const grown = { ...step, stacked: [...step.stacked, m], output: m.output }
        if (buffersOf(grown) > limit) break
        step.stacked = grown.stacked; step.output = grown.output; absorbed.add(k)
        continue
      }
      // EPILOGUE: a pointwise step on the value, its other operand made earlier
      if (!POINTWISE_FORMS.has(m.form)) break
      const role = m.inputs.x === step.output ? 'x' : 'y', other = role === 'x' ? m.inputs.y : m.inputs.x
      if (!madeBefore(other, i)) break
      // a one-cell value broadcast over a larger field (the running value as y) makes more elements than the step's threads do: the pointwise step runs on its own
      if (fields.get(m.output)!.size !== fields.get(step.output)!.size) break
      const grown = { ...step, epilogue: [...step.epilogue, { operator: m, role } as const], output: m.output }
      if (buffersOf(grown) > limit) break   // the fused step would bind more buffers than the device allows: the pointwise step runs on its own
      step.epilogue = grown.epilogue; step.output = grown.output; absorbed.add(k)
    }
    step.storageBuffers = buffersOf(step)
    if (step.storageBuffers > limit) {
      throw new Error(`operator '${op.id}' (${op.form}${op.name ? `, ${op.name}` : ''}): its program binds ${step.storageBuffers} storage buffers (its output, ${Object.keys(op.inputs).length} operand(s)${scratchBuffers(op) ? ', a scratch buffer' : ''}); the device allows ${limit} a program`)
    }
    steps.push(step)
  })

  // the pool: each made field takes the smallest free buffer that fits, else the largest free one grown, else a new one; a buffer goes back after the last step that reads it
  const stepLast = new Map<string, number>()
  steps.forEach((st, k) => { for (const m of [st.operator, ...(st.gather ? [st.gather] : []), ...st.stacked, ...st.epilogue.map((e) => e.operator)]) for (const id of Object.values(m.inputs)) if (fields.has(id)) stepLast.set(id, k) })
  const slots: number[] = [], occupant: (string | null)[] = [], slotOf = new Map<string, number>()
  steps.forEach((st, i) => {
    const size = fields.get(st.output)!.size
    if (!held.has(st.output)) {
      const free = occupant.flatMap((f, s) => (f === null ? [s] : []))
      const fits = free.filter((s) => slots[s]! >= size).sort((a, b) => slots[a]! - slots[b]!)
      let s = fits[0] ?? free.sort((a, b) => slots[b]! - slots[a]!)[0]
      if (s === undefined) { s = slots.length; slots.push(size) } else slots[s] = Math.max(slots[s]!, size)
      occupant[s] = st.output; slotOf.set(st.output, s)
    }
    // the output was given its buffer first, so it never aliases an input of its own step
    occupant.forEach((f, s) => { if (f !== null && (stepLast.get(f) ?? -1) <= i) occupant[s] = null })
  })

  const bytesOf = (ids: string[]) => 4 * ids.reduce((t, id) => t + fields.get(id)!.size, 0)
  const bytes: PlanBytes = {
    arrays: 4 * [...arrayKinds.keys()].reduce((t, id) => t + product(arrays.get(id)!.shape), 0),
    inputs: bytesOf(inputs.filter((id) => !held.has(id))),
    held: bytesOf(doc.held),
    pool: 4 * slots.reduce((a, b) => a + b, 0),
    scratch: 4 * scratchElements,
    peak: 0,
    unpooled: 0,
  }
  bytes.peak = bytes.arrays + bytes.inputs + bytes.held + bytes.pool
  bytes.unpooled = bytes.arrays + bytes.inputs + bytesOf(doc.fields.filter((f) => made.has(f.id)).map((f) => f.id))
  if (options.budgetBytes !== undefined && bytes.peak > options.budgetBytes) {
    throw new Error(`the composition holds ${bytes.peak} bytes at its peak on the device (arrays ${bytes.arrays}, inputs ${bytes.inputs}, held ${bytes.held}, pool ${bytes.pool}); the budget is ${options.budgetBytes}`)
  }
  return { fields, steps, slots, slotOf, inputs, held: [...doc.held], arrayKinds, arrays, bytes }
}
