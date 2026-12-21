/**
 * THE TSL ENGINE AND THE CORE'S OBJECTS: what a page does to run a composition on the charts' renderer and draw its held fields.
 *
 *   `describe` writes the document; the arrays it names are the Operators' and Manifolds' own (`<object id>/<role>`), taken from the objects that hold them,
 *   and the input fields' values are theirs. The engine runs it. Each held field comes back as a core Field whose values are a DEVICE ARRAY owned by the
 *   engine's storage node, so `axes.draw(field)` reads the buffer where it is (no copy, nothing read back): `core.device(...)` with the node as owner.
 *   Reading it to the host is the asynchronous `prepare()` of the device array, which is the engine's counted `read`.
 */
import type { WebGPURenderer } from 'three/webgpu'
import type { Composition, Core, Field, Manifold, Node } from '../../objects/core'
import { DescribedComposition, putOnDevice, type CompositionValues, type DeviceValues } from './describedComposition'

/** the arrays of the objects that hold them, by the id a description names them with */
export function arraysOf(nodes: readonly Node[]): Record<string, CompositionValues> {
  const out: Record<string, CompositionValues> = {}
  for (const n of nodes) for (const role of n.array_names()) out[`${n.id}/${role}`] = n.array(role) as unknown as CompositionValues
  return out
}

/** a held field of a run as a core Field on its manifold: its values the engine's buffer (a device array owned by the storage node) */
export function heldField(core: Pick<Core, 'device' | 'Field'>, engine: DescribedComposition, id: string, manifold: Manifold): Field {
  const held = engine.held[id]
  if (!held) throw new Error(`'${id}' is not a held field of the composition`)
  const f = engine.document.fields.find((d) => d.id === id)!
  const shape = held.field.channels === 1 ? [held.field.cells] : [held.field.cells, held.field.channels]
  const values = core.device('webgpu', 'float32', shape, {
    owner: held.node, executor: 'tsl', layout: 'C',
    readback: async () => { const v = await engine.read(id); return new Uint8Array(v.buffer, v.byteOffset, v.byteLength) },
  })
  return core.Field.made(manifold, values, held.field.name, f.value_type === 'binary' ? 'scalar' : (f.value_type ?? 'scalar'))
}

export interface OnDevice { engine: DescribedComposition; fields: Record<string, Field> }

/** a field's values where a run reads them: the storage node that holds them when they are on the charts' device already (a held field of a run, a field put
 *  there by `fieldOnDevice`), else the host array */
function inputOf(field: Field): CompositionValues | DeviceValues {
  const where = typeof field.array_source === 'function' ? (field.array_source('values') as { in_memory?: boolean; owner?: unknown }) : null
  const owner = where && where.in_memory === false ? where.owner as { isStorageBufferNode?: boolean } | undefined : undefined
  if (owner?.isStorageBufferNode) return owner as DeviceValues
  return field.array('values') as unknown as CompositionValues
}

/** a host field put on the charts' device ONCE, as a field on the same manifold whose values are the device buffer: every later run that reads it binds the
 *  buffer where it is (a volume sliced again and again is uploaded once). `release()` of the core (or `free`) destroys the buffer. */
export function fieldOnDevice(core: Pick<Core, 'device' | 'Field'>, renderer: WebGPURenderer, field: Field, manifold: Manifold): Field {
  const host = field.array('values') as unknown as ArrayLike<number> & { shape?: number[] }
  const placed = putOnDevice(renderer, host)
  const shape = host.shape ?? [host.length]
  const values = core.device('webgpu', 'float32', shape, {
    owner: placed.values, executor: 'tsl', layout: 'C', free: placed.release,
    readback: async () => { const v = Float32Array.from(host); return new Uint8Array(v.buffer) },
  })
  return core.Field.made(manifold, values, field.name, String((field as unknown as { value_type?: string }).value_type ?? 'scalar'))
}

/**
 * run a composition of the core's objects on the charts' renderer and hand back its held fields as core Fields on the device.
 * `nodes`: the objects holding arrays the description names besides the steps' Operators (the Manifolds whose positions a formula reads);
 * `manifolds`: the Manifolds the held fields lie on.
 */
export function runOnDevice(core: Core, renderer: WebGPURenderer, composition: Composition, options: { nodes?: readonly Node[]; manifolds: readonly Manifold[]; budgetBytes?: number }): OnDevice {
  const described = core.operations.described(composition)   // the composed Operators' arrays come with the document: no object here holds them
  const document = described.document
  const arrays = { ...arraysOf([...composition.steps.map((s) => s.operator), ...(options.nodes ?? [])]), ...(described.arrays as unknown as Record<string, CompositionValues>) }
  const inputs: Record<string, CompositionValues | DeviceValues> = {}
  for (const f of composition.fields ?? []) inputs[f.id] = inputOf(f)
  const engine = new DescribedComposition(renderer, document as never, { arrays, inputs, budgetBytes: options.budgetBytes }).run()
  const fields: Record<string, Field> = {}
  for (const id of document.held) {
    const on = options.manifolds.find((m) => m.id === document.fields.find((f) => f.id === id)!.manifold.id)
    if (!on) throw new Error(`the held field '${id}' lies on a manifold that was not handed in`)
    fields[id] = heldField(core, engine, id, on)
  }
  return { engine, fields }
}
