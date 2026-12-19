/** synthetic described compositions for the TSL engine's tests (as the core's describe writes them) */
import type { CompositionDocument, DocumentField, DocumentOperator } from '../engine/tsl/compositionPlan'

/** one graph convolution layer as the network's import describes it (synthetic): rel maps of two inputs summed, their neighbour sum, root maps of the same inputs
 *  added to it with a bias, then the inverse degree (one a cell), the shift (one a channel) and the rectifier */
export function graphLayer(n = 10, K = 3, channels = 4, inputs: [number, number] = [3, 2]): CompositionDocument {
  const [c1, c2] = inputs
  const m = { id: 'mesh', kind: 'points', count: n, cells: [n, null, null, null] as (number | null)[] }
  const f = (id: string, channels: number): DocumentField => ({ id, name: id, manifold: m, rank: 0, channels, value_type: 'scalar' })
  const o = (id: string, form: string, inputs: Record<string, string>, output: string, params: Record<string, any> = {}): DocumentOperator =>
    ({ id, name: id, form, library: 'L-test', from: 'mesh', to: 'mesh', inputs, params, output })
  return {
    kind: 'description', version: 1,
    arrays: [{ id: 'rel1/weights', dtype: 'float32', shape: [channels, c1] }, { id: 'rel2/weights', dtype: 'float32', shape: [channels, c2] }, { id: 'root1/weights', dtype: 'float32', shape: [channels, c1] },
      { id: 'root1/bias', dtype: 'float32', shape: [channels] }, { id: 'root2/weights', dtype: 'float32', shape: [channels, c2] }, { id: 'ns/table', dtype: 'int32', shape: [n, K] },
      { id: 'deg/y', dtype: 'float32', shape: [n] }, { id: 'shift/y', dtype: 'float32', shape: [channels] }],
    fields: [f('x1', c1), f('x2', c2), ...['r1', 'r2', 'n', 'o1', 'o2', 'd', 's', 'out'].map((id) => f(id, channels))],
    operators: [
      o('rel1', 'channel_map', { x: 'x1', weights: 'rel1/weights' }, 'r1', { relu: false }),
      o('rel2', 'channel_map', { x: 'x2', weights: 'rel2/weights', add: 'r1' }, 'r2', { relu: false }),
      o('ns', 'neighbour_sum', { x: 'r2', table: 'ns/table' }, 'n'),
      o('root1', 'channel_map', { x: 'x1', weights: 'root1/weights', bias: 'root1/bias', add: 'n' }, 'o1', { relu: false }),
      o('root2', 'channel_map', { x: 'x2', weights: 'root2/weights', add: 'o1' }, 'o2', { relu: false }),
      o('deg', 'multiply', { x: 'o2', y: 'deg/y' }, 'd', { over: 'cells' }),
      o('shift', 'add', { x: 'd', y: 'shift/y' }, 's', { over: 'channels' }),
      o('relu', 'maximum', { x: 's' }, 'out', { c: 0 }),
    ],
    held: ['out'],
  }
}
