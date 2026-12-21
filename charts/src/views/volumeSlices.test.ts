// @vitest-environment node
/**
 * VolumeSlices.open reads the volume field's values through the object's async `array_io` when it has one, as the other views do: an object opened from a
 * granted or HTTP folder is not `stored` and refuses the synchronous `array`. The engine, the crosshair lines and the slices are stubs; only the read is tested.
 */
import { describe, it, expect, vi } from 'vitest'
import { fakeField, fakeVolume } from '../testing/fakeCore'

vi.mock('../colormap-node', () => ({ colormapRowOrNull: () => null, createColormapSampler: () => ({ sample: () => ({ xyz: {} }) }), rampSample: () => [0, 0, 0] }))
vi.mock('../engine/tsl/compositionObjects', () => ({
  fieldOnDevice: () => ({ id: 'on-device' }),
  runOnDevice: () => ({ fields: { slice: {} }, engine: { dispose: () => {} } }),
}))
vi.mock('../PathLines', () => ({ PathLines: class { set(): void {} } }))
const { VolumeSlices } = await import('./volumeSlices')

const A = [[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]]
const axes = () => ({ upAxis: 'z', box: true, orbit: null, addDrawable: (d: unknown) => d, removeDrawable: () => {}, draw: () => ({}) }) as never

function nxrAndSession() {
  const made: Record<string, unknown> = {}
  const nxr = {
    Manifold: { volume: (shape: number[]) => ({ id: 'lattice', properties: () => ({ shape, voxel_to_mm: A }) }) },
    Field: { made: (_on: unknown, values: Float32Array) => { made.values = values; return { id: 'made' } } },
  }
  const session = {
    put_made: () => {},
    slice: () => ({ arguments: { made: { first_line: 'l1', second_line: 'l2', manifold: 'm', operator: 'op' } } }),
    object: (id: string) => ({ id }),
  }
  return { nxr, session, made }
}

describe('VolumeSlices.open', () => {
  it('reads the values of an object that is not stored through array_io, never the synchronous array', async () => {
    const volume = fakeVolume([2, 2, 2], A)
    const data = Float32Array.from([1, 2, 3, 4, 5, 6, 7, 8])
    const field = Object.assign(fakeField(volume, data), {
      stored: false,
      array: () => { throw new Error('the synchronous array is refused: this object reads its folder asynchronously') },
      array_io: vi.fn(async () => data),
    })
    const { nxr, session, made } = nxrAndSession()
    await VolumeSlices.open(nxr as never, {} as never, session, volume, field as never, [axes(), axes(), axes()], null)
    expect(field.array_io).toHaveBeenCalledWith('values')
    expect(Array.from(made.values as Float32Array)).toEqual(Array.from(data))
  })

  it('reads an in-memory object through its synchronous array', async () => {
    const volume = fakeVolume([2, 2, 2], A)
    const data = Float32Array.from([8, 7, 6, 5, 4, 3, 2, 1])
    const { nxr, session, made } = nxrAndSession()
    await VolumeSlices.open(nxr as never, {} as never, session, volume, fakeField(volume, data), [axes(), axes(), axes()], null)
    expect(Array.from(made.values as Float32Array)).toEqual(Array.from(data))
  })
})
