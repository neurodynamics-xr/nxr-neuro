/**
 * `axes.draw(object, options)`: THE DRAWABLE IS CHOSEN FROM ATTRIBUTES. The object is a core Manifold, Field or Selection (types only: the page hands the
 * objects in); what it is drawn as follows from its manifold's kind, the cells its values lie on (its rank), its components and its number type, never
 * from an array's length. A combination with no drawing is refused, naming it.
 *
 *   Field    on a surface   rank 0, one component   Surface coloured by the values
 *                           rank 1 or 2             the cells' own meshes (a flat colour a cell)
 *                           rank 0, three components  arrows (Quiver) at the vertices
 *            on a volume                            Volume
 *            on points                              point sprites coloured by the values
 *            on a product of points and a line      Traces (one line a point, along the line; the values in the product's layout, its first factor fastest)
 *            on a volume's slice (a product of its two lines, `slice_of`)  an image plane in mm, one flat colour a voxel (nearest, no smoothing)
 *   Selection  on a surface or points, rank 0       a mask on the manifold's drawable (a Surface drawn from it, else a new one)
 *   Manifold   a surface (a flat colour), points (sprites)
 *
 * Appearance (colour map, range, opacity, visibility) belongs to the chart: it is `DrawOptions`, never read from the object.
 *
 * A field's values are a CPU typed array, or a DeviceArray. A DeviceArray whose owner is a three storage node is read where it is, on the chart's
 * device, with no copy. Any other DeviceArray takes the SLOW PATH: its values are read back to the CPU (`prepare()` first, asynchronous; `drawAsync` does
 * it), then uploaded like a typed array.
 */
import type { Axes } from '../Axes'
import type { Drawable } from '../Drawable'
import type { Limits } from '../limits'
import type { FieldSource } from '../field/source'
import { primalRankOf } from '../cellField'
import { PointSprites } from '../PointSprites'
import { colormapRgb, rampSample } from '../colormap-node'
import type { Surface } from '../Surface'
import type { VolumeStyle } from '../Volume'
import type { GridPlacement } from '../placement/gridPlacement'
import type { PlanePlacement } from '../placement/planePlacement'
import type { LinePlacement } from '../placement/linePlacement'
import type { MeshPlacement } from '../placement/meshPlacement'
import type { PointsPlacement } from '../placement/pointsPlacement'
import type { DeviceArray, Field, Manifold, NxrArray, Selection } from './core'
import { arrayOf, arrayReadBefore, readArrays, attribute, cellsOf, edgesOf, elementOf, facesOf, kindOf, manifoldIdOf, placementOf, positionsOf, toFloat32, type ProductPlacement } from './fromManifold'

/** How a drawing looks: the chart's own options. */
export interface DrawOptions {
  /** the manifold a Field or Selection lies on, when the object does not carry it (refused when its id is not the object's `manifold_id`) */
  on?: Manifold
  /** a product's factor manifolds, in order (the product itself holds only their ids) */
  factors?: readonly Manifold[]
  /** a colour map of the atlas, by name (default: the axes') */
  colormap?: string
  /** the range the colour map spans (default: the values' own range, from a CPU array) */
  clim?: Limits
  opacity?: number
  /** a field on a volume: how it is drawn (density, mip, iso, slices; the Volume's default when absent) and, for slices, where the three planes cross */
  style?: VolumeStyle
  slices?: readonly [number, number, number]
  /** a solid colour: a Manifold alone, a Selection's mask */
  color?: string
  visible?: boolean
}

type Held = NxrArray | DeviceArray

const isDevice = (a: unknown): a is DeviceArray => !!a && typeof (a as DeviceArray).read === 'function' && 'owner' in (a as object)
const isStorageNode = (o: unknown): boolean => !!o && (o as { isStorageBufferNode?: boolean }).isStorageBufferNode === true

const classOf = (o: unknown): 'manifold' | 'field' | 'selection' | 'operator' | 'unknown' => {
  const c = String((o as { class_name?: string }).class_name ?? '').toLowerCase()
  if (c === 'manifold' || c === 'field' || c === 'selection' || c === 'operator') return c
  const x = o as Record<string, unknown>
  if (typeof x.cells === 'function') return 'manifold'
  return 'unknown'
}

/** a field's or selection's manifold: the one handed beside it, else the one the object itself holds; refused when its id disagrees with the object's */
function manifoldOf(object: Field | Selection, options: DrawOptions): Manifold {
  let on = options.on
  if (!on) {
    const parts = (object as { parts?: unknown }).parts as Manifold | undefined
    if (parts && typeof parts.cells === 'function' && attribute(parts, 'kind') !== 'members') on = parts
  }
  if (!on) throw new Error(`axes.draw: ${object.name} does not carry its manifold; pass it: axes.draw(object, { on: manifold })`)
  const stated = manifoldIdOf(object)
  if (stated && stated !== on.id) throw new Error(`axes.draw: ${object.name} lies on manifold ${stated}, not on ${on.name} (${on.id})`)
  return on
}

/** the values of a field as the chart can use them: a CPU float32 array, or a storage node read where it is */
function valuesOf(field: Field): { source: FieldSource; array: Float32Array | null; length: number } {
  // values held in a storage node of the chart's device: read where they are, from the source's description (`values` itself would read them back)
  const where = typeof field.array_source === 'function' && !arrayReadBefore(field, 'values') ? (field.array_source('values') as { in_memory?: boolean; owner?: unknown; shape: number[] }) : null
  if (where && where.in_memory === false && isStorageNode(where.owner)) return { source: where.owner as FieldSource, array: null, length: where.shape.reduce((a, b) => a * b, 1) }
  const held: Held = (arrayReadBefore(field, 'values') ?? field.values) as Held
  if (isDevice(held)) {
    const length = held.shape.reduce((a, b) => a * b, 1)
    if (isStorageNode(held.owner)) return { source: held.owner as FieldSource, array: null, length }
    // THE SLOW PATH: a device array the chart does not share is read back to RAM (`prepare()` first), then uploaded as a typed array
    let bytes: Uint8Array
    try { bytes = held.read(held.shape.map(() => 0), held.shape) }
    catch { throw new Error(`axes.draw: ${field.name} is held in a device buffer the chart does not share; await its prepare() first (drawAsync does), then draw`) }
    const exact = bytes.slice().buffer
    const values = held.dtype === 'float64' ? toFloat32(new Float64Array(exact)) : held.dtype === 'float32' ? new Float32Array(exact) : null
    if (!values) throw new Error(`axes.draw: ${field.name} holds ${held.dtype}; a device array is drawn as float32 or float64`)
    return { source: values, array: values, length }
  }
  const array = toFloat32(held as unknown as ArrayLike<number | bigint>)
  return { source: array, array, length: array.length }
}

/** the range of the finite values, widened when they are all equal */
function rangeOf(a: Float32Array): Limits {
  let lo = Infinity, hi = -Infinity
  for (let i = 0; i < a.length; i++) { const v = a[i]!; if (Number.isFinite(v)) { if (v < lo) lo = v; if (v > hi) hi = v } }
  if (!(lo <= hi)) return [0, 1]
  return lo === hi ? [lo - 0.5, hi + 0.5] : [lo, hi]
}

/** per-drawable surfaces by manifold id, so that a selection finds the surface its manifold is drawn as */
const surfaces = new WeakMap<Axes, Map<string, Surface>>()

function finish<T extends Drawable>(d: T, options: DrawOptions): T {
  if (options.colormap) d.colormap = options.colormap
  if (options.visible === false) d.visible = false
  return d
}

function expect(field: Field, count: number | null, components: number, values: { length: number }, what: string): void {
  if (count != null && values.length !== count * components) {
    throw new Error(`axes.draw: ${field.name}: ${what} has ${count} cells of ${components} component(s), its values hold ${values.length}`)
  }
}

const POINT_RAMP = { stops: [{ at: 0, hex: '#440154' }, { at: 0.25, hex: '#3b528b' }, { at: 0.5, hex: '#21908d' }, { at: 0.75, hex: '#5dc863' }, { at: 1, hex: '#fde725' }] }
const SPRITE_RADIUS_PX = 5

function sprites(axes: Axes, placement: PointsPlacement, color: (i: number) => readonly [number, number, number, number], options: DrawOptions): PointSprites {
  const p = placement.values, n = placement.count
  const d = new PointSprites(axes, { capacity: n, placement })
  d.set(Array.from({ length: n }, (_, i) => ({
    position: [p[3 * i]!, p[3 * i + 1]!, p[3 * i + 2]!] as const, radius: SPRITE_RADIUS_PX, core: color(i), casing: [0.05, 0.05, 0.06, 1] as const,
  })))
  return finish(axes.addDrawable(d), options)
}

const hexRgba = (hex: string): readonly [number, number, number, number] => {
  const m = /^#?([0-9a-f]{6})$/i.exec(hex.trim())
  if (!m) throw new Error(`axes.draw: color ${hex} is a #rrggbb colour`)
  const n = parseInt(m[1]!, 16)
  return [((n >> 16) & 255) / 255, ((n >> 8) & 255) / 255, (n & 255) / 255, 1]
}

function drawField(axes: Axes, field: Field, options: DrawOptions): Drawable {
  const manifold = manifoldOf(field, options)
  const kind = kindOf(manifold)
  const cell = (attribute(field, 'cell') as string | undefined) ?? '0'
  const components = (attribute(field, 'n_components') as number | undefined) ?? 1
  const valueType = String(attribute(field, 'value_type') ?? 'scalar')
  const refuse = (): never => { throw new Error(`axes.draw: a field on a ${kind} of rank ${cell} (${valueType}, ${components} component(s)) has no drawing`) }
  if (valueType === 'complex') refuse()
  const vectors = components === 3 && (valueType === 'vector3' || valueType === 'scalar')
  elementOf(field)   // the element on the device, from the attributes (refuses a count of components the device has no element for)

  switch (kind) {
    case 'surface': {
      const rank = primalRankOf(cell)
      const placement = placementOf(manifold) as MeshPlacement
      const values = valuesOf(field)
      if (rank === 0 && vectors) {
        expect(field, cellsOf(manifold, 0), 3, values, 'the surface')
        const q = axes.quiver(values.source, placement.count, 1, { dims: 3, placement, clim: options.clim ?? (values.array ? vectorRange(values.array) : undefined) })
        return finish(q, options)
      }
      if (components !== 1) refuse()
      if (rank === 0) {
        expect(field, cellsOf(manifold, 0), 1, values, 'the surface')
        const clim = options.clim ?? (values.array ? rangeOf(values.array) : undefined)
        const s = axes.surface(placement, { scalar: values.source, clim, opacity: options.opacity, selection: {} })
        if (!surfaces.has(axes)) surfaces.set(axes, new Map())
        surfaces.get(axes)!.set(manifold.id, s)
        return finish(s, options)
      }
      if (!values.array) throw new Error(`axes.draw: ${field.name}: the cells of rank ${rank} are drawn from the CPU values; the field is held on the device`)
      expect(field, cellsOf(manifold, rank), 1, values, `rank ${rank}`)
      const edges = rank === 1 ? edgesOf(manifold) : null
      if (rank === 1 && !edges) throw new Error(`axes.draw: ${field.name}: a field on edges needs the surface's edges array; ${manifold.name} holds none`)
      const clim = options.clim ?? rangeOf(values.array)
      const s = axes.cellField(positionsOf(manifold), facesOf(manifold), String(rank), values.array, { clim, opacity: options.opacity, ...(edges ? { edges } : {}) })
      return finish(s, options)
    }
    case 'volume': {
      if (components !== 1 || primalRankOf(cell) !== 0) refuse()
      const placement = placementOf(manifold) as GridPlacement
      const values = valuesOf(field)
      const shape = attribute(manifold, 'shape') as number[]
      expect(field, shape.reduce((a, b) => a * b, 1), 1, values, 'the volume')
      const v = axes.volume(values.source, placement, { clim: options.clim ?? (values.array ? rangeOf(values.array) : undefined), ...(options.style ? { style: options.style } : {}), ...(options.slices ? { slices: options.slices } : {}) })
      return finish(v, options)
    }
    case 'points': {
      if (components !== 1 || primalRankOf(cell) !== 0) refuse()
      const placement = placementOf(manifold) as PointsPlacement
      const values = valuesOf(field)
      if (!values.array) throw new Error(`axes.draw: ${field.name}: point sprites are coloured from the CPU values; the field is held on the device`)
      expect(field, placement.count, 1, values, 'the points')
      const [lo, hi] = options.clim ?? rangeOf(values.array), a = values.array
      // coloured through the colormap the colorbar shows (the chosen one, else the axes'), as it is when drawn; the built-in ramp before the atlas has loaded
      const map = options.colormap ?? axes.colormap
      const d = sprites(axes, placement, (i) => {
        const t = (a[i]! - lo) / (hi - lo || 1)
        const [r, g, b] = colormapRgb(map, t) ?? rampSample(POINT_RAMP, t)
        return [r / 255, g / 255, b / 255, options.opacity ?? 1]
      }, options)
      d.setColorKey([lo, hi])
      return d
    }
    case 'product': {
      if (attribute(manifold, 'slice_of')) {
        if (components !== 1 || primalRankOf(cell) !== 0) refuse()
        const plane = placementOf(manifold, { factors: options.factors }) as PlanePlacement
        const values = valuesOf(field)
        expect(field, plane.count, 1, values, 'the slice')
        // depth-tested, so that three slices of one volume cross as planes do; one quad, each voxel one flat colour
        return finish(axes.image(values.source, plane, { clim: options.clim ?? (values.array ? rangeOf(values.array) : undefined), timepoint: 0, depthTest: true }), options)
      }
      const placement = placementOf(manifold, { factors: options.factors }) as ProductPlacement
      const [first, second] = options.factors ?? []
      if (!first || !second || options.factors!.length !== 2 || kindOf(first) !== 'points' || kindOf(second) !== 'line' || components !== 1) {
        throw new Error(`axes.draw: a field on a product of ${(options.factors ?? []).map(kindOf).join(' and ') || 'unstated factors'} of rank ${cell} has no drawing (a product of points and a line is drawn as traces)`)
      }
      const [channels, samples] = [cellsOf(first, 0)!, cellsOf(second, 0)!]
      const values = valuesOf(field)
      expect(field, channels * samples, 1, values, 'the product')
      const t = axes.traces(values.source, channels, samples, { placement: placement.factors[1] as LinePlacement, order: 'sample-major', yExtent: options.clim ?? (values.array ? rangeOf(values.array) : undefined) })
      return finish(t, options)
    }
    default:
      return refuse()
  }
}

function vectorRange(v: Float32Array): Limits {
  let hi = 0
  for (let i = 0; i + 2 < v.length; i += 3) hi = Math.max(hi, Math.hypot(v[i]!, v[i + 1]!, v[i + 2]!))
  return [0, hi || 1]
}

function drawSelection(axes: Axes, selection: Selection, options: DrawOptions): Drawable {
  const manifold = manifoldOf(selection, options)
  const kind = kindOf(manifold)
  const rank = (attribute(selection, 'rank') as number | undefined) ?? 0
  if (rank !== 0 || (kind !== 'surface' && kind !== 'points')) {
    throw new Error(`axes.draw: a selection of cells of rank ${rank} on a ${kind} has no drawing`)
  }
  const names = selection.array_names()
  const array = ['cells', 'indices', 'members'].find((n) => names.includes(n)) ?? names[0]
  if (!array) throw new Error(`axes.draw: selection ${selection.name} holds no array of cells`)
  const members = arrayOf(selection, array) as unknown as ArrayLike<number | bigint>
  const count = cellsOf(manifold, 0)
  if (count == null) throw new Error(`axes.draw: ${manifold.name} states no count of vertices`)
  const mask = new Float32Array(count)
  for (let i = 0; i < members.length; i++) {
    const c = Number(members[i])
    if (!(c >= 0 && c < count)) throw new Error(`axes.draw: selection ${selection.name} names cell ${c}, the manifold has ${count}`)
    mask[c] = 1
  }
  if (kind === 'points') {
    const placement = placementOf(manifold) as PointsPlacement
    const rgba = hexRgba(options.color ?? '#e8590c')
    const p = placement.values
    const d = new PointSprites(axes, { capacity: Math.max(1, members.length), placement })
    d.set(Array.from(members, (c) => ({ position: [p[3 * Number(c)]!, p[3 * Number(c) + 1]!, p[3 * Number(c) + 2]!] as const, radius: SPRITE_RADIUS_PX + 2, core: rgba, casing: [1, 1, 1, 1] as const })))
    return finish(axes.addDrawable(d), options)
  }
  const on = surfaces.get(axes)?.get(manifold.id)
  if (on) { on.setSelection(mask); return on }
  const placement = placementOf(manifold) as MeshPlacement
  const s = axes.surface(placement, { color: '#b8b8c0', selection: { values: mask, ...(options.color ? { fillColor: options.color, fillAlpha: 0.6 } : {}) } })
  surfaces.set(axes, (surfaces.get(axes) ?? new Map()).set(manifold.id, s))
  return finish(s, options)
}

function drawManifold(axes: Axes, manifold: Manifold, options: DrawOptions): Drawable {
  const kind = kindOf(manifold)
  if (kind === 'surface') {
    const s = axes.surface(placementOf(manifold) as MeshPlacement, { color: options.color ?? '#b8b8c0', opacity: options.opacity, selection: {} })
    if (!surfaces.has(axes)) surfaces.set(axes, new Map())
    surfaces.get(axes)!.set(manifold.id, s)
    return finish(s, options)
  }
  if (kind === 'points') {
    const rgba = hexRgba(options.color ?? '#3b6ea5')
    return sprites(axes, placementOf(manifold) as PointsPlacement, () => rgba, options)
  }
  throw new Error(`axes.draw: a manifold of kind ${kind} alone has no drawing`)
}

/** the drawable for `object`; see the module's table */
export function draw(axes: Axes, object: Manifold | Field | Selection, options: DrawOptions = {}): Drawable {
  switch (classOf(object)) {
    case 'field': return drawField(axes, object as Field, options)
    case 'selection': return drawSelection(axes, object as Selection, options)
    case 'manifold': return drawManifold(axes, object as Manifold, options)
    case 'operator': throw new Error('axes.draw: an operator has no drawing; apply it to a field and draw the result')
    default: throw new Error('axes.draw: draws a core Manifold, Field or Selection')
  }
}

/** `draw`, after the arrays it needs are read: through the face's `array_io` where the face reads a folder asynchronously (a stored object in the
 *  browser module), and a field held in a device buffer the chart does not share read back (the slow path) */
export async function drawAsync(axes: Axes, object: Manifold | Field | Selection, options: DrawOptions = {}): Promise<Drawable> {
  const geometry = ['positions', 'faces', 'edges']
  const kind = classOf(object)
  if (kind === 'manifold') await readArrays(object, geometry)
  else if (kind === 'field' || kind === 'selection') {
    await readArrays(object, (object as Manifold).array_names())
    if (options.on) await readArrays(options.on, geometry)
  }
  if (kind === 'field') {
    const held: Held = (arrayReadBefore(object as Field, 'values') ?? (object as Field).values) as Held
    if (isDevice(held) && !isStorageNode(held.owner)) await held.prepare()
  }
  return draw(axes, object, options)
}
