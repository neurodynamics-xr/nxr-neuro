// @ts-ignore — three/tsl runtime types are looser than the build-time export
import { float, int, vec3 } from 'three/tsl'
import type { Bounds } from '../limits'
import type { ParametricPlacement } from './Placement'

/* eslint-disable @typescript-eslint/no-explicit-any */

/** A flat lattice of cells placed in space: the cells of a volume's slice, each as many millimetres from the next as the volume's voxel step. */
export interface PlanePlacement extends ParametricPlacement {
  /** Cells along the columns and along the rows: `[columns, rows]`, columns fastest (the order a slice's values are stored in). */
  readonly shape: readonly [number, number]
  /** The plane's corner (the outer corner of the first cell), the step from one column to the next and from one row to the next, each [x, y, z]. */
  readonly corner: readonly [number, number, number]
  readonly columnStep: readonly [number, number, number]
  readonly rowStep: readonly [number, number, number]
}

export interface PlaneSpec {
  columns: number
  rows: number
  /** where the CENTRE of the first cell is */
  origin: readonly [number, number, number]
  /** from one column's centre to the next, and from one row's to the next */
  columnStep: readonly [number, number, number]
  rowStep: readonly [number, number, number]
}

/**
 * The placement of a slice's cells: cell (column c, row r) is centred at `origin + c columnStep + r rowStep`, and the plane covers each cell's whole
 * extent, half a step beyond the centres. A parametric placement, so an `Image` draws it (one quad, nearest cell, no smoothing): its columns are the
 * slice manifold's first factor and its rows the second.
 */
export function planePlacement(spec: PlaneSpec): PlanePlacement {
  const { columns, rows, origin, columnStep, rowStep } = spec
  if (![columns, rows].every((n) => Number.isInteger(n) && n >= 1)) throw new Error(`planePlacement: counts must be positive integers, got [${columns}, ${rows}]`)
  const corner = origin.map((o, c) => o - columnStep[c]! / 2 - rowStep[c]! / 2) as unknown as [number, number, number]
  const at = (u: number, v: number) => corner.map((o, c) => o + u * columns * columnStep[c]! + v * rows * rowStep[c]!)
  const corners = [at(0, 0), at(1, 0), at(0, 1), at(1, 1)]
  const range = (c: number): [number, number] => [Math.min(...corners.map((p) => p[c]!)), Math.max(...corners.map((p) => p[c]!))]
  const bounds: Bounds = { xlim: range(0), ylim: range(1), zlim: range(2) }
  const along = (u: any, v: any, c: number): any => float(u).mul(float(columns * columnStep[c]!)).add(float(v).mul(float(rows * rowStep[c]!))).add(float(corner[c]!))
  return {
    shape: [columns, rows], corner, columnStep, rowStep, count: columns * rows, affine: true,
    bounds: () => bounds,
    positionAtUV: (u: unknown, v: unknown) => vec3(along(u, v, 0), along(u, v, 1), along(u, v, 2)),
    positionAt(index: unknown): unknown {
      const i = int(index as any)
      const column = i.mod(int(columns)).toFloat().add(float(0.5)).div(float(columns)), row = i.div(int(columns)).toFloat().add(float(0.5)).div(float(rows))
      return vec3(along(column, row, 0), along(column, row, 1), along(column, row, 2))
    },
  }
}
