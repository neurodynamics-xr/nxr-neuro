// @ts-ignore — three/tsl runtime types are looser than the build-time export
import { float, vec3 } from 'three/tsl'
import type { Bounds } from '../limits'
import type { ParametricDomain } from './Domain'

/* eslint-disable @typescript-eslint/no-explicit-any */

/** A LINE: `count` samples at `origin + index × spacing` along one coordinate (time, frequency, eigenvalue), in `unit`. */
export interface LineDomain extends ParametricDomain {
  readonly origin: number
  readonly spacing: number
  readonly unit: string
  /** what the line is along: its dimension's name (`time` gets the clock's cursor) */
  readonly dimension: string
  /** the coordinate of the last sample */
  readonly end: number
}

export interface LineSpec { count: number; origin: number; spacing: number; unit: string; dimension: string }

/**
 * The domain of a line: its samples' coordinates are computed (origin + index × spacing), nothing is stored, as for a lattice. A field on a
 * line is a series along it; `Line` takes its x axis from this domain, so a series needs no axis of its own and no wrapper.
 */
export function lineDomain(spec: LineSpec): LineDomain {
  const { count, origin, spacing, unit, dimension } = spec
  if (!Number.isInteger(count) || count < 1) throw new Error(`lineDomain: count is a positive integer, got ${count}`)
  if (!Number.isFinite(origin) || !Number.isFinite(spacing) || spacing === 0) throw new Error(`lineDomain: origin and a non-zero spacing, got ${origin}, ${spacing}`)
  const end = origin + (count - 1) * spacing
  const bounds: Bounds = { xlim: [Math.min(origin, end), Math.max(origin, end)], ylim: [0, 0], zlim: [0, 0] }
  return {
    count, origin, spacing, unit, dimension, end,
    affine: true,
    bounds: () => bounds,
    positionAt: (index: unknown) => vec3(float(index as any).mul(float(spacing)).add(float(origin)), float(0), float(0)),
    positionAtUV: (u: unknown, v: unknown) => vec3(float(u as any).mul(float(end - origin)).add(float(origin)), float(v as any), float(0)),
  }
}
