/**
 * A SYNTHETIC SEGMENT: the page's input when the subject holds no readable recording on its cortex (an input, like a file read; never a result).
 * A plane wave travelling across the surface's positions: z(v, t) = exp(i (k . x_v - 2 pi f t)), with |k| = 2 pi f / speed along a stated direction.
 * The page says so wherever it is drawn.
 */
export interface SyntheticWave {
  /** Hz */
  frequency: number
  /** the positions' unit a second */
  speed: number
  /** a unit direction in the positions' frame */
  direction: [number, number, number]
  /** seconds a sample and the count */
  step: number
  samples: number
}

/** complex values [samples x vertices] (the vertex fastest), interleaved (re, im) */
export function syntheticWave(positions: ArrayLike<number>, wave: SyntheticWave): Float32Array {
  const n = positions.length / 3, k = (2 * Math.PI * wave.frequency) / wave.speed, w = 2 * Math.PI * wave.frequency
  const [dx, dy, dz] = wave.direction
  const out = new Float32Array(2 * n * wave.samples)
  for (let t = 0; t < wave.samples; t++)
    for (let v = 0; v < n; v++) {
      const phase = k * (dx * positions[3 * v]! + dy * positions[3 * v + 1]! + dz * positions[3 * v + 2]!) - w * t * wave.step
      out[2 * (t * n + v)] = Math.cos(phase)
      out[2 * (t * n + v) + 1] = Math.sin(phase)
    }
  return out
}

/** the vertex nearest a point */
export function nearestVertex(positions: ArrayLike<number>, point: [number, number, number]): number {
  let best = 0, bestDistance = Infinity
  for (let v = 0; v < positions.length / 3; v++) {
    const d = (positions[3 * v]! - point[0]) ** 2 + (positions[3 * v + 1]! - point[1]) ** 2 + (positions[3 * v + 2]! - point[2]) ** 2
    if (d < bestDistance) { bestDistance = d; best = v }
  }
  return best
}
