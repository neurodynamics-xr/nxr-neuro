/* A RECORDING drawn from ONE CHUNK of its array: [channels × chunk samples], channel-major, the array's own layout, as the session serves it (a chunk of
   the time axis, every channel). Two drawings read it, with no copy of the chunk for the lanes:
     lanes        the rows picked (a row map over the chunk's buffer), one amplitude scale, each lane labelled with its channel's name; x absolute time
     onSurface    the chunk re-laid time-major for a surface whose vertices are channels ([samples × vertices], vertex v reading row rowOfVertex[v]): a
                  surface reads slice `sample - first` (setTimepoint), so the playhead colours it with a uniform write
   Ported from the notebook's recording view (nxr-hosts jupyter/page/src/recordingView.ts: drawSeries' lanes, toTimeMajor); the chunk, the window and
   the playhead are the caller's (a session's clock and its served chunk). */
import { rowIndexBuffer } from '../Traces'

export interface RecordingChunk {
  data: Float32Array      // [channels × samples], channel-major
  channels: number
  samples: number
  first: number           // the chunk's first sample in the recording
}

/** the amplitude that scales the lanes and the colours: the 99th percentile of |value| over the rows given */
export function chunkAmplitude(chunk: RecordingChunk, rows: ArrayLike<number>): number {
  const n = chunk.samples, stride = Math.max(1, Math.floor((rows.length * n) / 200_000))   // a sample of at most ~200k values
  const seen: number[] = []
  for (let k = 0; k < rows.length; k++) for (let t = 0; t < n; t += stride) seen.push(Math.abs(chunk.data[rows[k] * n + t]))
  seen.sort((a, b) => a - b)
  return seen[Math.min(seen.length - 1, Math.floor(0.99 * seen.length))] || 1
}

/** the lanes: `rows` of the chunk (the first on top), window [from, to) in absolute samples inside the chunk, labelled with `names[row]` */
export function recordingLanes(axes: any, chunk: RecordingChunk, opts: { rows: number[]; names: string[]; rate: number; window: [number, number]; amplitude: number; color?: string }) {
  const { rows, names, rate, amplitude } = opts
  const from = Math.max(chunk.first, opts.window[0]), to = Math.min(chunk.first + chunk.samples, opts.window[1])
  const spacing = 2.2 * amplitude, lanes = [...rows].reverse()          // the first row is the top lane
  const line = axes.traces(chunk.data, lanes.length, to - from, {
    channelSpacing: spacing, gain: 1, totalSamples: chunk.samples, sampleDt: 1 / rate, scroll: from - chunk.first, sampleOffset: chunk.first,
    rowMap: rowIndexBuffer(lanes), timepoint: 0, color: opts.color ?? '#333333',
  })
  axes.ylim = [-spacing, spacing * lanes.length]
  axes.yAxis.tickValuesOverride = lanes.map((_: number, k: number) => k * spacing)
  axes.yAxis.tickFormat = (v: number) => names[lanes[Math.round(v / spacing)]] ?? ''
  axes.yAxis.label = ''
  axes.xAxis.label = 'time (s)'
  axes.xlim = [from / rate, to / rate]
  return line
}

/** the chunk time-major for a surface whose vertex v is the chunk's row rowOfVertex[v]: [samples × vertices] */
export function onSurface(chunk: RecordingChunk, rowOfVertex: ArrayLike<number>): Float32Array {
  const V = rowOfVertex.length, n = chunk.samples, out = new Float32Array(n * V)
  for (let v = 0; v < V; v++) {
    const row = rowOfVertex[v] * n
    for (let t = 0; t < n; t++) out[t * V + v] = chunk.data[row + t]
  }
  return out
}
