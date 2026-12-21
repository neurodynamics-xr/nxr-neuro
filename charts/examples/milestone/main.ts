/** The page: the core's browser face, the charts, A drawn at once, B when a dataset folder is chosen (File System Access) */
import { ChartSession, attachOrbit, loadColormapLibrary } from '../../src/index'
import { drawAnalytic, drawFromDataset, layout } from './milestone'

declare const __NXR_NEURO__: string
const say = (text: string) => { document.getElementById('say')!.textContent = text }

const { nxrSession } = await import(/* @vite-ignore */ new URL(__NXR_NEURO__ + '/web.mjs', location.origin).href)
const nxr = await nxrSession()
const chart = new ChartSession({ backgroundColor: 0xffffff }); await chart.init()
await loadColormapLibrary('default', '/colormaps/default')
const panels = [...document.getElementById('stage')!.children] as HTMLElement[]
const { axes } = await layout(chart, panels)
const [sphereAxes, volumeAxes, datasetAxes, datasetVolumeAxes, datasetSlicesAxes] = axes
axes.forEach((a, k) => attachOrbit(a, panels[k]!))
chart.start()
const drawn = drawAnalytic(nxr, chart.renderer, sphereAxes!, volumeAxes!)
say(drawn.map((d) => d.what).join('; '))
document.getElementById('open')!.onclick = async () => {
  const folder = await (window as any).showDirectoryPicker()
  const b = await drawFromDataset(nxr, chart.renderer, folder, datasetAxes!, datasetVolumeAxes!, datasetSlicesAxes!)
  say([...drawn, ...b].map((d) => d.what).join('; '))
}
