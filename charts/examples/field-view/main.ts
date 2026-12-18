/** The page: the export's scene drawn in one 3-D axes, a panel to switch each layer on and off, a key of the forms */
import { ChartSession, attachOrbit, loadColormapLibrary, createFigure } from '../../src/index'
import { FieldView, FORMS, LAYERS, loadScene, type Layer } from './fieldView'

declare const __FIELD_VIEW_EXPORT__: string
const stage = document.getElementById('stage')!, panel = document.getElementById('panel')!
const chart = new ChartSession({ backgroundColor: 0xffffff }); await chart.init()
await loadColormapLibrary('default', '/colormaps/default')
const figure = await createFigure({ container: stage, session: chart, backgroundColor: 0xffffff })
const axes = figure.axes({ projection: '3d', upAxis: 'z' })
attachOrbit(axes, stage)
const { scene, bytes } = await loadScene(__FIELD_VIEW_EXPORT__)
const view = new FieldView(axes, scene, bytes)
const draw = (k: number) => { view.draw(k); legend() }
panel.innerHTML = `<h3>Source</h3><div id="presets"></div><p><button id="across">Look across the slice</button> <button id="reset">Reset view</button></p><h3>Layers</h3><div id="layers"></div><h3>Colours</h3><div id="legend"></div>`
(panel.querySelector('#across') as HTMLElement).onclick = () => view.lookAcrossSlice()
;(panel.querySelector('#reset') as HTMLElement).onclick = () => axes.resetView()
const presets = panel.querySelector('#presets')!
scene.presets.forEach((p, k) => {
  const label = document.createElement('label'); label.innerHTML = `<input type="radio" name="preset" ${k === 0 ? 'checked' : ''}> ${p.name}`
  label.querySelector('input')!.onchange = () => draw(k); presets.appendChild(label)
})
const layers = panel.querySelector('#layers')!
for (const layer of LAYERS) {
  const row = document.createElement('label'); row.title = `${FORMS[layer].form}, ${FORMS[layer].unit}`
  row.innerHTML = `<input type="checkbox" ${view.isShown(layer) ? 'checked' : ''}> ${FORMS[layer].label} <small>${FORMS[layer].form}</small>`
  row.querySelector('input')!.onchange = (e) => view.setShown(layer as Layer, (e.target as HTMLInputElement).checked)
  layers.appendChild(row)
}
function legend() {
  const r = view.ranges, fmt = (v: number) => (Math.abs(v) >= 1000 || (v !== 0 && Math.abs(v) < 0.01) ? v.toExponential(1) : v.toFixed(2))
  panel.querySelector('#legend')!.innerHTML = Object.entries({ potential: 'potential (turbo, symmetric)', eeg: 'electrode reading', meg: 'channel flux',
    E: 'E arrows: longest', J: 'J arrows: longest', B: 'B arrows: longest', 'J lines': 'J lines (turbo, log)', 'B lines': 'B lines (turbo, log)' })
    .filter(([k]) => r[k]).map(([k, t]) => `<div>${t}: ${fmt(r[k]!.low)} to ${fmt(r[k]!.high)} ${r[k]!.unit}</div>`).join('')
}
draw(0)
chart.start()
;(window as any).fieldView = { view, axes, scene }
