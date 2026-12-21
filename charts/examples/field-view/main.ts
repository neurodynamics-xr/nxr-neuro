/** The page: the export's scene drawn in one 3-D axes under a key band and a caption, a panel to switch each layer on and off */
import { ChartSession, attachOrbit, loadColormapLibrary, createFigure } from '../../src/index'
import { CAPTION, FieldView, KEY_CSS, LABELS, LAYERS, TISSUES, VIEWS, keyBand, loadScene, type Layer } from './fieldView'

declare const __FIELD_VIEW_EXPORT__: string
const stage = document.getElementById('stage')!, panel = document.getElementById('panel')!, keys = document.getElementById('keys')!
document.getElementById('caption')!.textContent = CAPTION
const style = document.createElement('style'); style.textContent = KEY_CSS; document.head.appendChild(style)
const chart = new ChartSession({ backgroundColor: 0xffffff }); await chart.init()
await loadColormapLibrary('default', '/colormaps/default')
const figure = await createFigure({ container: stage, session: chart, backgroundColor: 0xffffff })
const axes = figure.axes({ projection: '3d', upAxis: 'z' })
attachOrbit(axes, stage)
const { scene, bytes } = await loadScene(__FIELD_VIEW_EXPORT__)
const view = new FieldView(axes, scene, bytes)
view.onChange = () => keyBand(view, keys)
panel.innerHTML = `<h3>Source</h3><div id="presets"></div><p><button id="look">Look at the source</button> <button id="reset">Reset view</button></p>
  <h3>Views</h3><div id="views"></div><h3>The field</h3><div id="field"></div><h3>The sensors</h3><div id="sensors"></div><h3>The tissues (outlines, for context)</h3><div id="tissues"></div>`
;(panel.querySelector('#look') as HTMLElement).onclick = () => view.lookAtSource()
;(panel.querySelector('#reset') as HTMLElement).onclick = () => axes.resetView()
const views = panel.querySelector('#views')!
for (const name of Object.keys(VIEWS)) {
  const button = document.createElement('button'); button.textContent = name; button.style.margin = '2px'
  button.onclick = () => { view.showView(name); for (const input of panel.querySelectorAll<HTMLInputElement>('input[data-layer]')) input.checked = view.isShown(input.dataset.layer as Layer) }
  views.appendChild(button)
}
const presets = panel.querySelector('#presets')!
scene.presets.forEach((p, k) => {
  const label = document.createElement('label'); label.innerHTML = `<input type="radio" name="preset" ${k === 0 ? 'checked' : ''}> ${p.name}`
  label.querySelector('input')!.onchange = () => { view.draw(k); view.lookAtSource() }; presets.appendChild(label)
})
const group = (layer: Layer) => (TISSUES.includes(layer) ? '#tissues' : layer === 'eeg' || layer === 'meg' ? '#sensors' : '#field')
for (const layer of LAYERS) {
  const row = document.createElement('label')
  row.innerHTML = `<input type="checkbox" data-layer="${layer}" ${view.isShown(layer) ? 'checked' : ''}> ${LABELS[layer].label} <small>${LABELS[layer].detail}</small>`
  row.querySelector('input')!.onchange = (e) => view.setShown(layer, (e.target as HTMLInputElement).checked)
  panel.querySelector(group(layer))!.appendChild(row)
}
view.draw(0)
view.lookAtSource()
chart.start()
;(window as any).fieldView = { view, axes, scene }
