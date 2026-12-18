/**
 * THE APP: the objects of an opened container (a package of the dataset) as a tree, by class and kind with an icon from their attributes (from their rows; no array is read to list them); clicking one opens its view, chosen by the association table
 * from its attributes (`viewTable.ts`); "open with" offers the other views that accept it. Every view is a window that closes; all share one chart session
 * (its clock and renderer) and the native session (`serve.py`, started by the launcher), which runs the heavy steps.
 */
import { ChartSession, loadColormapLibrary } from '../../src/index'
import { NativeSession, type Described, type ContainerObjects } from './nativeSession'
import { iconOf, glyphOf } from './icons'
import { WindowArea } from './windows'
import { viewsFor, type AppContext } from './viewTable'

declare const __NXR_NEURO__: string
const $ = <T extends HTMLElement>(id: string) => document.getElementById(id) as T
const say = (text: string) => { $('say').textContent = text }

const moduleUrl = new URL(__NXR_NEURO__ + '/web.mjs', location.origin).href
const nxr = await (await import(/* @vite-ignore */ moduleUrl)).nxrSession()
const chart = new ChartSession({ backgroundColor: 0xffffff }); await chart.init()
await loadColormapLibrary('default', '/colormaps/default')

const native = new NativeSession()
const state = await native.state().catch(() => null)
if (!state) { say('no native session answers: start the app with its launcher (README)'); throw new Error('no native session') }
$('native-state').textContent = `data: ${state.data}${state.package ? `; model package ${state.package.name}@${state.package.version}` : ''}`
$('container').innerHTML = state.containers.map((s) => `<option>${s}</option>`).join('')

const area = new WindowArea($('area'))
let context: AppContext

async function open(object: Described, row = viewsFor(object, context)[0]) {
  if (!row) return
  say(`opening ${object.name}: ${row.view}`)
  try { await row.open(object, context); say(`${object.name}: ${row.view}`) } catch (e) { console.error(e); say(String(e)) }
}

function tree(objects: ContainerObjects) {
  // manifolds by kind (their icon's glyph, from attributes), then fields, operators (functions applied, not data) and selections
  const kinds = new Map<string, Described[]>()
  for (const m of objects.manifolds) { const g = glyphOf(m, objects.manifolds); kinds.set(g, [...(kinds.get(g) ?? []), m]) }
  const groups: [string, Described[]][] = [...[...kinds].sort(([a], [b]) => a.localeCompare(b)).map(([g, list]) => [`manifolds: ${g}`, list] as [string, Described[]]),
    ['fields', objects.fields], ['operators', objects.operators], ['selections', objects.selections ?? []]]
  const root = $('tree'); root.innerHTML = ''
  for (const [name, list] of groups) {
    const group = document.createElement('details'); group.open = false
    group.innerHTML = `<summary>${list[0] ? iconOf(list[0], objects.manifolds) : ''} ${name} (${list.length})</summary>`
    for (const object of [...list].sort((a, b) => a.name.localeCompare(b.name))) {
      const views = viewsFor(object, context)
      const item = document.createElement('div'); item.className = 'item'
      item.insertAdjacentHTML('beforeend', iconOf(object, objects.manifolds))
      const link = document.createElement('a'); link.textContent = object.name
      const kind = object.properties.kind ?? object.properties.value_type ?? ''
      link.title = `${object.class}${kind ? ', ' + kind : ''}${views.length ? `; opens in: ${views[0]!.view}` : '; no view accepts it yet'}`
      if (views.length) link.onclick = () => open(object, views[0])
      else link.className = 'none'
      item.appendChild(link)
      if (views.length > 1) {   // open with: the other views that accept it
        const other = document.createElement('select'); other.title = 'open with'
        other.innerHTML = '<option value="">open with</option>' + views.map((v, k) => `<option value="${k}">${v.view} (${v.tool})</option>`).join('')
        other.onchange = () => { const k = other.value; other.value = ''; if (k) open(object, views[Number(k)]) }
        item.appendChild(other)
      }
      group.appendChild(item)
    }
    root.appendChild(group)
  }
}

async function load(container: string) {
  say(`listing ${container}`)
  area.closeAll()
  const objects = await native.objects(container)
  context = { nxr, chart, native, container, objects, area, moduleUrl, statedUnit: () => $<HTMLSelectElement>('unit').value, say }
  tree(objects)
  say(`${container}: click an object to open it`)
}
$('container').onchange = () => load($<HTMLSelectElement>('container').value)
await load($<HTMLSelectElement>('container').value)

// THE SHARED CLOCK: one cursor and rate for every view that has time
$('play').onclick = () => { if (chart.clock.playing) chart.clock.pause(); else chart.clock.play() }
$('rate').onchange = () => { const s = (globalThis as any).spacetime; if (s) s.setRate(Number($<HTMLInputElement>('rate').value)) }
setInterval(() => {
  const s = (globalThis as any).spacetime
  if (s) { const c = s.cursor(); $('cursor').textContent = `t = ${(c.seconds * 1000).toFixed(1)} ms (sample ${c.sample}); rate ${s.options.rate} s/s` }
}, 100)
;(window as any).nxrApp = { get context() { return context }, open, area, viewsFor: (o: Described) => viewsFor(o, context).map((r) => r.view) }   // a check drives the app through it
