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
import { RuntimeSource, RUNTIME, MAKERS, type Maker } from './runtime'

declare const __NXR_NEURO__: string
const $ = <T extends HTMLElement>(id: string) => document.getElementById(id) as T
const say = (text: string) => { $('say').textContent = text }

const moduleUrl = new URL(__NXR_NEURO__ + '/web.mjs', location.origin).href
const nxr = await (await import(/* @vite-ignore */ moduleUrl)).nxrSession()
const chart = new ChartSession({ backgroundColor: 0xffffff }); await chart.init()
await loadColormapLibrary('default', '/colormaps/default')

const native = new NativeSession()
const state = await native.state().catch(() => null)
$('native-state').textContent = state ? `data: ${state.data}${state.package ? `; model package ${state.package.name}@${state.package.version}` : ''}` : 'no native session: the runtime container only'
const runtime = new RuntimeSource(nxr)
$('container').innerHTML = [RUNTIME, ...(state?.containers ?? [])].map((s) => `<option>${s}</option>`).join('')
if (state?.containers.length) $<HTMLSelectElement>('container').value = state.containers[0]!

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

async function load(container: string, keepWindows = false) {
  say(`listing ${container}`)
  if (!keepWindows) area.closeAll()
  $<HTMLSelectElement>('container').value = container
  const source = container === RUNTIME ? runtime : native
  const objects = await source.objects(container)
  context = { nxr, chart, native: state ? native : null, source, runtime, container, objects, area, moduleUrl, statedUnit: () => $<HTMLSelectElement>('unit').value, say }
  tree(objects)
  $('make').style.display = container === RUNTIME ? '' : 'none'
  say(`${container}: ${container === RUNTIME ? 'make objects below, then ' : ''}click an object to open it`)
}
$('container').onchange = () => load($<HTMLSelectElement>('container').value).then(() => form(MAKERS[Number($<HTMLSelectElement>('maker').value)]!))

// THE MAKERS (runtime container): a form a maker, every parameter shown with its value; the made objects join the tree
function form(maker: Maker) {
  $<HTMLSelectElement>('maker').value = String(MAKERS.indexOf(maker))
  const box = $('make-form'); box.innerHTML = `<div class="note">${maker.operation}</div>`
  const objects = context.objects
  for (const p of maker.parameters) {
    const label = document.createElement('label'); label.textContent = p.label
    let input: HTMLInputElement | HTMLSelectElement
    if (p.kind === 'manifold' || p.kind === 'field' || p.kind === 'operator' || p.kind === 'choice') {
      input = document.createElement('select')
      const list = p.kind === 'choice' ? p.choices!.map((c) => [c, c]) : (p.kind === 'manifold' ? objects.manifolds : p.kind === 'field' ? objects.fields : objects.operators).map((o) => [o.id, o.name])
      input.innerHTML = list.map(([v, n]) => `<option value="${v}">${n}</option>`).join('')
      if (p.kind === 'choice') input.value = p.value
    } else { input = document.createElement('input'); input.value = p.value }
    input.dataset.key = p.key
    label.appendChild(input); box.appendChild(label)
  }
  const go = document.createElement('button'); go.textContent = `Make: ${maker.name}`
  go.onclick = () => make(maker).catch((e) => { console.error(e); say(String(e)) })
  box.appendChild(go)
}
async function make(maker: Maker, given?: Record<string, string>) {
  const values: Record<string, string> = {}
  for (const el of $('make-form').querySelectorAll<HTMLInputElement>('[data-key]')) values[el.dataset.key!] = el.value
  Object.assign(values, given ?? {})
  say(`making: ${maker.name}`)
  const made = await maker.make(values, runtime, chart)
  await load(RUNTIME, true)   // the open windows stay
  form(maker)
  say(`made ${made.map((o: any) => o.name).join(', ')}: click it in the tree`)
  return made
}
$('maker').innerHTML = MAKERS.map((m, k) => `<option value="${k}">${m.group}: ${m.name}</option>`).join('')
$('maker').onchange = () => form(MAKERS[Number($<HTMLSelectElement>('maker').value)]!)
await load($<HTMLSelectElement>('container').value)
form(MAKERS[0]!)

// THE SHARED CLOCK: one cursor and rate for every view that has time
$('play').onclick = () => { if (chart.clock.playing) chart.clock.pause(); else chart.clock.play() }
$('rate').onchange = () => { const s = (globalThis as any).spacetime; if (s) s.setRate(Number($<HTMLInputElement>('rate').value)) }
setInterval(() => {
  const s = (globalThis as any).spacetime
  if (s) { const c = s.cursor(); $('cursor').textContent = `t = ${(c.seconds * 1000).toFixed(1)} ms (sample ${c.sample}); rate ${s.options.rate} s/s` }
}, 100)
;(window as any).nxrApp = { get context() { return context }, open, area, runtime, load, makers: MAKERS, make: (name: string, values: Record<string, string>) => { const m = MAKERS.find((x) => x.name.startsWith(name))!; form(m); return make(m, values) }, viewsFor: (o: Described) => viewsFor(o, context).map((r) => r.view) }   // a check drives the app through it
