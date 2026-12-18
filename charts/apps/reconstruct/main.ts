/** The page: choose a subject folder, show its volume on three slices, run the pipeline, see the surfaces, save them back */
import { ChartSession, attachOrbit, loadColormapLibrary } from '../../src/index'
import { ReconstructApp } from './app'

declare const __NXR_NEURO__: string
const $ = <T extends HTMLElement>(id: string) => document.getElementById(id) as T
const say = (text: string) => { $('say').textContent = text }

const moduleUrl = new URL(__NXR_NEURO__ + '/web.mjs', location.origin).href
const nxr = await (await import(/* @vite-ignore */ moduleUrl)).nxrSession()
const chart = new ChartSession({ backgroundColor: 0x000000 }); await chart.init()
await loadColormapLibrary('default', '/colormaps/default')
const app = await ReconstructApp.create(nxr, chart, { slices: [$('k'), $('j'), $('i')], view3d: $('v3') }, moduleUrl,
  new Worker(new URL('../../src/views/sessionWorker.ts', import.meta.url), { type: 'module' }))
say('ready')

let root = '', inventory: Awaited<ReturnType<typeof app.inventory>> = []
const fill = (select: HTMLSelectElement, names: string[]) => { select.innerHTML = names.map((n) => `<option>${n}</option>`).join('') }
const refreshChoices = () => {
  const s = inventory.find((x) => x.subject === $<HTMLSelectElement>('subject').value)
  fill($('volume'), s?.volumes.map((v) => v.name) ?? [])
  fill($('field'), s?.volumes.find((v) => v.name === $<HTMLSelectElement>('volume').value)?.fields ?? [])
}
$('open').onclick = async () => {
  const folder = await (window as any).showDirectoryPicker({ mode: 'readwrite' })
  const grant = await nxr.grant(folder, { mode: 'write' })
  root = grant.root
  inventory = await app.inventory(root)
  fill($('subject'), inventory.map((s) => s.subject))
  refreshChoices()
  ;($('load') as HTMLButtonElement).disabled = false
  say(grant.mode === 'write' ? 'folder opened for writing' : `folder opened read only: ${grant.reason ?? ''}`)
}
$('subject').onchange = refreshChoices
$('volume').onchange = refreshChoices
$('load').onclick = async () => {
  await app.open(root, { subject: $<HTMLSelectElement>('subject').value, volume: $<HTMLSelectElement>('volume').value, field: $<HTMLSelectElement>('field').value })
  attachOrbit(app.figures[3]!.axesList[0] as any, $('v3'))   // the slice views look across their slice: a click moves the crosshair there
  ;($('run') as HTMLButtonElement).disabled = false
  say('volume shown: click a slice to move the others')
  const views = [$('k'), $('j'), $('i')]
  views.forEach((el, a) => el.addEventListener('click', (e) => {
    const p = app.viewer!.pointAt(a, el, e.clientX, e.clientY)
    if (p) app.viewer!.moveTo(app.viewer!.toVoxel(p))
  }))
}
app.onProgress((progress) => {
  $('steps').innerHTML = progress.map((p) => `<div class="${p.state}">${p.name} (${p.engine}) ${p.state}${p.ms != null ? ` ${(p.ms / 1000).toFixed(2)} s` : ''}${p.error ? ': ' + p.error : ''}</div>`).join('')
})
$('run').onclick = async () => {
  ($('run') as HTMLButtonElement).disabled = true
  try {
    await app.run()
    $('surfaces').innerHTML = app.overlay!.names.map((n) => `<label><input type="checkbox" checked data-n="${n}"> ${n}</label><br>`).join('')
    $('surfaces').querySelectorAll('input').forEach((i) => i.addEventListener('change', () => app.overlay!.setVisible(i.dataset.n!, i.checked)))
    ;($('save') as HTMLButtonElement).disabled = false
  } catch (e) { say(String(e)) }
  ($('run') as HTMLButtonElement).disabled = false
}
$('save').onclick = async () => {
  const items = app.items(), saver = app.saver()
  const clash = await saver.conflicts(items)
  let replace = false
  if (clash.length) {
    if (!confirm(`These are already in the subject and will be replaced:\n${clash.join('\n')}`)) return
    replace = true
  }
  const r = await saver.save(items, { replace })
  say(`saved: ${r.stored.join(', ')}${r.replaced.length ? `; replaced: ${r.replaced.join(', ')}` : ''}`)
}
