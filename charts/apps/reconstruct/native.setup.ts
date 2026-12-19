/**
 * THE CHECK'S NATIVE SESSION: when NXR_PYTHON names a Python with the core's binding, a synthetic subject is made in a new folder (`synthetic_subject.py`)
 * and the app's server (`serve.py`) is started on it for the check's duration; the page reaches it at /api through the test server's proxy.
 */
import { spawn, spawnSync } from 'node:child_process'
import { mkdtempSync, rmSync } from 'node:fs'
import { tmpdir } from 'node:os'
import path from 'node:path'

export default async function setup(): Promise<() => void> {
  const python = process.env.NXR_PYTHON!, port = process.env.NXR_SESSION_PORT ?? '8799'
  const folder = path.join(mkdtempSync(path.join(process.env.NXR_CHECK_FOLDER ?? tmpdir(), 'nxr-app-check-')), 'dataset')
  const made = spawnSync(python, [path.join(__dirname, 'synthetic_subject.py'), folder], { encoding: 'utf8' })
  if (made.status !== 0) throw new Error(`the synthetic subject: ${made.stderr}`)
  // the object files the check opens as folders (synthetic_objects.py): `objects` (complete) and `orphans` (a field whose manifold is nowhere)
  const files = path.join(path.dirname(folder), 'files')
  const objects = spawnSync(python, [path.join(__dirname, 'synthetic_objects.py'), files], { encoding: 'utf8' })
  if (objects.status !== 0) throw new Error(`the synthetic object files: ${objects.stderr}`)
  const server = spawn(python, [path.join(__dirname, 'serve.py'), '--data', folder, '--objects', path.join(files, 'objects'), '--objects', path.join(files, 'orphans'), '--port', port], { stdio: 'inherit' })
  for (let k = 0; k < 100; k++) {
    try { if ((await fetch(`http://127.0.0.1:${port}/api/state`)).ok) break } catch { /* not up yet */ }
    await new Promise((r) => setTimeout(r, 200))
  }
  return () => { server.kill(); rmSync(path.dirname(folder), { recursive: true, force: true }) }
}
