/**
 * THE APP'S WINDOWS: every opened view is a window with a title and a close button; several are open at once, side by side. Closing a window disposes its
 * view. Nothing here draws: a view fills the window's body.
 */

export interface AppWindow {
  /** the element a view draws into */
  body: HTMLElement
  /** a strip above the body for the view's own controls */
  controls: HTMLElement
  title: string
  /** called once when the window closes */
  onClose(listener: () => void): void
  close(): void
}

export class WindowArea {
  readonly windows = new Set<AppWindow>()
  constructor(readonly root: HTMLElement) {}

  /** a new window; `span` columns of the area's grid (1 or 2) */
  open(title: string, options: { span?: number; height?: number } = {}): AppWindow {
    const frame = document.createElement('section')
    frame.className = 'window'
    if (options.span && options.span > 1) frame.style.gridColumn = `span ${options.span}`
    if (options.height) frame.style.height = `${options.height}px`
    const bar = document.createElement('header')
    const name = document.createElement('span'); name.textContent = title
    const close = document.createElement('button'); close.textContent = '×'; close.title = 'close this view'
    bar.append(name, close)
    const controls = document.createElement('div'); controls.className = 'controls'
    const body = document.createElement('div'); body.className = 'body'
    frame.append(bar, controls, body)
    this.root.appendChild(frame)
    const listeners: (() => void)[] = []
    const window: AppWindow = {
      body, controls, title,
      onClose: (l) => { listeners.push(l) },
      close: () => {
        if (!this.windows.delete(window)) return
        for (const l of listeners) { try { l() } catch (e) { console.error(e) } }
        frame.remove()
      },
    }
    close.onclick = () => window.close()
    this.windows.add(window)
    return window
  }

  closeAll(): void { for (const w of [...this.windows]) w.close() }
}
