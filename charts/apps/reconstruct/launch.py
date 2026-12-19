"""ONE COMMAND FOR THE APP: the native session (serve.py) and the page's server (vite), together; Ctrl-C stops both.

    python launch.py [--data <dataset folder>] [--objects <folder of object files> ...] --wasm <the built WebAssembly face: the folder holding web.mjs>
                     [--templates <folder of released packages>] [--package name@version#content_hash] [--container C ...] [--port 8765] [--page-port 5173]

Run it with the Python that has nxr_neuro installed; the charts' node_modules must be installed (npm ci in charts/). Then open the printed address in a
Chromium (WebGPU): the reconstruction page, and the space-time page linked from it.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
CHARTS = HERE.parent.parent


def main() -> None:
    parser = argparse.ArgumentParser(description="the app: the native session and the page's server, with one command")
    parser.add_argument("--data", type=Path, default=None, help="the dataset folder (optional when --objects is given)")
    parser.add_argument("--objects", action="append", default=[], type=Path, help="a folder of object files, offered as a container (repeatable)")
    parser.add_argument("--wasm", required=True, type=Path, help="the built WebAssembly face (the folder holding web.mjs)")
    parser.add_argument("--templates", action="append", default=[], type=Path, help="a folder of released packages (repeatable)")
    parser.add_argument("--package", default="", help="a released model package the page may open by reference: name@version#content_hash")
    parser.add_argument("--container", action="append", default=[], help="a package of the dataset the page offers (repeatable; default: every one)")
    parser.add_argument("--port", type=int, default=8765, help="the native session's port")
    parser.add_argument("--page-port", type=int, default=5173, help="the page's port")
    a = parser.parse_args()
    if not (a.wasm / "web.mjs").exists():
        sys.exit(f"--wasm: no web.mjs in {a.wasm}")

    if not a.data and not a.objects:
        sys.exit("give --data or --objects")
    serve = [sys.executable, str(HERE / "serve.py"), "--port", str(a.port)]
    if a.data:
        serve += ["--data", str(a.data)]
    for o in a.objects:
        serve += ["--objects", str(o)]
    for t in a.templates:
        serve += ["--templates", str(t)]
    if a.package:
        serve += ["--package", a.package]
    for c in a.container:
        serve += ["--container", c]
    native = subprocess.Popen(serve)
    for _ in range(600):   # the native session opens the dataset first
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{a.port}/api/state", timeout=1) as r:
                state = json.load(r)
            break
        except OSError:
            if native.poll() is not None:
                sys.exit("the native session stopped (see its message above)")
            time.sleep(0.5)
    else:
        native.terminate()
        sys.exit("the native session did not answer")
    print(f"native session: {len(state['containers'])} package(s) in {state['data'] or '(no dataset)'}, {len(state['files'])} folder(s) of object files", flush=True)

    env = {**os.environ, "NXR_NEURO_PACKAGE": str(a.wasm.resolve()), "NXR_SESSION_PORT": str(a.port)}
    page = subprocess.Popen(["npx", "vite", "--config", str(HERE / "vite.config.ts"), "--port", str(a.page_port), "--strictPort"], cwd=CHARTS, env=env)
    print(f"open http://localhost:{a.page_port}/ in a Chromium (WebGPU); the space-time page is http://localhost:{a.page_port}/spacetime.html", flush=True)
    try:
        while native.poll() is None and page.poll() is None:
            time.sleep(0.5)
    except KeyboardInterrupt:
        pass
    finally:
        for p in (page, native):
            if p.poll() is None:
                p.terminate()


if __name__ == "__main__":
    main()
