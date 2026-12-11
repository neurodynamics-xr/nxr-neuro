#!/usr/bin/env python3
"""THE PYTHON MODULE WITHOUT A WHEEL: rebuild `nxr_neuro._core` in the configured build folder and import it from there.

    tools/python_dev.py                 build the module (`--target nxr_neuro_core` only) and refresh the folder of links; prints the folder
    PYTHONPATH=$(tools/python_dev.py --quiet) python -c "import nxr_neuro"

The first run turns NXR_NEURO_BUILD_PYTHON on in the build folder (one reconfigure) and installs the pinned nanobind (the version
bindings/python/pyproject.toml requires) into `<build>/_deps/nanobind-<version>`, where the build keeps its dependencies. Every later run
after an edit rebuilds only the module and what it links, in seconds. The folder of links, `<build>/python-dev/nxr_neuro/`, holds links to the
package's sources (bindings/python/python/nxr_neuro: an edit to a .py file needs no run at all) and to the built `_core` module. Wheels are made only
at releases (CONTRIBUTING.md, Cutting a release).

The Python built for: --python, else the build folder's Python_EXECUTABLE, else this interpreter if >= 3.12, else the newest python3.N >= 3.12 on PATH.
The build folder: NXR_BUILD_DIR, else build/ (configured first, CONTRIBUTING.md, Build and test).
"""
from __future__ import annotations

import argparse
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BUILD = Path(os.environ.get("NXR_BUILD_DIR", ROOT / "build"))
PACKAGE = ROOT / "bindings" / "python" / "python" / "nxr_neuro"
MIN = (3, 12)


def say(quiet: bool, *a) -> None:
    if not quiet:
        print(*a, file=sys.stderr)


def run(cmd: list[str], quiet: bool) -> None:
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode != 0:
        sys.exit(f"failed: {' '.join(cmd)}\n" + "\n".join((r.stdout + r.stderr).splitlines()[-25:]))
    steps = [l for l in r.stdout.splitlines() if l.startswith("[")]
    say(quiet, steps[-1] if steps else "nothing to build")


def version_of(py: str) -> tuple[int, int] | None:
    r = subprocess.run([py, "-c", "import sys; print(*sys.version_info[:2])"], capture_output=True, text=True)
    return tuple(map(int, r.stdout.split())) if r.returncode == 0 else None


def cache() -> dict[str, str]:
    f = BUILD / "CMakeCache.txt"
    if not f.exists():
        sys.exit(f"{BUILD} is not configured: configure it first (CONTRIBUTING.md, Build and test)")
    return dict(re.findall(r"^([A-Za-z_][\w-]*):[A-Z]+=(.*)$", f.read_text(errors="ignore"), re.M))


def python_for(given: str | None, cached: str | None) -> str:
    for py in (given, cached, sys.executable if sys.version_info[:2] >= MIN else None):
        if py and (v := version_of(py)) and v >= MIN:
            return py
    for minor in range(20, MIN[1] - 1, -1):
        if py := shutil.which(f"python3.{minor}"):
            return py
    sys.exit("no Python >= 3.12 found: give one with --python")


def nanobind(py: str, quiet: bool) -> Path:
    """the pinned nanobind, installed once into the build folder's dependencies; returns its CMake package folder"""
    pin = re.search(r"nanobind==([\w.]+)", (ROOT / "bindings" / "python" / "pyproject.toml").read_text()).group(1)
    target = BUILD / "_deps" / f"nanobind-{pin}"
    cmake_dir = target / "nanobind" / "cmake"
    if not cmake_dir.exists():
        say(quiet, f"installing nanobind {pin} into {target}")
        has_pip = subprocess.run([py, "-m", "pip", "--version"], capture_output=True).returncode == 0
        cmd = ([py, "-m", "pip", "install", "--quiet"] if has_pip else
               [shutil.which("uv") or sys.exit("neither pip nor uv for " + py), "pip", "install", "--quiet", "--python", py])
        run(cmd + ["--no-deps", "--target", str(target), f"nanobind=={pin}"], quiet)
    return cmake_dir


def links(quiet: bool) -> Path:
    """<build>/python-dev/nxr_neuro: a link to every entry of the package's sources and to the built module"""
    built = sorted((BUILD / "bindings" / "python").glob("_core*.so")) + sorted((BUILD / "bindings" / "python").glob("_core*.pyd"))
    if not built:
        sys.exit("the build made no _core module")
    top = BUILD / "python-dev"
    pkg = top / "nxr_neuro"
    if pkg.exists():
        shutil.rmtree(pkg)
    pkg.mkdir(parents=True)
    for e in PACKAGE.iterdir():
        if e.name != "__pycache__":
            (pkg / e.name).symlink_to(e)
    (pkg / built[-1].name).symlink_to(built[-1])
    return top


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--python", help="the Python to build for (>= 3.12), when the module is turned on")
    ap.add_argument("--quiet", action="store_true", help="print only the folder for PYTHONPATH")
    a = ap.parse_args()
    c = cache()
    if c.get("NXR_NEURO_BUILD_PYTHON") != "ON":
        py = python_for(a.python, c.get("Python_EXECUTABLE"))
        say(a.quiet, f"turning the Python module on in {BUILD} (once), for {py}")
        run(["cmake", "-B", str(BUILD), "-S", str(ROOT), "-DNXR_NEURO_BUILD_PYTHON=ON", f"-DPython_EXECUTABLE={py}",
             f"-Dnanobind_DIR={nanobind(py, a.quiet)}"], a.quiet)
    run(["cmake", "--build", str(BUILD), "--target", "nxr_neuro_core"], a.quiet)
    print(links(a.quiet))


if __name__ == "__main__":
    main()
