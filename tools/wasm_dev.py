#!/usr/bin/env python3
"""THE WEBASSEMBLY DEVELOPMENT BUILD: the module (`nxr_io_wasm`, bindings/wasm-io) linked at -O1, so a change relinks in seconds.

    tools/wasm_dev.py                   configure (first time) and build build-wasm-dev/: `--target nxr_io_wasm nxr_session_web` (the Node and the browser module); prints the module's folder

The objects are compiled as in a release (CMAKE_BUILD_TYPE Release, -O3); only the link is -O1, which is where a release build spends its time
(about 50 s a link at -O3, a few seconds at -O1). Packaging and CI build their own folders unchanged, at -O3: never ship this folder's module.
A fresh folder takes a few minutes; later runs after an edit take seconds.

Needs Emscripten (`emcmake` on PATH). emcc needs Python >= 3.10: EMSDK_PYTHON when set, else the newest python3.N >= 3.10 on PATH.
The folder: NXR_WASM_BUILD_DIR, else build-wasm-dev/ (make it a link to another disk before the first run if build trees live there).
The compiler launcher and the dependencies' source folders (FETCHCONTENT_SOURCE_DIR_*) are taken from the configured build/ (NXR_BUILD_DIR), when set there.
"""
from __future__ import annotations

import os
import shutil
import subprocess
import sys
from pathlib import Path

import python_dev as dev   # this folder: the build folder's cache reader and the quiet runner

WASM = Path(os.environ.get("NXR_WASM_BUILD_DIR", dev.ROOT / "build-wasm-dev"))
MIN = (3, 10)


def emsdk_python() -> str:
    if py := os.environ.get("EMSDK_PYTHON"):
        return py
    for name in [f"python3.{m}" for m in range(20, MIN[1] - 1, -1)] + ["python3"]:
        if (py := shutil.which(name)) and (v := dev.version_of(py)) and v >= MIN:
            return py
    sys.exit("emcc needs Python >= 3.10: set EMSDK_PYTHON")


def shared_settings() -> list[str]:
    """the compiler launcher and the dependencies' source folders of the configured build/, so both folders share them"""
    if not (dev.BUILD / "CMakeCache.txt").exists():
        return []
    c = dev.cache()
    keep = [k for k in c if k in ("CMAKE_C_COMPILER_LAUNCHER", "CMAKE_CXX_COMPILER_LAUNCHER") or k.startswith("FETCHCONTENT_SOURCE_DIR_")]
    return [f"-D{k}={c[k]}" for k in keep if c[k]]


def main() -> None:
    if len(sys.argv) > 1:
        sys.exit(__doc__)
    os.environ["EMSDK_PYTHON"] = emsdk_python()
    if not (WASM / "CMakeCache.txt").exists():
        print(f"configuring {WASM} (first time: the libraries are compiled, a few minutes)", file=sys.stderr)
        dev.run([shutil.which("emcmake") or sys.exit("emcmake not found: install Emscripten"), "cmake", "-S", str(dev.ROOT), "-B", str(WASM), "-G", "Ninja",
                 "-DCMAKE_BUILD_TYPE=Release", "-DCMAKE_EXE_LINKER_FLAGS=-O1",   # objects at -O3; the link (after the build type's flags) at -O1
                 "-DNXR_NEURO_BUILD_COMPUTE=ON", "-DNXR_NEURO_BUILD_INSTRUMENT=ON", "-DNXR_NEURO_BUILD_PIPELINES=ON",
                 "-DNXR_NEURO_BUILD_BINDINGS=OFF", "-DNXR_NEURO_BUILD_CLI=OFF", "-DNXR_NEURO_BUILD_TESTS=OFF", *shared_settings()], False)
    dev.run(["cmake", "--build", str(WASM), "--target", "nxr_io_wasm", "nxr_session_web"], False)
    print(WASM / "bindings" / "wasm-io")


if __name__ == "__main__":
    main()
