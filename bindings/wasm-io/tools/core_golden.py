#!/usr/bin/env python3
"""THE NATIVE ANSWERS the WebAssembly face's core test compares with (test/core.test.mjs): computed by the Python face (nxr_neuro, the native build) on
synthetic data and written to test/goldens/core-native.json. Run again after a change to the grid, the filterbank or the session:

    PYTHONPATH=$(tools/python_dev.py --quiet) python bindings/wasm-io/tools/core_golden.py

What it holds: an icosphere's mesh (the test reads it, so both sides see the same bytes); a MADE surface's grid (each level's cells, every vertex's cell,
the order), its structure and its filterbank (the factors, the gains at given eigenvalues); a session's sequence of operations on a dataset holding that
surface, a line and their product, and the state and log it ends in, with every id written as the order it first appears in (ids are UUIDv7s, new each run).
"""
from __future__ import annotations

import json
import re
import sys
import tempfile
from pathlib import Path

import numpy as np

import nxr_neuro as nn

HERE = Path(__file__).resolve().parent
OUT = HERE.parent / "test" / "goldens" / "core-native.json"
sys.path.insert(0, str(HERE.parents[1] / "python" / "tests"))
from test_grid import icosphere  # noqa: E402  (the Python tests' synthetic mesh)

UUID = re.compile(r"[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}")


def normalised(value, folder: str):
    """ids as the order they first appear in, the dataset's folder as <dataset> (both differ each run)"""
    seen: dict[str, str] = {}
    text = json.dumps(value).replace(folder, "<dataset>")
    return json.loads(UUID.sub(lambda m: seen.setdefault(m.group(0), f"<id {len(seen)}>"), text))


def grid_of(m) -> dict:
    g = m.grid()
    return {
        "levels": list(g.levels),
        "cells": [int(g.cells(k)) for k in g.levels],
        "cell_of": [g.cell_of(k).tolist() for k in g.levels],
        "order": g.order.order.tolist(),
        "structure": m.grid_structure(),
    }


def filterbank_of(m) -> dict:
    b = m.filterbank()
    top = b.factors[0]["domain"]["top"]
    at = np.linspace(0.0, top, 9)
    return {"size": b.size, "factors": b.factors, "at": at.tolist(), "gains": b.gains([at]).tolist()}


def session_sequence(P: np.ndarray, F: np.ndarray, folder: Path) -> dict:
    """the session test's sequence (bindings/python/tests/test_session.py), then the grid's mode, a display layer and a gesture"""
    ds = folder / "demo"
    nn.create.dataset(dataset=ds)
    nn.create.subject(dataset=ds, name="S1")
    nn.add.surface(dataset=ds, subject="S1", name="helmet", vertices=P, faces=F)
    nn.add.line(dataset=ds, subject="S1", name="clock", n=1000, spacing=0.001, unit="s")
    nn.add.product(dataset=ds, subject="S1", name="helmet x clock", factors=["helmet", "clock"])
    subject = nn.open_dataset(ds).subject("S1")
    helmet, product = subject.manifold("helmet"), subject.manifold("helmet x clock")

    s = nn.Session()
    s.open_subject(ds, "S1")
    a = s.make_selection(helmet, np.flatnonzero(P[:, 2] > 0), name="upper")["arguments"]["id"]
    b = s.make_selection(helmet, [0, 1, 2], name="first three")["arguments"]["id"]
    u = s.combine("union", a, b)["arguments"]["id"]
    s.combine("union", a, "not-an-id")
    s.store(a)
    s.set_address(product, vertex=10, space_level=2, time_level=6)
    s.coarser("space")
    s.move("time", s.state["address"]["time_cell"] + 5)
    s.seek(0.5)
    s.set_grid_mode("dyadic", ratio=4)
    s.finer("space")
    layer = s.add_display_layer("selection", object=u)["arguments"]["id"]
    for k in range(3):
        s.set_look(layer, {"width": 1.0 + k}, gesture="drag-1")
    s.undo()
    s.redo()
    s.undo()
    s.play()
    s.pause(0.25)
    cell = s.cell()
    return normalised({"state": s.state, "log": [{k: op[k] for k in ("sequence", "name", "result", "note")} for op in s.log],
                       "cell": [cell.space_level, cell.space_cell, cell.time_level, cell.time_cell], "value": s.value(u).tolist()}, str(ds))


def main() -> None:
    P, F = icosphere()
    sphere = nn.Manifold.surface(P, F, name="sphere")
    with tempfile.TemporaryDirectory() as tmp:
        golden = {"mesh": {"positions": P.ravel().tolist(), "faces": F.ravel().tolist()}, "grid": grid_of(sphere), "filterbank": filterbank_of(sphere),
                  "session": session_sequence(P, F, Path(tmp))}
    OUT.parent.mkdir(exist_ok=True)
    OUT.write_text(json.dumps(golden, indent=None, separators=(",", ":")) + "\n")
    print(OUT)


if __name__ == "__main__":
    main()
