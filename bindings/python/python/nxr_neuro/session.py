"""THE SESSION (session/include/nxr/session/session.h): the state every copy holds alike and the operations that change it. Each method is one operation,
proposed and applied (`apply(propose(name, arguments))`); it returns the operation as a dictionary: its `sequence`, `name`, `arguments` and `result`
("applied", or "refused: " and why; a refused operation changes nothing).

    s = nxr_neuro.Session()
    s.open_subject(dataset, "sub-01")
    a = s.make_selection(cortex, cells, name="front")          # cortex: a Manifold (or its id); the id is made now and kept when stored
    s.set_address(recording.manifold, vertex=10, space_level=3, time_level=8)
    s.set_grid_mode("dyadic", ratio=4)                          # the grid's mode, switched at any time (not undoable; the address moves to the nearest level)
    s.coarser("space"); s.move("time", s.state["address"]["time_cell"] + 1); s.seek(150.0)
    s.store(a["arguments"]["id"]); s.undo()
"""

from __future__ import annotations

import json

import numpy as np

from . import _core

__all__ = ["Session"]


def _id(x):
    return x if x is None or isinstance(x, str) else x.id


class Session:
    """A copy of the session. `state` (a dict, $defs.session_state), `log` (the operations), `object(id)` (the same instance every time),
    `value(id)` (a selection's elements), `grid(manifold)`, `cell()`, `subscribe(callback)` (returns the call that unsubscribes)."""

    def __init__(self, origin: str = "", grid_mode=None):
        self._s = _core._Session(origin, grid_mode if grid_mode is not None else _core.GridMode())

    # ── the operation format ──
    def propose(self, name: str, /, **arguments) -> dict:
        return json.loads(self._s.propose(name, json.dumps(arguments)))

    def apply(self, operation: dict) -> dict:
        return json.loads(self._s.apply(json.dumps(operation)))

    def do(self, name: str, /, **arguments) -> dict:
        return self.apply(self.propose(name, **arguments))

    def put_array(self, id: str, values) -> None:
        self._s.put_array(id, [int(v) for v in np.asarray(values).ravel()])

    # ── what it holds ──
    origin = property(lambda self: self._s.origin)
    grid_mode = property(lambda self: self._s.grid_mode)
    state = property(lambda self: json.loads(self._s.state()))
    log = property(lambda self: json.loads(self._s.log()))

    def object(self, id: str):
        return self._s.object(id)

    def value(self, id: str):
        return self._s.value(id)

    def grid(self, manifold, through=None):
        """the joint grid (space x time, a missing factor a point) the address uses on `manifold`; points go `through=(surface, vertex_channel)`"""
        return self._s.grid(_id(manifold), None if through is None else (through[0], [int(v) for v in np.asarray(through[1]).ravel()]))

    def cell(self):
        return self._s.cell()

    def cell_record(self, manifold) -> dict:
        """what a result stored per grid unit of `manifold` records: {grid_tree: the stored tree's id (stored now if it is not yet), grid_mode}"""
        return json.loads(self._s.cell_record(_id(manifold)))

    def subscribe(self, callback):
        return self._s.subscribe(lambda text: callback(json.loads(text)))

    def be_sequencer(self, handle=None):
        """this copy orders the operations and writes through `handle` (nxr_neuro.open(dataset, mode="write")); None: each store opens its own writer"""
        self._s.be_sequencer(None if handle is None else handle._through())

    # ── the operations ──
    def open_subject(self, dataset, subject: str) -> dict:
        return self.do("open_subject", dataset=str(dataset), subject=subject)

    def close_subject(self, subject: str) -> dict:
        return self.do("close_subject", subject=subject)

    def make_selection(self, manifold, cells, name: str | None = None) -> dict:
        op = self.propose("make_selection", manifold=_id(manifold), **({} if name is None else {"name": name}))
        self.put_array(op["arguments"]["id"], cells)
        return self.apply(op)

    def combine(self, how: str, first: str, second: str, name: str | None = None) -> dict:
        return self.do("combine_selections", how=how, first=first, second=second, **({} if name is None else {"name": name}))

    def select(self, id: str | None = None) -> dict:
        return self.do("select", id=id)

    def store(self, id: str, name: str | None = None) -> dict:
        return self.do("store", id=id, **({} if name is None else {"name": name}))

    def set_address(self, manifold, vertex=None, space_level=None, time_level=None, time_cell=None) -> dict:
        given = dict(vertex=vertex, space_level=space_level, time_level=time_level, time_cell=time_cell)
        return self.do("set_address", manifold=_id(manifold), **{k: int(v) for k, v in given.items() if v is not None})

    def set_grid_mode(self, kind: str = "dyadic", ratio: int = 2, grid_cell_vertices: int = 0, grid_cell_samples: int = 0) -> dict:
        return self.do("set_grid_mode", kind=kind, ratio=int(ratio), grid_cell_vertices=int(grid_cell_vertices), grid_cell_samples=int(grid_cell_samples))

    def store_grid_tree(self, manifold) -> dict:
        return self.do("store_grid_tree", manifold=_id(manifold))

    def coarser(self, part: str) -> dict:
        return self.do("address_coarser", part=part)

    def finer(self, part: str) -> dict:
        return self.do("address_finer", part=part)

    def move(self, part: str, cell: int) -> dict:
        return self.do("address_move", part=part, cell=int(cell))

    def level(self, part: str, level: int) -> dict:
        return self.do("address_level", part=part, level=int(level))

    def seek(self, time: float) -> dict:
        return self.do("seek", time=float(time))

    def set_rate(self, rate: float) -> dict:
        return self.do("set_rate", rate=float(rate))

    def play(self) -> dict:
        return self.do("play")

    def pause(self, time: float | None = None) -> dict:
        return self.do("pause", **({} if time is None else {"time": float(time)}))

    def set_loop(self, on: bool) -> dict:
        return self.do("set_loop", on=bool(on))

    def set_span(self, span=None) -> dict:
        return self.do("set_span", span=None if span is None else [float(span[0]), float(span[1])])

    def set_clip_span(self, span=None) -> dict:
        return self.do("set_clip_span", span=None if span is None else [float(span[0]), float(span[1])])

    def undo(self) -> dict:
        return self.do("undo")

    def redo(self) -> dict:
        return self.do("redo")
