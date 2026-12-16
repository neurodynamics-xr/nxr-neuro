"""THE GRID'S ORDER AT THE MANIFOLD (compute/include/nxr/grids/grid.h, Order): the one boundary between the STORED order and the grid's order.

STORED ORDER IS CANONICAL. Everything written to a dataset, and every construction that makes stored data (the intrinsic triangulation, the Laplacian,
the stars, the eigensolve, kernels), works in the stored order: vertices, edges and faces are never renumbered for storage, and readers give the
stored order. GRID ORDER IS OPT-IN, in memory, for what uses the grid (navigation, per-cell reductions, joint-cell blocks, views): asked for
explicitly here, never the default of a reader. An array in grid order is an `InGridOrder`, never a bare array: it refuses to become a numpy array
(so a write, which takes arrays, refuses it) until it is brought back with `Manifold.from_grid`. A solver that wants a fill-reducing order keeps
it private and returns its results in its input order.

    cortex = subject.manifold("cortex")
    x = cortex.to_grid(values)                         # a field: rows in grid order (its element axis: `axis`)
    tile = cortex.grid().range(5, cell)                # a cell's positions: one contiguous range
    part = x.values[tile[0]:tile[1]]                   # computed in grid order ...
    stored = cortex.from_grid(x.like(result))          # ... and back to the stored order before anything is written
    positions, faces = cortex.in_grid_order()          # a surface's positions and faces (corners relabelled through rank)
"""

from __future__ import annotations

import json

import numpy as np

from . import _core

__all__ = ["InGridOrder"]

_WHAT = ("field", "selection", "indices", "operator")


class InGridOrder:
    """Values whose element index is in the grid's order of `manifold` (its id). `values` is the array to compute on; `like(new)` tags a result
    computed from it. It is not an array: numpy refuses to convert it, so it cannot be written or mixed with stored-order arrays silently."""

    __slots__ = ("values", "manifold", "what", "axis")

    def __init__(self, values, manifold: str, what: str, axis: int = 0):
        self.values, self.manifold, self.what, self.axis = values, manifold, what, axis

    def like(self, values) -> "InGridOrder":
        return InGridOrder(values, self.manifold, self.what, self.axis)

    def __array__(self, *args, **kwargs):
        raise TypeError(f"these {self.what} values are in the grid's order of manifold {self.manifold}: bring them back with Manifold.from_grid "
                        "before writing or mixing them with stored-order arrays (the stored order is canonical)")

    def __repr__(self) -> str:
        shape = getattr(self.values, "shape", None)
        return f"InGridOrder({self.what}, manifold={self.manifold}, shape={shape})"


def _order(manifold, through):
    g = manifold.grid(through=through)
    space = g.space if isinstance(g, _core.ProductGrid) else g        # a product: the space factor's order (time is its own order)
    return space.channel_order if isinstance(space, _core.ChannelGrid) else space.order


def to_grid(self, values, what: str = "field", axis: int = 0, through=None) -> InGridOrder:
    """`values` from the stored order to the grid's: a field (rows along `axis`), a selection (its members' positions, ascending), indices (faces'
    corners, relabelled in place), an operator (a scipy sparse matrix: P A P^T, or one side when only one is on the elements)"""
    if isinstance(values, InGridOrder):
        raise TypeError("these values are in grid order already")
    if what not in _WHAT:
        raise ValueError(f"what is one of {_WHAT}, not {what!r}")
    o = _order(self, through)
    if what == "operator":
        return InGridOrder(o.operator_to_grid(values), self.id, what)
    if what in ("selection", "indices"):
        a = np.asarray(values, np.int64)
        return InGridOrder(o.indices_to_grid(a.ravel(), what == "selection").reshape(a.shape), self.id, what)
    a = np.moveaxis(np.asarray(values), axis, 0)
    rows = o.rows_to_grid(np.ascontiguousarray(a.reshape(a.shape[0], -1)))
    return InGridOrder(np.moveaxis(rows.reshape(a.shape), 0, axis), self.id, what, axis)


def from_grid(self, ordered: InGridOrder, through=None):
    """an `InGridOrder` of this manifold back to the stored order (the only way back: a bare array is refused)"""
    if not isinstance(ordered, InGridOrder):
        raise TypeError("from_grid takes an InGridOrder (made by to_grid): a bare array has no order to undo")
    if ordered.manifold != self.id:
        raise ValueError(f"these values are in the grid order of manifold {ordered.manifold}, not of {self.id}")
    o, v = _order(self, through), ordered.values
    if ordered.what == "operator":
        return o.operator_to_stored(v)
    if ordered.what in ("selection", "indices"):
        a = np.asarray(v, np.int64)
        return o.indices_to_stored(a.ravel(), ordered.what == "selection").reshape(a.shape)
    a = np.moveaxis(np.asarray(v), ordered.axis, 0)
    rows = o.rows_to_stored(np.ascontiguousarray(a.reshape(a.shape[0], -1)))
    return np.moveaxis(rows.reshape(a.shape), 0, ordered.axis)


def in_grid_order(self):
    """a surface's positions and its stored mesh's faces in grid order, for drawing (corners relabelled through rank; the faces keep their stored order).
    The grid's edge and face numbers are the intrinsic triangulation's (FactorGrid.inside_edges ...), not these faces'."""
    from . import read
    r = read.manifold(dataset=str(self.subject.dataset.folder), subject=self.subject.name, name=self.name).arrays
    return self.to_grid(np.asarray(r["positions"], np.float64)), self.to_grid(np.asarray(r["cells_2"], np.int64), what="indices")


def grid_structure(self, mode=None) -> dict:
    """the grid's structure from the manifold's rows alone (no array read): {kind, levels: [{level, grid_cells, size, scale}], measure,
    lambda_max, source}; a product: {factors: [...]}"""
    return json.loads(_grid_structure(self, mode))


_grid_structure = _core.Manifold.grid_structure
_core.Manifold.grid_structure = grid_structure
_core.Manifold.to_grid = to_grid
_core.Manifold.from_grid = from_grid
_core.Manifold.in_grid_order = in_grid_order
