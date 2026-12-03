"""The bridge between a `Selection` and the store, one function each way (the store's rows stay the library's; this only maps between the two forms).

    fromStored(result)                 a `Selection` from what `nxr_neuro.read.selection` gave (also `Selection.from_stored(result)`)
    selection_to_add_arguments(sel)    the keyword arguments of `nxr_neuro.add.selection` that store it: type, the array, the names of its labels

What the store holds of a selection is only what `add selection` takes: a set per element (an integer label per element, -1 for none, and the names of labels 0, 1, 2, ...),
a pick of elements, and spans on a line (start, stop, label). Anything else is refused with the reason, never stored in part:
a point, a distance, a box, a grid (an elements, dyadic or time grid, a tiling: made by the select nodes), a product, a grid with levels, kernel profiles,
and a lookup with colours or with codes that are not exactly 0, 1, 2, ... in order (a dictionary is edited with `edit dictionary`).
"""

from __future__ import annotations

import numpy as np

from . import selection as _sel
from .selection import Selection


def _arrays_of(result, arrays):
    found = arrays if arrays is not None else getattr(result, "arrays", None)
    if found is None:
        raise ValueError("fromStored: give the Result of nxr_neuro.read.selection (it carries its arrays), or its arrays beside the dict")
    return found


def _lookup_of(result) -> list | None:
    entries = result.get("dictionary") if hasattr(result, "get") else None
    if not entries:
        return None
    return [{"code": int(e["code"]), "name": str(e["name"]), "color": None} for e in entries]


def fromStored(result, arrays: dict | None = None, ignore_weights: bool = False) -> Selection:
    """A `Selection` from the result of `nxr_neuro.read.selection`.

    A set per element (arrays `values`, `labels`): an irregular set by member number and label. Spans (arrays `start`, `stop`, `code`): a set of spans in the line's unit.
    Picks (`values`, type indices): `indices`, which must be sorted and each once, as a `Selection` holds them. A selection with nothing stored per element (a grid,
    a product, a tiling) is refused: it is read by the node that made it. Weights stored beside the selection are refused unless `ignore_weights` (a `Selection` holds
    membership only; weights belong to an operator)."""
    found = _arrays_of(result, arrays)
    if "weights" in found and not ignore_weights:
        raise ValueError("the stored selection carries one weight a member (arrays['weights']): a Selection holds membership only, weights belong to an operator; pass ignore_weights=True to leave them out")
    kind = result.get("type")
    if "start" in found and "stop" in found:
        return _sel.setOfSpans(found["start"], found["stop"], unit=result.get("unit") or "", codes=found.get("code"), lookup=_lookup_of(result))
    if "values" not in found:
        raise ValueError(f"the stored selection {result.get('name', '')!r} has no stored array (virtual: a product, a grid, a tiling, or a set with nothing stored per element); it is not read through nxr_neuro.read.selection")
    values = np.asarray(found["values"])
    if values.ndim != 1 or values.dtype.kind not in "iu":
        raise ValueError(f"the stored values are {values.dtype} {values.shape}: a selection's values are integers [n]")
    if kind == "indices":
        picks = values.astype(np.int64)
        if len(picks) and (np.any(np.diff(picks) <= 0) or picks[0] < 0):
            raise ValueError("the stored picks are not sorted and each once: the store keeps the order of the picks, a Selection holds a sorted set of elements")
        return _sel.indices(picks)
    if kind in ("set", "partition", None):
        labels = found.get("labels")
        return _sel.setOfMembers(values, labels, _lookup_of(result))
    raise ValueError(f"a stored selection of type {kind!r} is not read as a Selection")


def _refuse(selection: Selection, why: str):
    raise ValueError(f"selection_to_add_arguments: a {selection.type} {why}; `add selection` stores a set per element, picks of elements, and spans on a line")


def _names_of(selection: Selection, labels_present) -> str | None:
    lookup = selection.lookup
    if not lookup:
        return None
    if any(e["color"] is not None for e in lookup):
        raise ValueError("selection_to_add_arguments: the lookup has colours, which `add selection` cannot store (edit the dictionary after)")
    ordered = sorted(lookup, key=lambda e: e["code"])
    if [e["code"] for e in ordered] != list(range(len(ordered))):
        raise ValueError("selection_to_add_arguments: `add selection` names the labels 0, 1, 2, ... in order; this lookup's codes are " + str([e["code"] for e in ordered]))
    if any("," in e["name"] for e in ordered):
        raise ValueError("selection_to_add_arguments: a name with a comma cannot be given in `entries`")
    if labels_present and max(labels_present) >= len(ordered):
        raise ValueError("selection_to_add_arguments: a label has no name in the lookup")
    return ",".join(e["name"] for e in ordered)


def selection_to_add_arguments(selection: Selection) -> dict:
    """The keyword arguments of `nxr_neuro.add.selection` that store `selection` (`type`, the array option, `entries`); the caller adds `dataset`, `subject`, `manifold` and `name`.

    A set per element becomes `type="set"` with `members` (the label of each element, -1 for none): its members must be numbered in ascending order of label, each with its own
    label and at least one element (the store makes one member of each label present). Indices become `type="indices"`, and a span or a listed set of spans on one axis
    become `type="spans"` with `spans` [k x 3] (start, stop, label or -1), in the line's own unit. A selection that carries a label (`code`), a point, a distance, a box, a
    grid, a tiling, a product, a set with levels or kernel profiles is refused with the reason."""
    s = selection
    if s.profile is not None:
        _refuse(s, "with a kernel profile has weights the store does not hold in a selection")
    if s.type in ("point", "distance"):
        _refuse(s, "is not stored as such (a point is `indices` of one element; a distance is resolved to the vertices it holds first)")
    if s.type == "indices":
        if s.code is not None:
            _refuse(s, f"carries the label {s.code}, which `add selection` cannot give a pick")
        return {"type": "indices", "indices": np.asarray(s.indices, dtype=np.int64)}
    if s.type == "span":
        if len(s.extents) != 1 or s.extents[0][0] != 0:
            _refuse(s, "on several axes (a box) lies on a product manifold, which `add selection` does not take")
        a, b0, b1 = s.extents[0]
        spans = np.array([[b0, b1, -1 if s.code is None else s.code]], dtype=np.float64)
        return {"type": "spans", "spans": spans}
    # a set
    if s.factors:
        _refuse(s, "(a product) is made by the select product node")
    if s.tiling is not None or s.grid is not None or s.level >= 0 or _sel.hasLevels(s) or s.family == "grid":
        _refuse(s, "(a grid, a tiling or a level) is made by the select nodes, not stored by `add selection`")
    if len(s.member_of):
        mo = np.asarray(s.member_of, dtype=np.int64)
        codes = np.asarray(s.member_codes, dtype=np.int64) if len(s.member_codes) else np.arange(int(mo.max()) + 1 if mo.size and mo.max() >= 0 else 0, dtype=np.int64)
        if len(np.unique(codes)) != len(codes) or np.any(np.diff(codes) <= 0):
            _refuse(s, "has members numbered out of the order of their labels, or two members with one label: the store makes one member of each label, numbered in ascending label order")
        present = np.unique(mo[mo >= 0])
        if len(present) != len(codes):
            _refuse(s, "has a member with no element: the store makes members of the labels present")
        if len(codes) == 0:
            _refuse(s, "labels no element")
        labels = np.where(mo >= 0, codes[np.clip(mo, 0, None)], -1)
        out = {"type": "set", "members": labels.astype(np.int32)}
        names = _names_of(s, set(codes.tolist()))
        if names is not None:
            out["entries"] = names
        return out
    parts = s.members
    if not all(m.type == "span" and len(m.extents) == 1 and m.extents[0][0] == 0 and m.profile is None for m in parts):
        _refuse(s, "of members that are not spans on one line has no stored form")
    rows = np.array([[m.extents[0][1], m.extents[0][2], -1 if m.code is None else m.code] for m in parts], dtype=np.float64).reshape(-1, 3)
    out = {"type": "spans", "spans": rows}
    names = _names_of(s, {int(c) for c in rows[:, 2] if c >= 0})
    if names is not None:
        out["entries"] = names
    return out
