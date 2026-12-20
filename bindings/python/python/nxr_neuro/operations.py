"""THE OPERATIONS LIBRARY (compute/include/nxr/core/operation.h): every operation of the library that nxr-neuro realises, declared with the operator
attributes, read only. Look an operation up by its library id, or list a family, a toolbox or a tag:

    from nxr_neuro import operations
    d0 = operations.get("L-D01")            # {'id', 'name', 'family', 'layer', 'toolbox', 'tags', 'from', 'to', 'linear', 'part_of', 'forms', 'realisations'}
    operations.of_toolbox("exterior calculus")
    operations.tagged("eigensolve")
    print(operations.table())               # the library's table, written from the declarations (CSV)

EVERY OPERATION IS AN OPERATOR (nxr_neuro.Operator: stored, made, or a function of a declared form, linear or not). A COMPOSITION is Operators
applied to Fields by id, checked on attributes and described by the session (session/include/nxr/session/describe.h) as THE document an engine runs:

    relu = Operator.function("maximum", points, points, {"c": 0.0})
    composition = {"fields": [x], "steps": [{"operator": relu, "inputs": {"x": x.id}, "output": "y"}], "held": ["y"]}
    fields = operations.check_fits(composition)            # the inputs' and every output's attributes; ValueError naming the operator that does not fit
    document, arrays = operations.describe(composition)    # {kind: "description", version: 1, arrays, fields, operators, composed, held, bytes}
    one = operations.compose(outer, inner)                 # two LINEAR Operators as one
"""

from __future__ import annotations

import json
from functools import cache

from . import _core

__all__ = ["all", "get", "of_family", "of_toolbox", "tagged", "search", "coverage", "engines", "lists", "table", "check_fits", "describe", "execute", "compose", "convolution_grid", "run_pipeline"]


@cache
def _declarations() -> tuple[dict, ...]:
    return tuple(_core.operators_operationLibrary())


def all() -> list[dict]:  # noqa: A001  (operations.all(): every declaration)
    """every declared operation, in the library's order"""
    return list(_declarations())


def get(id: str) -> dict:  # noqa: A002
    """the declaration with this library id (L-...); KeyError when none is declared"""
    for d in _declarations():
        if d["id"] == id:
            return d
    raise KeyError(f"no operation {id!r} is declared in nxr-neuro")


def of_family(family: str) -> list[dict]:
    return [d for d in _declarations() if d["family"] == family]


def of_toolbox(toolbox: str) -> list[dict]:
    """the operations whose HOME toolbox this is"""
    return [d for d in _declarations() if d["toolbox"] == toolbox]


def tagged(tag: str) -> list[dict]:
    """the operations carrying this tag (the home toolbox counts as one)"""
    return [d for d in _declarations() if d["toolbox"] == tag or tag in d["tags"]]


def _end(end):
    """an end as a dict (manifold, cells, value: each optional) or a text "kind:cells:value" (an empty part for any)"""
    if end is None or isinstance(end, dict):
        return end
    parts = (str(end).split(":") + ["", ""])[:3]
    return {"manifold": parts[0], "cells": parts[1], "value": parts[2]}


def search(words: str | list[str] = "", *, from_=None, to=None, linear: bool | None = None, engine: str = "", lacks_engine: str = "",
           layer: int | None = None, toolbox: str = "") -> list[dict]:
    """the operations a query finds, best first: words (a whole word or its start, in the id, name, family, toolbox, tags, form and function names),
    the two ends (`from_`, `to`: "kind:cells:value" or a dict, an empty part for any), linear or not, an engine that realises it or one that does
    not, a layer, a home toolbox; every filter given must hold"""
    words = words.split() if isinstance(words, str) else list(words)
    return list(_core.operators_searchOperations(words, _end(from_), _end(to), -1 if linear is None else int(bool(linear)), engine, lacks_engine,
                                                 -1 if layer is None else int(layer), toolbox))


def coverage() -> list[dict]:
    """one row an operation: id, name, toolbox, `named_form` (an engine runs it from a description) and the engines that realise it"""
    return list(_core.operators_operationCoverage())


def engines() -> list[str]:
    """every engine named in the declarations, C++ first"""
    return list(_core.operators_operationEngines())


def lists() -> dict:
    """the controlled lists: families, toolboxes (name, layer), tags, manifold kinds, value types"""
    return _core.operators_operationLists()


def table() -> str:
    """the library's table (CSV), written from the declarations"""
    return _core.operators_libraryTable()


def check_fits(composition: dict) -> list[dict]:
    """the fields of a composition (``{fields: [Field], steps: [{operator, inputs, output, name}], held}``: Operators applied to Fields by id),
    the inputs then each output, checked on attributes; nothing is read"""
    return json.loads(_core.session_check_fits(composition))


def describe(composition: dict) -> tuple[dict, dict]:
    """the composition, composed first, as the document an engine runs ($defs.description, version 1) and its host arrays by id"""
    text, arrays = _core.session_describe(composition)
    return json.loads(text), arrays


def execute(composition: dict, record: bool = False):
    """The composition run by the C++ engine (planned by check_fits and describe first): its held outputs by id, each a made Field (float32
    [cells x channels]), or for a threshold the Selection of the cells it keeps. A form the C++ engine does not run is refused (ValueError).
    With `record`: (the outputs, what the run measured: {steps [{id, form, output, cells, channels, seconds}], seconds, peak_bytes, value_bytes})."""
    out, measured = _core.session_execute(composition, bool(record))
    return (dict(out), json.loads(measured)) if record else dict(out)


def convolution_grid(input, kernel: int, stride: int = 1, pad: int = 0, transpose: bool = False, name: str = "", id: str = ""):  # noqa: A002
    """THE OUTPUT VOLUME OF A CONVOLUTION (L-F02): the made volume a kernel of `kernel` voxels a side, stepping `stride`, with `pad` zero voxels on every
    side, makes from the volume `input` (or, `transpose`d, the lattice it is the adjoint of), shaped as torch's conv3d / conv_transpose3d and placed so each
    output voxel sits where its window is centred: the to manifold of a convolution"""
    return _core.session_convolution_grid(input, int(kernel), int(stride), int(pad), bool(transpose), name, id)


def compose(outer, inner, name: str = "", id: str = ""):
    """outer after inner as ONE Operator; only linear Operators compose (ValueError otherwise)"""
    return _core.session_compose(outer, inner, name, id)


def run_pipeline(subject, name: str, parameters: dict | None = None, references: list | None = None, store: dict | None = None, session=None, missing: str = "recompute"):
    """A PIPELINE (a YAML definition of registered nodes) RUN BY THE SESSION on an open subject; `references` are the subjects opened by reference (a released model
    package) the pipeline's `reference` inputs are found in. `store`: where each object goes ({"default": V, "intermediates": V, NAME: V}, V one of subject,
    session, run; the default: the outputs to the subject, the intermediates held for the run). `session`: the Session whose objects in play are looked up first,
    that holds what is stored `session` and records the run's derivations (a later `store` of a held output keeps its derivation). `missing`: what the run
    does with an input kept as a recipe (not written): `recompute` (made again from its derivation) or `refuse` (ValueError naming its recipe and its bytes).
    Returns (its outputs by name, the steps computed, the steps found by derivation)"""
    held_by = getattr(session, "_s", session)
    out, computed, found = _core.session_run_pipeline(subject, name, json.dumps(parameters or {}), list(references or []), json.dumps(store), held_by, missing)
    return dict(out), list(computed), list(found)
