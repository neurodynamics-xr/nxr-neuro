"""THE OPERATIONS LIBRARY (compute/include/nxr/core/operation.h): every operation of the library that nxr-neuro realises, declared with the operator
attributes, read only. Look an operation up by its library id, or list a family, a toolbox or a tag:

    from nxr_neuro import operations
    d0 = operations.get("L-D01")            # {'id', 'name', 'family', 'layer', 'toolbox', 'tags', 'from', 'to', 'linear', 'part_of', 'forms', 'realisations'}
    operations.of_toolbox("exterior calculus")
    operations.tagged("eigensolve")
    print(operations.table())               # the library's table, written from the declarations (CSV)

A COMPOSITION of declared operations, linear or not (each node's `form` is a form an engine runs by name), is checked on attributes and described by
the session (session/include/nxr/session/describe.h) as the compute graph document an engine runs:

    fields = operations.check_fits(composition)    # the inputs' and every node's output fields; ValueError naming the node that does not fit
    document = operations.describe(composition)    # {kind: "compute_graph", version: 0, arrays, fields, nodes (with library ids), held}
"""

from __future__ import annotations

import json
from functools import cache

from . import _core

__all__ = ["all", "get", "of_family", "of_toolbox", "tagged", "lists", "table", "check_fits", "describe"]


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


def lists() -> dict:
    """the controlled lists: families, toolboxes (name, layer), tags, manifold kinds, value types"""
    return _core.operators_operationLists()


def table() -> str:
    """the library's table (CSV), written from the declarations"""
    return _core.operators_libraryTable()


def check_fits(composition: dict) -> list[dict]:
    """the fields of a composition of declared operations (the inputs, then each node's output), checked on attributes; nothing is read"""
    return json.loads(_core.session_check_graph(json.dumps(composition)))


def describe(composition: dict) -> dict:
    """a composition of declared operations as the compute graph document an engine runs ($defs.compute_graph, version 0)"""
    return json.loads(_core.session_describe_graph(json.dumps(composition)))
