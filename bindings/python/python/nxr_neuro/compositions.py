"""STORED COMPOSITIONS: a composition (Operators applied to Fields, `operations.describe`) kept as a definition in a package, and made again from it.

A MODEL PACKAGE (docs/vocabulary.md, `model`) holds the operators of a learned or designed computation, the manifolds they act on, the fields it starts from and its
COMPOSITION as a DEFINITION: a JSON text kept as an integer field (one character code a cell, on a volume of that many cells), so it is a file of the package's tree,
released, versioned and frozen with the rest. A run reads it; it never rebuilds the composition in code.

    definition = compositions.definition_of(composition, stored_fields={id: name}, inputs={id: name}, input_manifolds={id: name}, binds={...})
    compositions.store_definition(session, "model subject", definition, "composition")          # into an open subject, as any made object is stored
    ...
    session.open_release("name", "1", content_hash)                                            # a later run: the released package opened by reference
    definition = compositions.read_definition(session.subject("name"), "composition")
    composition = compositions.stored_composition(session.subject("name"), definition, {"image": field}, {"affine": values})
    out = operations.execute(composition)

THE DEFINITION (version 1):
    {kind: "composition", version: 1, inputs: [names of the fields a run gives], operators: {key: spec}, steps: [{operator: key, inputs: {role: ref}, output: label}], held: [labels]}
    spec        {stored: name} (an operator of the package, by name) or {form, from, to, params, arrays, name}: an operator of a declared form made when it is read
                (a rectifier, a sum, a read of a volume at points, ...), its manifolds `from` and `to` each {stored: name}, {input: name} (the manifold of a field the run
                gives) or {points: [[x, y, z], ...]} (a few made points). A number or an array of it may be {"$bind": name}: given by the run (an affine map found by a
                registration, a placement).
    ref         "field:NAME" (a field of the package), "input:NAME" (a field the run gives), "step:LABEL" (an earlier step's output)
"""

from __future__ import annotations

import json

import numpy as np

from . import _core

__all__ = ["definition_of", "store_definition", "read_definition", "registered_bindings", "stored_composition", "describe_stored", "run"]

VERSION = 1


def _manifold_ref(manifold, input_manifolds: dict[str, str]) -> dict:
    if manifold.stored:
        return {"stored": manifold.name}
    if manifold.id in input_manifolds:
        return {"input": input_manifolds[manifold.id]}
    if manifold.kind == "points" and manifold.n_vertices <= 16:
        return {"points": np.asarray(manifold.array("positions"), float).tolist()}
    raise ValueError(f"manifold {manifold.name!r} is neither stored, nor an input's, nor a few points: a definition cannot name it")


def definition_of(composition: dict, *, stored_fields: dict[str, str], inputs: dict[str, str], input_manifolds: dict[str, str] | None = None,
                  binds: dict[str, dict] | None = None) -> dict:
    """the definition of a composition ({fields, steps, held}): `stored_fields` {field id: name} the package's fields it reads, `inputs` {field id: name} the fields a run
    gives, `input_manifolds` {manifold id: input name} their manifolds, `binds` {operator name: {"params": {key: bind name}, "arrays": {role: bind name}}} the numbers
    a run gives (they are written as bindings, whatever value the operator holds now). A stored operator is named; any other is written out."""
    input_manifolds = input_manifolds or {}
    binds = binds or {}
    operators: dict[str, dict] = {}
    keys: dict[str, str] = {}
    steps = []
    produced = {s["output"] for s in composition["steps"]}

    def ref(i: str) -> str:
        if i in produced:
            return f"step:{i}"
        if i in inputs:
            return f"input:{inputs[i]}"
        if i in stored_fields:
            return f"field:{stored_fields[i]}"
        raise ValueError(f"field {i!r} is a step's output, an input or a stored field of none: a definition cannot name it")

    for s in composition["steps"]:
        op = s["operator"]
        label = op.row["name"]   # the name it was made or stored under (`Operator.name` is its operation's library name)
        if op.id not in keys:
            if op.stored:
                keys[op.id] = label
                operators[label] = {"stored": label}
            else:
                key = f"{label} #{len(operators)}"
                keys[op.id] = key
                spec = {"form": op.kind, "name": label, "from": _manifold_ref(op.from_manifold, input_manifolds), "to": _manifold_ref(op.to_manifold, input_manifolds),
                        "params": dict(op.params or {}), "arrays": {role: np.asarray(op.array(role)).tolist() for role in op.array_names()}}
                for k, b in binds.get(label, {}).get("params", {}).items():
                    spec["params"][k] = {"$bind": b}
                for role, b in binds.get(label, {}).get("arrays", {}).items():
                    spec["arrays"][role] = {"$bind": b}
                operators[key] = spec
        steps.append({"operator": keys[op.id], "inputs": {role: ref(i) for role, i in s["inputs"].items()}, "output": s["output"]})
    used = {i for s in composition["steps"] for i in s["inputs"].values()}
    return {"kind": "composition", "version": VERSION, "inputs": sorted({inputs[i] for i in used if i in inputs}), "operators": operators, "steps": steps,
            "held": list(composition.get("held") or [steps[-1]["output"]])}


def store_definition(session, subject: str, definition: dict, name: str = "composition") -> dict:
    """the definition stored in the open `subject` as the integer field `name` on a volume `name` + " text" of one cell a character (its UTF-8 bytes, one a cell)"""
    from . import Field, Manifold   # the classes of the package (imported here: this module is imported by it)

    text = np.frombuffer(json.dumps(definition, separators=(",", ":")).encode("utf-8"), np.uint8).astype(np.int32)
    where = Manifold.volume([int(text.size), 1, 1], np.eye(4), ["i", "j", "k"], f"{name} text")
    stored = session.store(where, name=f"{name} text", subject=subject)
    if stored["result"] != "applied":
        raise ValueError(f"store {name}: {stored['result']}")
    done = session.store(Field.made(where, np.ascontiguousarray(text), name, "integer", ""), name=name, subject=subject)
    if done["result"] != "applied":
        raise ValueError(f"store {name}: {done['result']}")
    return definition


def read_definition(subject, name: str = "composition") -> dict:
    """the definition stored as the field `name` of an open subject (read by the core)"""
    return json.loads(_core.session_read_definition(subject, name))


def registered_bindings(subject, definition: dict, moving, transition) -> dict:
    """THE PLACEMENT ARITHMETIC, by the core: from a registration's transition (its 12 numbers, or the transition operator) and the volume it moved, the bindings
    `affine`, `placement_weights` and `placement_bias` of a run"""
    numbers = np.asarray(transition.array("values") if hasattr(transition, "array") else transition, np.float64).reshape(-1)[:12]
    return json.loads(_core.session_registered_bindings(subject, json.dumps(definition), moving, numbers.tolist()))


def stored_composition(subject, definition: dict, inputs: dict, bindings: dict | None = None) -> dict:
    """the composition ({fields, steps, held}) a definition describes, made by the core from the objects of the open `subject`, the fields a run gives (`inputs`: name ->
    Field) and its bindings (name -> number, list or array); check_fits, describe and execute take it as it is"""
    plain = {k: np.asarray(v).tolist() for k, v in (bindings or {}).items()}
    return _core.session_stored_composition(subject, json.dumps(definition), inputs, json.dumps(plain))


def describe_stored(subject, name: str, inputs: dict, moving: str | None = None, transition=None, bindings: dict | None = None) -> tuple[dict, dict, dict]:
    """a stored composition DESCRIBED by the core, not run: (the document an engine runs, the Operators' arrays by id, the values of the fields it reads by id).
    With `moving` (an input's name) and its registration `transition` (the operator or its 12 numbers) the placement bindings are made; `bindings` are added over them."""
    numbers = [] if transition is None else np.asarray(transition.array("values") if hasattr(transition, "array") else transition, np.float64).reshape(-1)[:12].tolist()
    plain = {k: np.asarray(v).tolist() for k, v in (bindings or {}).items()}
    document, arrays, values = _core.session_describe_stored_composition(subject, name, inputs, moving or "", numbers, json.dumps(plain))
    return json.loads(document), dict(arrays), dict(values)


def run(subject, name: str, inputs: dict, moving: str, transition) -> tuple[dict, dict]:
    """a stored composition RUN BY NAME in the core: (its held outputs by label, what the run measured) for the fields a run gives and the registration (its
    transition operator or its 12 numbers) of the input named `moving`"""
    numbers = np.asarray(transition.array("values") if hasattr(transition, "array") else transition, np.float64).reshape(-1)[:12]
    held, record = _core.session_run_stored_composition(subject, name, inputs, moving, numbers.tolist())
    return dict(held), json.loads(record)
