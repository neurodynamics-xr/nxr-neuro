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

__all__ = ["definition_of", "store_definition", "read_definition", "stored_composition"]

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
    """the definition stored as the field `name` of an open subject"""
    codes = np.asarray(subject.field(name).array("values")).reshape(-1).astype(np.uint8)
    definition = json.loads(codes.tobytes().decode("utf-8"))
    if definition.get("kind") != "composition" or definition.get("version") != VERSION:
        raise ValueError(f"field {name!r} is not a composition definition of version {VERSION}")
    return definition


def _bound(value, bindings: dict):
    if isinstance(value, dict) and "$bind" in value:
        if value["$bind"] not in bindings:
            raise ValueError(f"the run gives no binding {value['$bind']!r}")
        return bindings[value["$bind"]]
    return value


def stored_composition(subject, definition: dict, inputs: dict, bindings: dict | None = None) -> dict:
    """the composition ({fields, steps, held}) a definition describes, made from the objects of the open `subject`, the fields a run gives (`inputs`: name -> Field)
    and its bindings (name -> number, list or array); check_fits, describe and execute take it as it is"""
    from . import Manifold, Operator

    bindings = bindings or {}
    missing = [n for n in definition["inputs"] if n not in inputs]
    if missing:
        raise ValueError(f"the definition needs the input fields {missing}")
    made_points: dict[str, object] = {}

    def manifold(spec: dict):
        if "stored" in spec:
            return subject.manifold(spec["stored"])
        if "input" in spec:
            return inputs[spec["input"]].manifold
        key = json.dumps(spec["points"])
        if key not in made_points:
            made_points[key] = Manifold.points(np.asarray(spec["points"], np.float64), "points")
        return made_points[key]

    operators = {}
    for key, spec in definition["operators"].items():
        if "stored" in spec:
            operators[key] = subject.operator(spec["stored"])
        else:
            params = {k: _bound(v, bindings) for k, v in spec["params"].items()}
            arrays = {r: np.asarray(_bound(v, bindings), np.float32) for r, v in spec["arrays"].items()}
            operators[key] = Operator.function(spec["form"], manifold(spec["from"]), manifold(spec["to"]), params, arrays, spec["name"])
    fields: dict[str, object] = {}

    def ref(text: str) -> str:
        kind, _, name = text.partition(":")
        if kind == "step":
            return name
        if kind == "input":
            fields[inputs[name].id] = inputs[name]
            return inputs[name].id
        field = subject.field(name)
        fields[field.id] = field
        return field.id

    steps = [{"operator": operators[s["operator"]], "inputs": {role: ref(r) for role, r in s["inputs"].items()}, "output": s["output"], "name": s["output"]}
             for s in definition["steps"]]
    return {"fields": list(fields.values()), "steps": steps, "held": list(definition["held"])}
