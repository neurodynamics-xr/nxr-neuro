"""A MODEL PACKAGE end to end, synthetic: a small computation (a stored channel map, an inline rectifier whose floor a run gives, a sum with a stored field) is
imported ONCE into a package of kind `model`, its composition kept as a stored definition, released, and then opened BY REFERENCE (name, version, hash) by a run that
reads the definition and executes it. The run imports neither torch nor any network package (guarded), refuses a wrong hash, and agrees with the composition run directly."""
import json
import sys

import numpy as np
import pytest
import nxr_neuro as nn
from nxr_neuro import compositions, operations


def _origins(path, names):
    path.write_text(json.dumps({n: {"source": "a synthetic model", "licence": "CC0", "attribution": "the test authors", "redistributable": False} for n in names}))
    return str(path)


def test_a_released_model_is_opened_by_reference_and_its_stored_composition_run(tmp_path, monkeypatch):
    work, shelf = tmp_path / "work", tmp_path / "shelf"
    nn.create.dataset(dataset=str(work))
    nn.create.subject(dataset=str(work), name="tiny", kind="model")
    session = nn.Session()
    assert session.open_subject(str(work), "tiny")["result"] == "applied"

    points = nn.Manifold.points(np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0]], float), "p", coordinate_system={"name": "scs", "unit": "m"})
    assert session.store(points, name="p", subject="tiny")["result"] == "applied"
    start = nn.Field.made(points, np.array([[1, -1], [2, -2], [3, -3]], np.float32), "start", "vector2", "")
    assert session.store(start, name="start", subject="tiny")["result"] == "applied"
    weights = np.array([[1.0, 0.5], [-0.5, 2.0]], np.float32)
    mix = nn.Operator.function("channel_map", points, points, {"relu": False}, {"weights": weights, "bias": np.array([0.25, -0.25], np.float32)}, "mix")
    assert session.store(mix, name="mix", subject="tiny")["result"] == "applied"

    subject = session.subject("tiny")
    mix, start = subject.operator("mix"), subject.field("start")
    image = nn.Field.made(subject.manifold("p"), np.array([[1, 2], [3, 4], [-5, 6]], np.float32), "image", "vector2", "")
    rectifier = nn.Operator.function("maximum", points, points, {"c": 0.5}, {}, "rectifier")
    plus = nn.Operator.function("add", points, points, {}, {}, "sum")
    composition = {"fields": [start, image],
                   "steps": [{"operator": mix, "inputs": {"x": image.id}, "output": "mixed"},
                             {"operator": rectifier, "inputs": {"x": "mixed"}, "output": "floored"},
                             {"operator": plus, "inputs": {"x": "floored", "y": start.id}, "output": "total"}],
                   "held": ["total"]}
    direct = np.asarray(operations.execute(composition)["total"].array("values"))
    definition = compositions.definition_of(composition, stored_fields={start.id: "start"}, inputs={image.id: "image"}, input_manifolds={},
                                            binds={"rectifier": {"params": {"c": "floor"}}})
    assert definition["inputs"] == ["image"] and [s["output"] for s in definition["steps"]] == ["mixed", "floored", "total"]
    compositions.store_definition(session, "tiny", definition, "composition")
    session.close_subject("tiny")

    package = work / "tiny.nxr.zarr"
    nn.complete.origins(package=str(package), roots=_origins(tmp_path / "roots.json", ["p", "start", "composition text", "composition", "objects"]))
    released = nn.release.template(package=str(package), name="tiny", template_version="1", released_by="test", into=str(shelf))
    assert released["folder"].endswith("tiny@1.nxr.zarr")

    # THE RUN: no network package, no PyTorch; the package opened by reference, nothing imported
    for name in ("torch", "nxr_mri"):
        monkeypatch.setitem(sys.modules, name, None)
    run = nn.Session()
    assert run.open_release("tiny", "1", "f" * 64, templates=[shelf])["result"].startswith("refused")      # a wrong hash
    assert run.open_release("tiny", "1", released["content_hash"], templates=[shelf])["result"] == "applied"
    opened = run.subject("tiny")
    read = compositions.read_definition(opened, "composition")
    assert read == definition
    given = nn.Field.made(opened.manifold("p"), np.array([[1, 2], [3, 4], [-5, 6]], np.float32), "image", "vector2", "")
    again = compositions.stored_composition(opened, read, {"image": given}, {"floor": 0.5})
    operations.check_fits(again)
    out = np.asarray(operations.execute(again)["total"].array("values"))
    assert np.allclose(out, direct)
    # DESCRIBED BY THE CORE (one entry for an engine that is not the C++ engine): the document, the operators' arrays by id, the values of the fields it reads
    document, arrays, values = compositions.describe_stored(opened, "composition", {"image": given}, bindings={"floor": 0.5})
    assert document["kind"] == "description" and [o["form"] for o in document["operators"]] == ["channel_map", "maximum", "add"]
    assert any(np.asarray(a).shape == (2, 2) for a in arrays.values())                          # the stored channel map's weights
    assert {given.id, opened.field("start").id} <= set(values) and np.allclose(values[given.id].reshape(3, 2), np.asarray(given.array("values")))
    with pytest.raises(ValueError):
        compositions.describe_stored(opened, "composition", {"image": given})                    # a binding the run does not give
    with pytest.raises(ValueError):
        compositions.stored_composition(opened, read, {"image": given}, {})                               # a binding the run does not give
    for name in ("torch", "nxr_mri"):
        with pytest.raises(ImportError):
            __import__(name)
