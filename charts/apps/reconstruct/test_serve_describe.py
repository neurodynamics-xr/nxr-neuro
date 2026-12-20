"""The app's server describes a stored composition for an engine in the page (synthetic): the core reads the definition, makes the composition with the run's
bindings, checks and describes it; the page reads every array and input field the description names by id, and a field it computed comes back as a made field
on the manifold it names.  python -m pytest test_serve_describe.py"""
import sys
from pathlib import Path

import numpy as np
import pytest
import nxr_neuro as nn
from nxr_neuro import compositions, operations

sys.path.insert(0, str(Path(__file__).parent))
import serve  # noqa: E402


@pytest.fixture()
def app(tmp_path):
    """a model package holding a stored composition: a stored channel map with a bias, a rectifier whose floor a run gives, a sum with a stored field"""
    work = tmp_path / "work"
    nn.create.dataset(dataset=str(work))
    nn.create.subject(dataset=str(work), name="tiny", kind="model")
    app = serve.App(work, [], None, [])
    session = app.session
    assert session.open_subject(str(work), "tiny")["result"] == "applied"
    points = nn.Manifold.points(np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0]], float), "p", coordinate_system={"name": "scs", "unit": "m"})
    assert session.store(points, name="p", subject="tiny")["result"] == "applied"
    start = nn.Field.made(points, np.array([[1, -1], [2, -2], [3, -3]], np.float32), "start", "vector2", "")
    assert session.store(start, name="start", subject="tiny")["result"] == "applied"
    mix = nn.Operator.function("channel_map", points, points, {"relu": False}, {"weights": np.array([[1.0, 0.5], [-0.5, 2.0]], np.float32),
                                                                             "bias": np.array([0.25, -0.25], np.float32)}, "mix")
    assert session.store(mix, name="mix", subject="tiny")["result"] == "applied"
    subject = session.subject("tiny")
    image = nn.Field.made(subject.manifold("p"), np.array([[1, 2], [3, 4], [-5, 6]], np.float32), "image", "vector2", "")
    composition = {"fields": [subject.field("start"), image],
                   "steps": [{"operator": subject.operator("mix"), "inputs": {"x": image.id}, "output": "mixed"},
                             {"operator": nn.Operator.function("maximum", points, points, {"c": 0.5}, {}, "rectifier"), "inputs": {"x": "mixed"}, "output": "floored"},
                             {"operator": nn.Operator.function("add", points, points, {}, {}, "sum"), "inputs": {"x": "floored", "y": subject.field("start").id}, "output": "total"}],
                   "held": ["total"]}
    app.expected = np.asarray(operations.execute(composition)["total"].array("values"))
    definition = compositions.definition_of(composition, stored_fields={subject.field("start").id: "start"}, inputs={image.id: "image"}, input_manifolds={},
                                            binds={"rectifier": {"params": {"c": "floor"}}})
    compositions.store_definition(session, "tiny", definition, "composition")
    given = nn.Field.made(subject.manifold("p"), np.array([[1, 2], [3, 4], [-5, 6]], np.float32), "image", "vector2", "")
    session.put_made(given)
    app.given = given
    return app


def test_a_stored_composition_is_described_and_its_values_served_by_id(app):
    out = app.describe_stored({"subject": "tiny", "composition": "composition", "inputs": {"image": app.given.id}, "bindings": {"floor": 0.5}})
    document = out["description"]
    assert document["kind"] == "description" and len(document["held"]) == 1
    assert [o["form"] for o in document["operators"]] == ["channel_map", "maximum", "add"]
    assert next(o for o in document["operators"] if o["form"] == "maximum")["params"]["c"] == 0.5          # the run's binding, in the description
    named = {a["id"] for a in document["arrays"]}
    assert {a["id"] for a in out["arrays"]} == named                                                       # every array the description names is served
    start = app.session.subject("tiny").field("start")
    # the input fields, by the ids the description uses: the field the run gives and the stored field the definition reads, with their values
    assert sorted(i["id"] for i in out["inputs"]) == sorted([app.given.id, start.id])
    assert np.array_equal(app.described_values(out["key"], app.given.id), np.array([1, 2, 3, 4, -5, 6], np.float32))
    assert np.array_equal(app.described_values(out["key"], start.id), np.array([1, -1, 2, -2, 3, -3], np.float32))
    for a in out["arrays"]:
        assert app.described_values(out["key"], a["id"]).dtype in (np.float32, np.int32)
    held = document["held"][0]
    made = app.field_from_values(next(f for f in document["fields"] if f["id"] == held)["manifold"]["id"], "total from the page", 2, "vector2",
                                 app.expected.astype(np.float32).tobytes())
    assert app.session.object(made.id) is not None
    assert np.allclose(np.asarray(made.array("values")), app.expected)
    with pytest.raises(ValueError):
        app.field_from_values(made.manifold.id, "uneven", 4, "scalar", np.zeros(6, np.float32).tobytes())
    assert app.named("tiny", "field", "start")["id"] == start.id and app.named("tiny", "operator", "mix")["class"] == "operator"   # one object by name
    with pytest.raises(ValueError):
        app.named("tiny", "statistic", "start")
    app.described.pop(out["key"])
    with pytest.raises(KeyError):
        app.described_values(out["key"], app.given.id)


def test_a_binding_the_run_does_not_give_is_refused(app):
    with pytest.raises(ValueError):
        app.describe_stored({"subject": "tiny", "composition": "composition", "inputs": {"image": app.given.id}})


def test_values_and_surfaces_brought_back_under_derived_ids_are_found_again(app):
    """the page's values come back under the id the native run gives them (a derivation), and a surface made from a field's rows under an id derived from its
    arguments: the second time, the objects already in play are returned, so what was made from them is found, not made again"""
    out = app.describe_stored({"subject": "tiny", "composition": "composition", "inputs": {"image": app.given.id}, "bindings": {"floor": 0.5}, "outputs": ["total"]})
    assert out["made"] == {}   # the page's own bindings: no derivation names them, no derived id
    ids = app.session.propose("run_stored_composition", subject="tiny", composition="composition", inputs={"image": app.given.id}, moving="image", transition="t",
                              outputs=["total"])["arguments"]["made"]
    assert ids == app.session.propose("run_stored_composition", subject="tiny", composition="composition", inputs={"image": app.given.id}, moving="image",
                                      transition="t", outputs=["total"])["arguments"]["made"]   # the same recipe, the same id
    points = app.session.subject("tiny").manifold("p")
    values = np.arange(6, dtype=np.float32).tobytes()
    first = app.field_from_values(points.id, "total from the page", 2, "vector2", values, ids["total"])
    assert first.id == ids["total"] and app.session.object(ids["total"]) is not None
    again = app.field_from_values(points.id, "total from the page", 2, "vector2", values, ids["total"])
    assert again.id == first.id
    assert app.field_from_values(points.id, "total from the page", 2, "vector2", values).id != first.id   # no id given: a new one, as before
    triangle = nn.Manifold.surface(np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0]], float), np.array([[0, 1, 2]], np.int32), "triangle")
    app.session.put_made(triangle)
    corners = nn.Field.made(points, np.array([[0, 0, 0], [2, 0, 0], [0, 2, 0], [0, 0, 3]], np.float32)[:3], "corners", "vector3", "")
    app.session.put_made(corners)
    body = {"name": "half", "positions": corners.id, "start": 0, "stop": 3, "faces": triangle.id, "coordinate_system": None}
    surface = app.surface_from_rows(body)
    assert app.surface_from_rows(body).id == surface.id
    assert app.surface_from_rows({**body, "name": "other"}).id != surface.id
    assert np.allclose(np.asarray(surface.array("positions")), [[0, 0, 0], [2, 0, 0], [0, 2, 0]])
