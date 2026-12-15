"""The classes, step 1 (io/include/nxr/io/classes/classes.h) through the binding: Dataset, Subject, Manifold, Field, Selection, Operator over a synthetic dataset, read
only. Properties and relations by name, one Python object per stored thing (`a is b`), a manifold made by a product (`made_by`, `product`, `factor`) and the refusals."""

import numpy as np
import pytest

import nxr_neuro as nn


@pytest.fixture
def demo(tmp_path):
    ds = tmp_path / "demo"
    nn.create.dataset(dataset=ds)
    nn.create.subject(dataset=ds, name="S1")
    nn.add.points(dataset=ds, subject="S1", name="sensors", positions=np.eye(4, 3))
    nn.add.line(dataset=ds, subject="S1", name="clock", n=10, spacing=0.01, unit="s")
    nn.add.product(dataset=ds, subject="S1", name="sensors x clock", factors=["sensors", "clock"])
    nn.add.field(dataset=ds, subject="S1", name="gain", manifold="sensors", values=np.arange(4.0))
    nn.add.field(dataset=ds, subject="S1", name="scaled", manifold="sensors", values=2 * np.arange(4.0), derived_from="gain")
    nn.add.selection(dataset=ds, subject="S1", name="halves", manifold="sensors", type="partition", members=np.array([0, 0, 1, 1], np.int32),
                     entries=["front", "back"])
    nn.add.operator(dataset=ds, subject="S1", name="mix", from_manifold="sensors", to_manifold="sensors", values=np.eye(4))
    return ds


def test_classes_properties_relations_and_identity(demo):
    d = nn.open_dataset(demo)
    assert isinstance(d, nn.Dataset) and d.name == "demo" and d.folder == demo
    s = d.subject("S1")
    assert isinstance(s, nn.Subject) and s is d.subject(s.id) and s is d.subjects()[0] and s.dataset is d and s.template is None
    sensors = s.manifold("sensors")
    assert sensors is s.manifold(sensors.id) and sensors.subject is s
    assert sensors.kind == "points" and sensors.n_vertices == 4 and sensors.cells(0) == 4 and sensors.made_by is None
    clock = s.manifold("clock")
    assert (clock.form, clock.spacing, clock.unit, clock.rank) == ("closed_form", 0.01, "s", 1)
    gain, scaled = s.field("gain"), s.field("scaled")
    assert gain.manifold is sensors and scaled.derived_from is gain and gain.of_field is None
    assert gain.value_type == "scalar" and "chunk_shape" in gain.properties() and set(gain.relations()) >= {"manifold", "derived_from"}
    halves = s.selection("halves")
    assert isinstance(halves, nn.Selection) and halves.manifold is sensors and isinstance(halves.dictionary, dict) and halves.made_by is None
    mix = s.operator("mix")
    assert mix.from_manifold is sensors and mix.to_manifold is sensors and mix.n_rows == 4
    assert [m.name for m in s.manifolds()] == sorted(["sensors", "clock", "sensors x clock"])


def test_product_is_an_operation(demo):
    s = nn.open_dataset(demo).subject("S1")
    sensors, clock, both = s.manifold("sensors"), s.manifold("clock"), s.manifold("sensors x clock")
    assert both.kind is None   # how it was made, never a kind
    assert both.made_by["operation"] == "product" and both.made_by["of"][0] is sensors and both.made_by["of"][1] is clock
    assert nn.product(sensors, clock) is both and nn.factor(both) == [sensors, clock]
    reversed_ = nn.product(clock, sensors)   # the order is the product's: none stored in this order, so a MADE product (runtime, no row)
    assert not reversed_.stored and reversed_ is not both and reversed_.made_by["of"][0] is clock
    with pytest.raises(nn.InvalidArgumentError):
        nn.factor(sensors)


def test_refusals_and_one_database(demo, tmp_path):
    d = nn.open_dataset(demo)
    with pytest.raises(nn.NotFound):
        d.subject("nobody")
    with pytest.raises(nn.NotFound):
        d.subject("S1").field("nothing")
    with pytest.raises(nn.NotFound):
        nn.open_dataset(tmp_path / "nowhere")
    one = nn._core._synthetic_dataset(str(tmp_path / "store"), "demo", "S1", "rest", 3, 100.0, 4.0)
    s = nn.open_dataset(one).subject("S1")
    assert s.dataset.name == "demo" and s.field("rest").manifold.made_by is not None   # a recording lies on a manifold made by a product
    assert len(s.selection("sensors_names").array("values")) == 3   # an array of a one-database dataset is read (#352: it never returned)


def test_two_opens_are_one_subject(demo, tmp_path):
    # two opens of a dataset give two Subject objects of ONE subject: an operator or a product between their manifolds is made (it was refused)
    sensors = nn.open_dataset(demo).subject("S1").manifold("sensors")
    clock = nn.open_dataset(demo).subject("S1").manifold("clock")
    assert sensors.subject is not clock.subject and sensors.subject.id == clock.subject.id
    assert nn.Operator.made(sensors, clock, np.ones((10, 4), np.float32), "spread").n_rows == 10
    assert nn.product(sensors, clock).made_by["of"][1] is clock
    other = tmp_path / "other"                                                   # another subject is still refused
    nn.create.dataset(dataset=other)
    nn.create.subject(dataset=other, name="S2")
    nn.add.line(dataset=other, subject="S2", name="clock", n=10, spacing=0.01, unit="s")
    with pytest.raises(nn.InvalidArgumentError, match="lie in one subject"):
        nn.Operator.made(sensors, nn.open_dataset(other).subject("S2").manifold("clock"), np.ones((10, 4), np.float32), "spread")


def test_cell_keys_are_properties(demo):
    s = nn.open_dataset(demo).subject("S1")
    gain, mix = s.field("gain"), s.operator("mix")
    assert gain.cells == {"key": "0", "parts": [{"rank": 0, "dual": False}], "stacked": False} and gain.n_values == 4
    assert s.selection("halves").cell_parts["key"] == "0"
    assert mix.from_cells["stacked"] is False and mix.n_from_values == 4 and mix.n_to_values == 4
