"""Measurements of a selection's parts are FIELDS on those parts: what `add measurements` writes is read back as a field on the partition's lookup
table (and the rows' manifold), addressed by its key; a field made on the parts is stored by the session as any field is."""

import numpy as np
import pytest

import nxr_neuro as nn


def made_dataset(folder):
    nn.create.dataset(dataset=folder)
    nn.create.subject(dataset=folder, name="S1")
    nn.add.points(dataset=folder, subject="S1", name="sensors", positions=np.eye(4, 3))
    nn.add.points(dataset=folder, subject="S1", name="modes", positions=np.eye(5, 3))
    nn.add.points(dataset=folder, subject="S1", name="others", positions=np.eye(5, 3))
    nn.add.field(dataset=folder, subject="S1", name="gain", manifold="sensors", values=np.arange(4.0))
    nn.add.selection(dataset=folder, subject="S1", name="halves", manifold="sensors", type="partition", members=np.array([0, 0, 1, 1], np.int32),
                     entries=["front", "back"])
    return folder


def test_measurements_are_fields_on_the_parts(tmp_path):
    whole = np.array([1.5, 2.5])
    array = np.arange(10.0).reshape(2, 5)
    folder = made_dataset(tmp_path / "d")
    common = dict(dataset=folder, subject="S1", selection="halves", by="author x")
    nn.add.measurements(measure={"whole": whole}, declare=[dict(name="whole", merge="sum", form="member", unit="u")], unit="u", **common)
    nn.add.measurements(measure={"array": array}, declare=[dict(name="array", merge="none", unit="u")], unit="u", field="gain", rows_on="modes", **common)
    nn.add.measurements(measure={"array": -array}, declare=[dict(name="array", merge="none", unit="u")], unit="u", field="gain", rows_on="others", **common)

    s = nn.open_dataset(folder).subject("S1")
    sel, gain, modes = s.selection("halves"), s.field("gain"), s.manifold("modes")
    halves = s.field(sel.id)                                  # the partition: an integer field into its lookup table
    parts = halves.parts
    assert halves.value_type == "integer" and parts.names == ["front", "back"]

    w = s.measurements(sel, "whole")
    assert isinstance(w, nn.Field) and w.id == f"{sel.id}/whole" and w.unit == "u" and w.factors == [parts.id]
    assert np.asarray(w.values).reshape(-1).tolist() == whole.tolist()
    a = s.measurements(sel, "array", gain, modes)
    assert a.id == f"{sel.id}/array/{gain.id}/{modes.id}" and a.factors == [modes.id, parts.id]
    assert np.array_equal(np.asarray(a.values).reshape(5, 2).T, array)   # [rows x parts]: the first factor slowest
    with pytest.raises(nn.Error):
        s.measurements(sel, "array", gain)                    # stored on two manifolds' rows: name the rows
    with pytest.raises(nn.Error):
        s.measurements(sel, "absent")

    # a field made on the parts (one value a part), stored by the session under its id and read back
    session = nn.Session()
    session.open_subject(folder, "S1")
    made = nn.Field.made(parts, np.array([3.0, 4.0]), name="halves/made", unit="u")
    assert session.store(made)["result"] == "applied"
    back = nn.open_dataset(folder).subject("S1").field(made.id)
    assert back.factors == [parts.id] and np.asarray(back.values).reshape(-1).tolist() == [3.0, 4.0]
