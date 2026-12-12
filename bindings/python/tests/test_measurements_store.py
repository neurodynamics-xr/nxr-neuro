"""Made measurements stored by the session write what `add measurements` writes: the same rows (declaration, producer, author, program, rows' manifold,
replace) and the same arrays, whole and in pieces."""

import sqlite3

import numpy as np
import pytest

import nxr_neuro as nn

VOLATILE = {"id", "created_utc", "modified_utc", "computed_utc", "selection_id", "of_field_id", "rows_manifold_id", "subject_id", "manifold_id",
            "dataset_id", "datastore_id", "acquisition_id", "field_id", "package_id", "declared_utc"}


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


def rows(folder):
    """every row of the subject's measurement and declaration tables, ids and times left out; and the stored arrays by path"""
    db = next(folder.rglob("subject.sqlite"))
    c = sqlite3.connect(db)
    c.row_factory = sqlite3.Row
    out = {}
    for table in ("selection_measurement", "measure_declaration"):
        out[table] = sorted(str({k: r[k] for k in r.keys() if k not in VOLATILE}) for r in c.execute(f"select * from {table}"))
    s = nn.open_dataset(folder).subject("S1")
    sel = s.selection("halves")
    for m in ("whole", "array", "big"):
        x = s.measurements(sel, m, *((s.field("gain"), s.manifold("modes")) if m != "whole" else ()))
        out[m] = (x.values.dtype.str, x.values.tolist())
    return out


def test_the_store_writes_what_add_measurements_writes(tmp_path):
    whole = np.array([1.5, 2.5])
    array = np.arange(10.0).reshape(2, 5)
    big = np.arange(2 * 5, dtype=np.float32).reshape(2, 5)
    producer = {"nxr": "1", "module": "m", "n": np.int64(3)}

    face = made_dataset(tmp_path / "face")
    common = dict(dataset=face, subject="S1", selection="halves", by="author x", producer={"nxr": "1", "module": "m", "n": 3})
    nn.add.measurements(measure={"whole": whole}, declare=[dict(name="whole", merge="sum", form="member", unit="u")], unit="u", **common)
    nn.add.measurements(measure={"array": array}, declare=[dict(name="array", merge="none", unit="u")], unit="u", field="gain", rows_on="modes", **common)
    nn.add.measurements(measure={"array": -array}, declare=[dict(name="array", merge="none", unit="u")], unit="u", field="gain", rows_on="others", **common)
    w = nn.add.measurements(begin=True, measure=["big"], shape=[2, 5], dtype="float32", declare=[dict(name="big", merge="max")], field="gain",
                            rows_on="modes", **common)["write"]
    nn.add.measurements(dataset=face, subject="S1", append=True, write=w, values=big[:1], region=[[0, 1], [0, 5]])
    nn.add.measurements(dataset=face, subject="S1", append=True, write=w, values=big[1:], region=[[1, 2], [0, 5]])
    nn.add.measurements(dataset=face, subject="S1", commit=True, write=w)

    made = made_dataset(tmp_path / "made")
    s = nn.open_dataset(made).subject("S1")
    sel, gain, modes, others = s.selection("halves"), s.field("gain"), s.manifold("modes"), s.manifold("others")
    session = nn.Session()
    session.open_subject(made, "S1")
    each = dict(by="author x", producer=producer)
    for m in (nn.Measurements.made(sel, "whole", np.arange(2), whole, unit="u", merge="sum", form="member", **each),
              nn.Measurements.made(sel, "array", np.arange(2), array, unit="u", field=gain, merge="none", rows_on=modes, **each),
              nn.Measurements.made(sel, "array", np.arange(2), -array, unit="u", field=gain, merge="none", rows_on=others, **each),   # one measure on two manifolds' rows
              nn.Measurements.made(sel, "big", np.arange(2), big, field=gain, merge="max", rows_on=modes, piece_bytes=20, **each)):
        assert session.store(m)["result"] == "applied", m.property("measure")
    want = rows(face)
    assert len(want["selection_measurement"]) == 4 and len(want["measure_declaration"]) == 3 and rows(made) == want

    again = nn.Measurements.made(sel, "whole", np.arange(2), 2 * whole, unit="u", merge="sum", form="member", replace=True, **each)
    assert session.store(again)["result"] == "applied"
    assert nn.open_dataset(made).subject("S1").measurements(sel, "whole").values.tolist() == (2 * whole).tolist()
    with pytest.raises(nn.InvalidArgumentError):
        nn.Measurements.made(sel, "whole", np.arange(2), whole, merge="sum", rows_on=modes)   # rows_on is for an array a member
