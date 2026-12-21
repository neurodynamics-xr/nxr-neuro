"""The operations library read from Python (nxr_neuro.operations): the same declarations as the core's, looked up by id, family, toolbox and tag."""

import csv
import io

import pytest

from nxr_neuro import operations


def test_lookups_read_the_core_declarations():
    d0 = operations.get("L-D01")
    assert d0["family"] == "differential" and d0["toolbox"] == "exterior calculus" and d0["layer"] == 1 and d0["linear"]
    assert d0["from"]["cells"] == "0" and d0["to"]["cells"] == "1"
    assert any(f["basis"] == "cells" for f in d0["forms"])
    assert all(d["family"] == "differential" for d in operations.of_family("differential"))
    assert d0 in operations.of_toolbox("exterior calculus")
    assert operations.tagged("eigensolve")
    with pytest.raises(KeyError):
        operations.get("L-none")


def test_the_table_is_written_from_the_declarations():
    rows = list(csv.DictReader(io.StringIO(operations.table())))
    assert [r["op_id"] for r in rows] == [d["id"] for d in operations.all()]
    lists = operations.lists()
    assert {r["family"] for r in rows} <= set(lists["families"])
    assert {r["home_toolbox"] for r in rows} <= {name for name, _ in lists["toolboxes"]}


def test_execute_runs_a_formula_and_a_threshold_on_a_made_line():
    import numpy as np
    import nxr_neuro as nn
    from nxr_neuro import operations as ops
    clock = nn.Manifold.line(5, 0.5, unit="s", name="clock", dimension="time")
    square = nn.Operator.function("expression", clock, clock, {"expression": "time^2"})
    above = nn.Operator.function("threshold", clock, clock, {"low": 1.0})
    made = ops.execute({"steps": [{"operator": square, "output": "y"}, {"operator": above, "inputs": {"x": "y"}, "output": "s"}], "held": ["y", "s"]})
    assert np.allclose(np.asarray(made["y"].array("values")).ravel(), [0, 0.25, 1, 2.25, 4])
    assert list(np.asarray(made["s"].array("values"))) == [2, 3, 4]


def test_a_volumes_slice_is_a_restriction_run_as_a_gather():
    """Session.slice makes the slice's lines, its manifold (a product placed in mm) and a `restriction` operator; run, it gives direct indexing on every axis
    (the volume's last axis fastest, a slice's later axis fastest); the same parameters make the same ids; an axis the volume lacks is refused"""
    import numpy as np
    import nxr_neuro as nn
    from nxr_neuro import operations as ops
    volume = nn.Manifold.volume([4, 3, 5], np.array([[2, 0, 0, -10], [0, 3, 0, -20], [0, 0, 4, 5], [0, 0, 0, 1.0]]).ravel(), name="grid")
    cube = (100 * np.arange(4)[:, None, None] + 10 * np.arange(3)[None, :, None] + np.arange(5)[None, None, :]).astype(np.float32)
    field = nn.Field.made(volume, cube.ravel(), name="intensity")
    session = nn.Session()
    session.put_made(volume)
    session.put_made(field)
    for axis, name in enumerate("ijk"):
        index = cube.shape[axis] // 2
        made = session.slice(volume, name, index)["arguments"]["made"]
        plane = session.object(made["manifold"])
        assert plane.slice_of == {"volume": volume.id, "axis": name, "axis_position": axis, "index": index}
        assert plane.placement["unit"] == "mm" and plane.placement["normal"][axis] == [2, 3, 4][axis]
        out = ops.execute({"fields": [field], "steps": [{"operator": session.object(made["operator"]), "inputs": {"x": field.id}, "output": "slice"}], "held": ["slice"]})
        assert np.array_equal(np.asarray(out["slice"].array("values")).ravel(), np.take(cube, index, axis=axis).ravel())
        assert session.slice(volume, name, index)["arguments"]["made"] == made
    assert session.slice(volume, "w", 0)["result"].startswith("refused") and "not an axis" in session.slice(volume, "w", 0)["result"]
    assert "not a voxel of axis k" in session.slice(volume, "k", 5)["result"]


def test_search_and_coverage():
    found = operations.search("laplacian")
    assert found and found[0]["id"] == "L-E02"
    assert all(d["linear"] for d in operations.search(linear=True))
    on_graph = operations.search(from_="graph:0:", to="graph:0:")
    assert "L-E02" in [d["id"] for d in on_graph]
    assert operations.search("zzzz_no_such_word") == []
    rows = operations.coverage()
    assert len(rows) == len(operations.all())
    assert operations.engines()[0] == "C++"
    lacking = operations.search(lacks_engine="C++")
    on = operations.search(engine="C++")
    assert len(lacking) + len(on) == len(operations.all())
