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
