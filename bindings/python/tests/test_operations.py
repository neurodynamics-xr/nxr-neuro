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
