"""LISTING A SUBJECT'S OBJECTS READS ROWS ONLY (an object from attributes, never from arrays): a stored operator's properties and the shape and dtype of each of its
arrays come from the package's rows. Every array file of the package is made unreadable after the subject is stored (a folder in its place, which no process opens
as a file, whatever its permissions: the wheels' Linux tests run as root); listing still answers, and reading a value still needs the file (the array is opened only then).
Every operator's weights are nonzero, so each has a chunk file (a chunk equal to the fill value is not written, and reading it opens nothing). Synthetic."""
import os
import sqlite3
from pathlib import Path

import numpy as np
import pytest
import nxr_neuro as nn


def _unreadable(package: Path, aside: Path):
    """every array file of the package moved to `aside` and a folder left in its place; returns what to restore"""
    paths = [r[0] for r in sqlite3.connect(package / "store.sqlite").execute("SELECT path FROM array WHERE path IS NOT NULL")]
    changed = []
    for rel in paths:
        for root, dirs, files in os.walk(package / rel):
            for name in files:
                f = Path(root) / name
                kept = aside / str(len(changed))
                f.rename(kept)
                f.mkdir()
                changed.append((f, kept))
    return changed


def test_listing_operators_and_their_arrays_opens_no_array(tmp_path):
    work = tmp_path / "work"
    nn.create.dataset(dataset=str(work))
    nn.create.subject(dataset=str(work), name="tiny", kind="model")
    session = nn.Session()
    assert session.open_subject(str(work), "tiny")["result"] == "applied"
    points = nn.Manifold.points(np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0]], float), "p", coordinate_system={"name": "scs", "unit": "m"})
    assert session.store(points, name="p", subject="tiny")["result"] == "applied"
    for k in range(5):
        mix = nn.Operator.function("channel_map", points, points, {"relu": False},
                                   {"weights": np.full((2, 2), k + 1, np.float32), "bias": np.zeros(2, np.float32)}, f"mix {k}")
        assert session.store(mix, name=f"mix {k}", subject="tiny")["result"] == "applied"
    session.close_subject("tiny")

    package = work / "tiny.nxr.zarr"
    aside = tmp_path / "aside"
    aside.mkdir()
    changed = _unreadable(package, aside)
    try:
        assert changed
        subject = nn.open_dataset(str(work)).subject("tiny")
        operators = list(subject.operators())
        assert len(operators) == 5
        for o in operators:
            assert o.properties()["form"] == "channel_map"
            assert sorted(o.array_names()) == ["bias", "weights"]
            assert o.array_source("weights")["shape"] == [2, 2] and o.array_source("weights")["dtype"] == "float32"
            assert o.array_source("bias")["shape"] == [2]
            with pytest.raises(Exception):   # a value needs the array's file
                o.array("weights")
    finally:
        for f, kept in changed:
            f.rmdir()
            kept.rename(f)
    again = nn.open_dataset(str(work)).subject("tiny").operator("mix 3")
    assert np.all(np.asarray(again.array("weights")) == 4)
