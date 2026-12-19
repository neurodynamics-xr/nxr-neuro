"""Object files through the Python face: a field saved with its manifold embedded and a selection saved with its manifold only named, opened again from
the files, the folder's index read from attributes alone."""
import numpy as np
import pytest

import nxr_neuro as nn


def _surface():
    session = nn.Session()
    made = session.parametric({"icosahedral": {"subdivisions": 1}}, ["x", "y", "z"], None, "ball")
    return session.object(made["arguments"]["made"]["surface"])


def test_save_open_and_folder(tmp_path):
    ball = _surface()
    height = nn.Field.made(ball, np.asarray(ball.array("positions"), np.float64).reshape(-1, 3)[:, 2].astype(np.float32), "height")
    cap = nn.StoredSelection.cells(ball, np.array([0, 1, 2], np.int32), 0, "cap")
    nn.save_object(ball, str(tmp_path / "ball.manifold.zarr"), labels={"subject": "s1"})
    nn.save_object(height, str(tmp_path / "height.field.zarr"), embed=True)
    nn.save_object(cap, str(tmp_path / "cap.selection.zarr"), embed=False)

    folder = nn.open_object_folder(str(tmp_path))
    assert sorted(r["class"] for r in folder.rows()) == ["field", "manifold", "selection"]
    assert [r["name"] for r in folder.list("manifold", {"subject": "s1"})] == ["ball"]
    opened = folder.open_object("cap")
    assert opened.manifold.id == ball.id                          # named only: found beside it
    assert folder.open_object("height").manifold.id == ball.id    # embedded: the same instance
    assert opened.array_source("values")["shape"] == [3]

    alone = nn.open_object(str(tmp_path / "height.field.zarr"))
    assert alone.properties()["value_type"] == "scalar"
    with pytest.raises(Exception):
        nn.save_object(height, str(tmp_path / "height.field.zarr"))   # an existing file is refused without replace


def test_folder_find_and_session_open_file(tmp_path):
    ball = _surface()
    cap = nn.StoredSelection.cells(ball, np.array([0, 1, 2], np.int32), 0, "cap")
    nn.save_object(ball, str(tmp_path / "ball.manifold.zarr"))
    nn.save_object(cap, str(tmp_path / "cap.selection.zarr"), embed=False)

    folder = nn.open_object_folder(str(tmp_path))
    by_name = folder.find("cap")
    assert by_name["class"] == "selection" and by_name["name"] == "cap"
    assert folder.find(by_name["id"]) == by_name                  # by id: the same row
    assert folder.find("no such object") is None

    session = nn.Session()
    with pytest.raises(Exception):
        session.open_file(tmp_path / "cap.selection.zarr")        # one file whose manifold is only named: refused, saying so
    opened = session.open_file(tmp_path)                          # a folder: every object file of it, what each relates to found beside it
    assert sorted(o.name for o in opened) == ["ball", "cap"]
    cap_opened = next(o for o in opened if o.name == "cap")
    assert session.object(cap_opened.id).manifold.id == ball.id
