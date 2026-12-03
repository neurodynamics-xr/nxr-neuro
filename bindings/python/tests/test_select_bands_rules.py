"""`select_bands --rule levels` and `--rule parts` from the Python face (synthetic meshes only): the grid is a required parameter (`grid`, e.g. `<surface> tiles`) and `bands`
carries the parts per hemisphere; a grid carried onto a subject (`<surface> tiles transfer`) records neither its piece area nor its levels' bands, and is refused saying so."""
import nxr_neuro as nn
import pytest

from test_group_roll_up import group_world, SURFACE, DEPTH

TEMPLATE = "@default_subject"


def band_set(D, subject, name):
    rows = [s for s in nn.list.selections(dataset=D, subject=subject)["rows"] if s["name"] == name]
    assert len(rows) == 1, name
    return rows[0]


def test_levels_and_parts_on_a_named_grid(tmp_path):
    D, _ = group_world(tmp_path)
    nn.run("select_bands", dataset=D, subject=TEMPLATE, rule="levels", surface=SURFACE, grid=f"{SURFACE} tiles", name="levels")
    assert len(band_set(D, TEMPLATE, "levels")["entries"]) == DEPTH + 1
    nn.run("select_bands", dataset=D, subject=TEMPLATE, rule="parts", surface=SURFACE, grid=f"{SURFACE} tiles", bands=["parts 2", "parts 8"],
           names=["coarse", "fine"], name="parts")
    assert [e["name"] for e in band_set(D, TEMPLATE, "parts")["entries"]] == ["coarse", "fine"]
    with pytest.raises(Exception, match="piece area"):
        nn.run("select_bands", dataset=D, subject="S1", rule="levels", surface=SURFACE, grid=f"{SURFACE} tiles transfer", name="levels")
