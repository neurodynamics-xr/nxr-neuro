"""A BAND SET, SPANS ON A LINE AND A PARTITION AS FACTORS OF `select_product` (synthetic data only): band x tile, band x window, window x tile x band as ONE
selection each, coded mixed radix with the first factor fastest, and a time factor's level coupled to a stored band set's member by name."""
import numpy as np
import nxr_neuro as nn
import pytest

from test_group_roll_up import add_surfaces, SURFACE

CHANNELS, SFREQ, SECONDS = 3, 100.0, 40.0


@pytest.fixture()
def world(tmp_path):
    D = nn._core._synthetic_dataset(str(tmp_path), "demo", "S1", "rest", CHANNELS, SFREQ, SECONDS)
    surface = add_surfaces(D, "S1", 1.0)
    labels = (surface[:, 0] > 0).astype(np.int32)                                # a partition of the surface: two halves
    nn.add.selection(dataset=D, subject="S1", name="halves", type="set", manifold=SURFACE, members=labels, entries=["left", "right"])
    nn.run("select_bands", dataset=D, subject="S1", rule="frequency", bands=["2-4 Hz", "5-7 Hz", "8-12 Hz"], names=["d", "t", "a"], name="b3")
    time_line = [m["name"] for m in nn.list.manifolds(dataset=D, subject="S1")["rows"] if m["kind"] == "line" and m["name"].startswith("rest")][0]
    nn.add.selection(dataset=D, subject="S1", name="win spans", type="spans", manifold=time_line, spans=np.array([[0, .5, 0], [1, 1.5, 1], [2, 2.5, 2]]))
    nn.run("select_time_grid", dataset=D, subject="S1", recording="rest", rule="tiles", duration="1 s", all=True)
    return D


def product(D, name):
    rows = [s for s in nn.list.selections(dataset=D, subject="S1")["rows"] if s["name"] == name]
    assert len(rows) == 1, name
    return rows[0]


def members(row):
    return row.get("members") or row["provenance"]["producer"].get("n_members")


def test_band_x_tile_is_one_selection(world):
    nn.run("select_product", dataset=world, subject="S1", all=True, tiles="halves", band_set="b3", kernels="bands", name="halves x bands")
    assert members(product(world, "halves x bands")) == 2 * 3


def test_band_x_window_and_window_x_tile_x_band(world):
    nn.run("select_product", dataset=world, subject="S1", all=True, recording="rest", time_grid="win spans", band_set="b3", kernels="bands", name="windows x bands")
    assert members(product(world, "windows x bands")) == 3 * 3
    nn.run("select_product", dataset=world, subject="S1", all=True, recording="rest", time_grid="win spans", tiles="halves", band_set="b3", kernels="bands", name="cells")
    assert members(product(world, "cells")) == 3 * 2 * 3


def test_window_x_tile_with_a_partition(world):
    nn.run("select_product", dataset=world, subject="S1", all=True, recording="rest", surface=SURFACE, time_grid="win spans", tiles="halves", name="halves x windows")
    assert members(product(world, "halves x windows")) == 2 * 3


def test_a_stored_band_couples_a_time_factor_by_name(world):
    """The band "a" is found by name among the stored set's members; a single time grid has no levels to set, so the coupling is refused for that reason."""
    grid = [s["name"] for s in nn.list.selections(dataset=world, subject="S1")["rows"] if "tiles" in s["name"] and "rest" in s["name"]][0]
    with pytest.raises(nn.InvalidArgumentError) as why:
        nn.run("select_product", dataset=world, subject="S1", all=True, recording="rest", surface=SURFACE, tiles="halves", time_grid=grid, band_set="b3",
               couple=[{"factor": 1, "band": "a"}], name="coupled")
    assert "not a member" not in str(why.value) and "ladder" in str(why.value)
