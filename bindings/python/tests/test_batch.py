"""A batch of writes (`with nn.open(D, mode="write") as d, d.batch():`): many writes in one transaction, the package's record, content hash and catalogue entry refreshed
once at the end; reads in the batch see its writes; an exception rolls its rows back. Also: a NaN scalar measurement writes no row (#307); a band-profile kernel set through
the `select_kernels` definition and named bands through `select_bands` (#308). Synthetic data only: a dataset made here, an icosahedron."""

import numpy as np
import pytest

import nxr_neuro as nn


def icosahedron(radius=0.05):
    t = (1 + 5 ** 0.5) / 2
    v = np.array([[-1, t, 0], [1, t, 0], [-1, -t, 0], [1, -t, 0], [0, -1, t], [0, 1, t], [0, -1, -t], [0, 1, -t], [t, 0, -1], [t, 0, 1], [-t, 0, -1], [-t, 0, 1]], float)
    f = np.array([[0, 11, 5], [0, 5, 1], [0, 1, 7], [0, 7, 10], [0, 10, 11], [1, 5, 9], [5, 11, 4], [11, 10, 2], [10, 7, 6], [7, 1, 8], [3, 9, 4], [3, 4, 2], [3, 2, 6],
                  [3, 6, 8], [3, 8, 9], [4, 9, 5], [2, 4, 11], [6, 2, 10], [8, 6, 7], [9, 8, 1]], np.int32)
    return v * radius / np.linalg.norm(v[0]), f


def entry_hash(ds, name):
    return next(s["content_hash"] for s in nn.list.subjects(dataset=str(ds))["subjects"] if s["name"] == name)


def package_hash(ds, name):
    return nn.show.package(package=str(ds / f"{name}.nxr.zarr"))["record"]["content_hash"]


@pytest.fixture
def member(tmp_path):
    ds = tmp_path / "study"
    nn.create.dataset(dataset=str(ds))
    nn.create.subject(dataset=str(ds), name="S1")
    v, f = icosahedron()
    nn.add.surface(dataset=str(ds), subject="S1", name="cortex", vertices=v, faces=f, primary=True)
    return ds


def statistic(d, name, values, **kw):
    return nn.add.statistic(dataset=d, subject="S1", name=name, measure="power_density", method="welch", axes=["channel:cortex"], values=values, **kw)


def test_a_batch_writes_once_and_reads_what_it_wrote(member):
    ds, d = member, str(member)
    before = entry_hash(ds, "S1")
    with nn.open(d, mode="write") as h:
        with h.batch():
            for k in range(5):
                h.add.statistic(subject="S1", name=f"s{k}", measure="power_density", method="welch", axes=["channel:cortex"], values=np.full(12, float(k)))
            statistic(d, "module_level", np.arange(12.0))                     # a module-level call on the dataset goes through the batch
            nn.add.points(dataset=d, subject="S1", name="axis4", positions=np.arange(4.0))
            # what the batch wrote is read back inside it, through the handle and at module level
            np.testing.assert_array_equal(np.asarray(h.read.statistic(subject="S1", name="s3").arrays["values"]), np.full(12, 3.0))
            np.testing.assert_array_equal(np.asarray(nn.read.statistic(dataset=d, subject="S1", name="module_level").arrays["values"]), np.arange(12.0))
            assert entry_hash(ds, "S1") == before, "nothing is committed, nor the catalogue entry refreshed, until the batch ends"
            with pytest.raises(nn.AlreadyExists):                             # a refused command rolls back alone; the batch goes on
                statistic(d, "s0", np.zeros(12))
            statistic(d, "after_refusal", np.ones(12))
            # a pipeline run in the batch works in the batch's writer (a writer of its own would wait on the batch's transaction)
            nn.add.line(dataset=d, subject="S1", name="freq", n=64, spacing=0.5, origin=0.0, unit="Hz", dimension="frequency")
            nn.run("select_kernels", dataset=d, subject="S1", line="freq", quantity="frequency", profile="box", chart="log2", width=0.25, width_rule="absolute",
                   gain=1.0, centres=[4.0, 8.0], name="batch kernels")
            assert nn.list.selections(dataset=d, subject="S1", name="batch kernels")["rows"]
    after = entry_hash(ds, "S1")
    assert after != before and after == package_hash(ds, "S1"), "one refresh at the end: the entry holds the package's new hash"
    names = {r["name"] for r in nn.list.statistics(dataset=d, subject="S1")["rows"]}
    assert {"s0", "s1", "s2", "s3", "s4", "module_level", "after_refusal"} <= names
    assert nn.verify.package(package=str(ds / "S1.nxr.zarr"))["ok"] is True
    # outside the batch, the calls work as before
    statistic(d, "outside", np.ones(12))


def test_an_exception_rolls_the_batch_back(member):
    ds, d = member, str(member)
    before = entry_hash(ds, "S1")
    with nn.open(d, mode="write") as h:
        with pytest.raises(RuntimeError):
            with h.batch():
                statistic(d, "kept_not", np.ones(12))
                raise RuntimeError("the caller fails")
        assert not h._handle.batching
        with h.batch():                                                       # a new batch on the same handle
            statistic(d, "kept", np.ones(12))
    names = {r["name"] for r in nn.list.statistics(dataset=d, subject="S1")["rows"]}
    assert "kept" in names and "kept_not" not in names
    assert entry_hash(ds, "S1") != before


def test_a_batch_needs_a_write_handle(member):
    with nn.open(str(member)) as h, pytest.raises(nn.Error, match="write handle"):
        with h.batch():
            pass


def test_a_nan_scalar_measurement_writes_no_row(member):
    d = str(member)
    nn.add.field(dataset=d, subject="S1", name="fx", manifold="cortex", values=np.arange(12.0))
    nn.add.selection(dataset=d, subject="S1", name="halves", manifold="cortex", type="partition", members=np.array([0] * 6 + [1] * 6, np.int32))
    r = nn.add.measurements(dataset=d, subject="S1", selection="halves", field="fx", measure={"total": np.array([15.0, np.nan])}, declare=[{"name": "total", "merge": "sum"}])
    assert r["rows"] == 1
    rows = nn.query.measurements(dataset=d, subject="S1", selection="halves", measure="total", where="io")["result"]["rows"]
    assert [(row["code"], row["value"]) for row in rows] == [(0, 15.0)]


def test_a_band_profile_kernel_set_and_named_bands_through_their_definitions(member):
    d = str(member)
    nn.add.line(dataset=d, subject="S1", name="freq", n=64, spacing=0.5, origin=0.0, unit="Hz", dimension="frequency")
    r = nn.run("select_kernels", dataset=d, subject="S1", line="freq", quantity="frequency", profile="meyer_band", chart="log2", gain=1.0, half_width=0.25,
               bands=[[4.0, 8.0], [8.0, 16.0]], names=["theta", "alpha"], name="meyer kernels")
    assert any(s["name"] == "meyer kernels" for s in r["stored"])
    r = nn.run("select_bands", dataset=d, subject="S1", rule="frequency", bands=["4-8 Hz", "8-13 Hz"], names=["theta", "alpha"], name="named bands")
    sel = nn.read.selection(dataset=d, subject="S1", name="named bands")
    assert "theta" in str(sel) and "alpha" in str(sel)
