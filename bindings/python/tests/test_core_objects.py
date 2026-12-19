"""The other classes made from their properties, through the binding (io/include/nxr/io/classes/classes.h, session/include/nxr/session/objects.h): made
points, complex fields, selections (cells, labellings, spans) and their algebra, operators (dense, sparse) with `@`, measurements; stored by
the session under their ids and read back; region reads; a recording's rate from rows; the stored eigenmodes as one object. The sequences are the C++
test's (test_core_objects)."""

import numpy as np
import pytest

import nxr_neuro as nn
from test_grid import icosphere


@pytest.fixture
def demo(tmp_path):
    ds = tmp_path / "demo"
    nn.create.dataset(dataset=ds)
    nn.create.subject(dataset=ds, name="S1")
    P, F = icosphere()
    nn.add.surface(dataset=ds, subject="S1", name="sphere", vertices=P, faces=F)
    return ds


def test_made_objects_algebra_operators_and_store(demo):
    s = nn.Session()
    assert s.open_subject(demo, "S1")["result"] == "applied"
    sphere = nn.open_dataset(demo).subject("S1").manifold("sphere")
    nv = sphere.n_vertices

    sensors = nn.Manifold.points(np.array([[0, 0, 1], [0, 1, 0], [1, 0, 0], [0, 0, -1]], float), name="sensors", coordinate_system={"name": "scs", "unit": "m"})
    assert sensors.kind == "points" and not sensors.stored
    assert sensors.coordinate_system["axes"] == "ALS"   # filled from the known name
    assert nn.Manifold.points(np.eye(3), "own", coordinate_system={"name": "device", "unit": "m", "axes": "RAS"}).coordinate_system["axes"] == "RAS"
    z = (np.arange(4) - 0.5j * np.arange(4)).astype(np.complex64)
    phase = nn.Field.made(sensors, z, name="phase")
    assert phase.value_type == "complex" and phase.values.dtype == np.complex64 and np.shares_memory(phase.values, z)

    front = nn.StoredSelection.cells(sphere, np.array([3, 1, 2]), name="front")
    back = nn.StoredSelection.cells(sphere, np.array([2, 5]), name="back")
    assert (front | back).array("values").tolist() == [1, 2, 3, 5] and (front & back).array("values").tolist() == [2]
    assert (front - back).array("values").tolist() == [1, 3] and (front ^ back).array("values").tolist() == [1, 3, 5]
    lobes = nn.Field.labelling(sphere, (np.arange(nv) % 3).astype(np.int32), ["a", "b", "c"], name="lobes")
    assert lobes.names == ["a", "b", "c"] and lobes.value_type == "integer" and lobes.parts.names == ["a", "b", "c"]
    with pytest.raises((nn.InvalidArgumentError, TypeError)):
        lobes | front                                          # a labelling is a field: no selection algebra
    clock = nn.Manifold.line(1000, 0.004, "s", name="clock")
    early = nn.StoredSelection.spans(clock, np.array([[0.0, 1.0], [2.0, 3.0]]), name="early")
    late = nn.StoredSelection.spans(clock, np.array([[0.5, 2.5]]), name="late")
    assert (early | late).array("values").tolist() == [[0.0, 3.0]]

    lead = np.sin(0.37 * np.arange(4 * nv)).reshape(4, nv)
    forward = nn.Operator.made(sphere, sensors, lead, name="forward")
    x = np.cos(0.1 * np.arange(nv))
    source = nn.Field.made(sphere, x, name="source")
    y = forward @ source
    assert y.manifold is sensors and np.allclose(y.values, lead @ x)
    assert forward.form == "dense" and forward.library == "L-O01" and forward.linear is True
    import scipy.sparse as sp
    m = sp.random(4, nv, density=0.1, format="csr", random_state=0)
    pick = nn.Operator.csr(sphere, sensors, m.data, m.indices.astype(np.int64), m.indptr.astype(np.int64), name="pick")
    assert np.allclose(pick.apply(source).values, m @ x)

    area = nn.Field.made(lobes.parts, np.array([10.0, 20.0, 30.0]), name="lobes/test_area", unit="m2")   # a measurement: one value a part
    assert area.factors == [lobes.parts.id]

    channel_names = nn.Field.labelling(sensors, np.array([3, 2, 1, 0]), ["C0", "C1", "C2", "C3"], name="sensors_names")   # a channels manifold's names
    assert sensors.names is None                                                  # a made manifold: none until its labelling is stored
    for made in (phase, front, lobes, early, forward, area, channel_names):
        assert s.store(made)["result"] == "applied", made.name
    again = nn.open_dataset(demo).subject("S1")
    assert again.manifold(sensors.id).kind == "points"
    back_phase = again.field(phase.id)
    assert back_phase.values.dtype == np.complex64 and np.array_equal(back_phase.values, z)
    assert np.array_equal(back_phase.array("values", 1, 3), z[1:3])   # a region, read lazily
    assert again.selection(early.id).array("values")[:, :2].tolist() == [[0.0, 1.0], [2.0, 3.0]]
    assert again.field(lobes.id).names == ["a", "b", "c"]
    assert again.manifold(sensors.id).names == ["C3", "C2", "C1", "C0"]           # a stored points manifold's element names: its `<name>_names` labelling                     # a stored one's names: its dictionary's entries, name at code
    measures = again.field(area.id)
    assert measures.values.tolist() == [10.0, 20.0, 30.0] and measures.factors == [again.field(lobes.id).parts.id]
    assert np.allclose((again.operator(forward.id) @ source).values, lead @ x)

    rec = nn.Field.made(nn.product(sensors, nn.Manifold.line(64, 1 / 128, "s", name="rec clock")), np.ones(4 * 64, np.float32), name="rec")
    assert s.store(rec)["result"] == "applied"
    stored_rec = nn.open_dataset(demo).subject("S1").field(rec.id)
    assert (stored_rec.rate, stored_rec.n_samples, stored_rec.n_channels) == (128.0, 64, 4) and stored_rec.channels().id == sensors.id
    assert phase.rate is None


def test_stored_eigenmodes_one_object(demo):
    nn.run("eigensolve", demo, "S1", surface="sphere", modes=24)
    sphere = nn.open_dataset(demo).subject("S1").manifold("sphere")
    modes = sphere.eigenmodes()
    p = modes.properties()
    assert p["modes"] == modes.line.n_vertices and p["n_vertices"] == sphere.n_vertices and modes.surface is sphere
    assert modes.eigenvalues.name == modes.stem + "_eigenvalues" and modes.largest_eigenvalue > 1
    syn, ana = modes.synthesis(), modes.analysis()
    chosen = syn.from_manifold                                  # the modes of the kinds asked: the operators' mode end, shared by both
    assert ana.to_manifold is chosen and chosen.n_vertices < modes.line.n_vertices
    k = chosen.n_vertices
    identity = nn.Field.made(chosen, np.eye(k), name="identity")
    # the default store is float32 (about 1e-7); the float64 store's exactness is the next test's
    assert np.allclose((ana @ (syn @ identity)).values, np.eye(k), atol=1e-6)
    constant = (syn @ identity).values[:, 0]
    assert np.ptp(constant) < 1e-6


def test_stored_eigenmodes_read_in_the_stored_precision(demo):
    # a float64 solve's synthesis and analysis are float64-exact: the rows are read in the store's precision (#351)
    nn.run("eigensolve", demo, "S1", surface="sphere", modes=24, precision="float64")
    modes = nn.open_dataset(demo).subject("S1").manifold("sphere").eigenmodes()
    syn, ana = modes.synthesis(), modes.analysis()
    k = syn.from_manifold.n_vertices
    identity = nn.Field.made(syn.from_manifold, np.eye(k), name="identity")
    assert np.abs((ana @ (syn @ identity)).values - np.eye(k)).max() < 1e-12


def test_made_manifold_coordinate_system(demo):
    """a made manifold's frame: none by default, given as a dict, or inherited from the manifold it is made over (a stored one's, a made one's)"""
    sphere = nn.open_dataset(demo).subject("S1").manifold("sphere")
    P, F = icosphere()
    assert nn.Manifold.surface(P, F).coordinate_system is None
    framed = nn.Manifold.surface(P, F, "framed", coordinate_system={"name": "head", "unit": "mm"})
    assert framed.coordinate_system == {"name": "head", "unit": "mm"}
    assert nn.Manifold.points(P[:3], "sensors", coordinate_system=framed).coordinate_system == {"name": "head", "unit": "mm"}
    inherited = nn.Manifold.surface(P, F, "over", coordinate_system=sphere)
    assert inherited.coordinate_system == sphere.coordinate_system and inherited.coordinate_system["name"]
    with pytest.raises((ValueError, RuntimeError)):
        nn.Manifold.surface(P, F, coordinate_system={"unit": "mm"})
    with pytest.raises((ValueError, RuntimeError)):
        nn.Manifold.points(P[:3], coordinate_system=nn.Manifold.surface(P, F))


def test_cells_above_rank_three_by_bidegree():
    """A product's cells above rank 3 are named by their bidegree (one rank a factor), through every face: a volume x a line's tesseract cells, (3, 1)."""
    box = nn.Manifold.volume([3, 4, 5])
    clock = nn.Manifold.line(6, 0.001, "s", name="clock")
    spacetime = nn.product(box, clock)                                  # 24 cubes x 5 steps = 120 cells of bidegree (3, 1)
    picked = nn.StoredSelection.cells(spacetime, np.array([0, 5, 119], np.int32), name="tesseracts", bidegree=[3, 1])
    assert picked.cell_parts["key"] == "3,1" and picked.n_elements == 3
    with pytest.raises(nn.InvalidArgumentError):
        nn.StoredSelection.cells(spacetime, np.array([120], np.int32), bidegree=[3, 1])    # past the 120 cells of that bidegree
    regions = nn.Field.labelling(spacetime, np.zeros(120, np.int32), ["quiet"], bidegree=[3, 1])
    assert regions.cells["key"] == "3,1" and regions.n_values == 120
    density = nn.Field.made(spacetime, np.ones(120, np.float32), name="density", bidegree=[3, 1])
    assert density.cells["key"] == "3,1"
    s = nn.Session()
    s.put_made(spacetime)
    made = s.make_selection(spacetime, [0, 5, 119], name="tesseracts", bidegree=[3, 1])
    assert made["result"] == "applied" and s.object(made["arguments"]["id"]).cell_parts["key"] == "3,1"
    assert s.make_selection(spacetime, [120], bidegree=[3, 1])["result"] != "applied"
