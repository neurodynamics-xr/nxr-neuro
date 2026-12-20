"""The grid of a manifold through the binding (compute/include/nxr/grids/grid.h): `Manifold.grid()` on a synthetic dataset (a sphere, its channels, a
line, their products), the modes, the order and the boundary (Manifold.to_grid / from_grid), the degenerate cases. The numbers themselves are the C++ tests' (test_grid, test_session)."""

import numpy as np
import pytest

import nxr_neuro as nn


def icosphere(subdivisions=2):
    t = (1 + 5**0.5) / 2
    p = [[-1, t, 0], [1, t, 0], [-1, -t, 0], [1, -t, 0], [0, -1, t], [0, 1, t], [0, -1, -t], [0, 1, -t], [t, 0, -1], [t, 0, 1], [-t, 0, -1], [-t, 0, 1]]
    p = [list(np.array(v) / np.linalg.norm(v)) for v in p]
    f = [[0, 11, 5], [0, 5, 1], [0, 1, 7], [0, 7, 10], [0, 10, 11], [1, 5, 9], [5, 11, 4], [11, 10, 2], [10, 7, 6], [7, 1, 8], [3, 9, 4], [3, 4, 2], [3, 2, 6],
         [3, 6, 8], [3, 8, 9], [4, 9, 5], [2, 4, 11], [6, 2, 10], [8, 6, 7], [9, 8, 1]]
    for _ in range(subdivisions):
        mid, nf = {}, []

        def m(a, b):
            k = (min(a, b), max(a, b))
            if k not in mid:
                v = np.add(p[a], p[b])
                p.append(list(v / np.linalg.norm(v)))
                mid[k] = len(p) - 1
            return mid[k]

        for a, b, c in f:
            ab, bc, ca = m(a, b), m(b, c), m(c, a)
            nf += [[a, ab, ca], [b, bc, ab], [c, ca, bc], [ab, bc, ca]]
        f = nf
    return 0.1 * np.array(p), np.array(f, np.int32)


@pytest.fixture
def demo(tmp_path):
    ds = tmp_path / "demo"
    P, F = icosphere()
    nn.create.dataset(dataset=ds)
    nn.create.subject(dataset=ds, name="S1")
    nn.add.surface(dataset=ds, subject="S1", name="helmet", vertices=P, faces=F)
    nn.add.points(dataset=ds, subject="S1", name="channels", positions=P)
    nn.add.line(dataset=ds, subject="S1", name="clock", n=1000, spacing=0.001, unit="s")
    nn.add.product(dataset=ds, subject="S1", name="channels x clock", factors=["channels", "clock"])
    nn.add.product(dataset=ds, subject="S1", name="helmet x clock", factors=["helmet", "clock"])
    return ds, P, F


def test_manifold_grid(demo):
    ds, P, F = demo
    s = nn.open_dataset(ds).subject("S1")
    clock, helmet = s.manifold("clock"), s.manifold("helmet")
    line = clock.grid()
    assert isinstance(line, nn.LineGrid) and line.kind == "time" and line.levels == list(range(11)) and line.cells(3) == 125 and line.nyquist == pytest.approx(500)
    assert clock.grid() is line                                     # cached while the instance is held
    sphere = helmet.grid()
    assert isinstance(sphere, nn.SurfaceGrid) and sphere.count == len(P) and sphere.levels == list(range(sphere.depth + 2))
    direct = nn.SurfaceGrid(P, F)
    assert sphere.lambda_max == pytest.approx(direct.lambda_max) and np.array_equal(sphere.cell_of(2), direct.cell_of(2))
    lo, hi = sphere.band(2)
    assert 0 < lo < hi <= sphere.lambda_max and sphere.occupied(2) <= sphere.cells(2)
    assert sphere.centre(2, int(sphere.cell_of(2, 0))) in set(sphere.members(2, int(sphere.cell_of(2, 0))).tolist())
    joint = s.manifold("helmet x clock").grid()
    assert isinstance(joint, nn.ProductGrid) and joint.space.kind == "space" and joint.time.kind == "time"
    cell = nn.JointCell(2, int(sphere.cell_of(2, 0)), 3, 10)
    assert joint.code(cell) == cell.space_cell + joint.space.cells(2) * 10 and len(joint.neighbours(cell)) >= 3
    with pytest.raises(ValueError, match="through a surface"):
        s.manifold("channels").grid()
    channels = s.manifold("channels x clock").grid(through=(helmet, np.arange(len(P))))
    assert isinstance(channels.space, nn.ChannelGrid) and channels.space.channels == len(P)
    assert np.array_equal(channels.space.channels_of(2, cell.space_cell), sphere.members(2, cell.space_cell))
    assert clock.grid().levels_in(nn.GridMode(ratio=4)) == [0, 2, 4, 6, 8, 10]
    with pytest.raises(ValueError, match="power of two"):
        nn.GridMode(ratio=3)
    no_time = nn.ProductGrid(sphere, nn.PointGrid("no time"))
    assert no_time.cells(4, 0) == sphere.cells(4)


def test_order_and_boundary(demo):
    """every cell of every level a contiguous range of positions; fields, selections, faces and an operator to grid order and back; a write refuses grid order"""
    import scipy.sparse as sp
    ds, P, F = demo
    s = nn.open_dataset(ds).subject("S1")
    helmet = s.manifold("helmet")
    g = helmet.grid()
    order, rank = g.order.order, g.order.rank
    assert sorted(order.tolist()) == list(range(len(P))) and np.array_equal(order[rank], np.arange(len(P)))
    for k in g.levels:
        cells = g.cell_of(k)[order]                                     # each position's cell, in grid order
        for c in np.unique(cells):
            where = np.flatnonzero(cells == c)
            assert where[-1] - where[0] + 1 == len(where) and g.range(k, int(c)) == (where[0], where[-1] + 1)
            assert g.grid_cell_at(k, int(where[0])) == c
    x = helmet.to_grid(P)
    assert isinstance(x, nn.InGridOrder) and np.array_equal(x.values, P[order]) and np.array_equal(helmet.from_grid(x), P)
    z = (np.arange(len(P)) * (1 + 1j)).astype(np.complex64)
    assert helmet.to_grid(z).values.dtype == np.complex64 and np.array_equal(helmet.from_grid(helmet.to_grid(z)), z)
    t = np.random.default_rng(0).standard_normal((3, len(P))).astype(np.float32)   # elements on axis 1
    assert np.array_equal(helmet.to_grid(t, axis=1).values, t[:, order]) and np.array_equal(helmet.from_grid(helmet.to_grid(t, axis=1)), t)
    sel = helmet.to_grid([5, 1, 9], what="selection")
    assert list(sel.values) == sorted(rank[[5, 1, 9]]) and list(helmet.from_grid(sel)) == [1, 5, 9]
    faces = helmet.to_grid(F, what="indices")
    assert np.array_equal(faces.values, rank[F]) and np.array_equal(helmet.from_grid(faces), F)
    # an operator: P A P^T; applied then reordered equals reordered then applied
    rows, cols = np.r_[F[:, 0], F[:, 1], F[:, 2]], np.r_[F[:, 1], F[:, 2], F[:, 0]]
    A = sp.csc_matrix((np.ones(len(rows)), (rows, cols)), shape=(len(P), len(P)))
    A = A + A.T + sp.identity(len(P))
    Ag = helmet.to_grid(A, what="operator")
    assert np.allclose(Ag.values @ x.values, (A @ P)[order]) and abs(helmet.from_grid(Ag) - A).max() == 0
    # the two index spaces never mix silently
    with pytest.raises(TypeError, match="from_grid"):
        np.asarray(x)
    with pytest.raises(TypeError, match="InGridOrder"):
        helmet.from_grid(P)
    with pytest.raises(ValueError, match="grid order of manifold"):
        s.manifold("clock").from_grid(x)
    # a write refuses an array in grid order: it must be brought back first
    with pytest.raises(TypeError, match="from_grid"):
        nn.add.field(dataset=ds, subject="S1", name="in grid order", manifold="helmet", values=x)
    assert "in grid order" not in [r["name"] for r in nn.list.fields(dataset=ds, subject="S1")["rows"]]
    positions, corners = helmet.in_grid_order()
    assert np.array_equal(positions.values, P[order]) and np.array_equal(corners.values, rank[F])
    # a line is its own order; channels take their surface's
    assert s.manifold("clock").grid().order.identity
    ch = s.manifold("channels x clock").grid(through=(helmet, np.arange(len(P))[::-1].copy()))
    assert np.array_equal(ch.space.channel_order.order, (len(P) - 1 - order))


def test_modes_and_operations(demo):
    ds, P, F = demo
    s = nn.open_dataset(ds).subject("S1")
    g, line = s.manifold("helmet").grid(), s.manifold("clock").grid()
    four, uniform = nn.GridMode(ratio=4), nn.GridMode("uniform", grid_cell_vertices=10, grid_cell_samples=100)
    assert g.levels_in(four)[-1] == g.depth + 1 and len(g.levels_in(four)) == g.depth // 2 + 2
    assert line.levels_in(uniform) == [7] and len(g.levels_in(uniform)) == 1
    assert line.parent(3, 5) == (4, 2) and line.children(3, 5)[0] == 2 and list(line.children(3, 5)[1]) == [10, 11] and line.parent(10, 0) is None
    assert line.level_for(60.0) == 3 and line.level_for(60.0, four) == 4
    assert g.level_for(g.scale(2)) == 2 and g.lambda_max == pytest.approx(4 * np.pi * len(P) / g.area)
    session = nn.Session()
    session.open_subject(ds, "S1")
    session.set_address(s.manifold("helmet x clock"), vertex=0, space_level=3, time_level=9)
    assert session.set_grid_mode("dyadic", ratio=4)["result"] == "applied" and session.state["grid_mode"]["ratio"] == 4 and session.grid_mode == four
    assert session.state["address"]["time_level"] == 8
    assert session.set_grid_mode("dyadic", ratio=3)["result"].startswith("refused") and session.grid_mode == four
    # the grid belongs to the manifold: stored with it when it was added (its record a property from its row), what a result per grid unit records
    helmet = nn.open_dataset(ds).subject("S1").manifold("helmet")
    assert helmet.grid_record["version"] == 1 and {"grid_codes", "grid_order"} <= set(helmet.array_names())
    assert session.store_grid_tree(s.manifold("helmet"))["result"] == "applied"   # it has its grid: nothing added
    assert session.cell_record(s.manifold("helmet x clock")) == {"grid_tree": helmet.id, "grid_mode": {"kind": "dyadic", "ratio": 4, "grid_cell_vertices": 0, "grid_cell_samples": 0}}
    again = nn.open_dataset(ds).subject("S1").manifold("helmet").grid()
    assert np.array_equal(again.order.order, g.order.order)


def test_grid_cells_and_the_complex(demo):
    """measures partition the area; edges inside one grid cell or crossing two; faces likewise; the line's closed form"""
    ds, P, F = demo
    s = nn.open_dataset(ds).subject("S1")
    g, line = s.manifold("helmet").grid(), s.manifold("clock").grid()
    k = 2
    occupied = [c for c in range(g.cells(k)) if g.range(k, c)[1] > g.range(k, c)[0]]
    assert sum(g.measure(k, c) for c in occupied) == pytest.approx(g.area)
    inside = np.concatenate([g.inside_edges(k, c) for c in occupied])
    crossing = np.concatenate([g.crossing_edges(k, c) for c in occupied])
    assert len(set(inside.tolist())) == len(inside) and np.all(np.bincount(crossing) % 2 == 0)
    assert len(set(inside.tolist()) & set(crossing.tolist())) == 0 and len(set(inside.tolist()) | set(crossing.tolist())) == g.edge_order(k).count
    faces_in = np.concatenate([g.inside_faces(k, c) for c in occupied])
    assert len(set(faces_in.tolist()) & set(np.concatenate([g.crossing_faces(k, c) for c in occupied]).tolist())) == 0
    assert set(np.concatenate([g.junction_faces(k, c) for c in occupied]).tolist()) <= set(np.concatenate([g.crossing_faces(k, c) for c in occupied]).tolist())
    assert list(line.inside_edges(3, 2)) == list(range(16, 23)) and list(line.crossing_edges(3, 2)) == [15, 23] and line.measure(3, 2) == pytest.approx(0.008)


def test_structure_from_rows(demo):
    """a grid's levels and scales, the measure and the bounding box, from a manifold opened with no array read"""
    ds, P, F = demo
    session = nn.Session()
    session.open_subject(ds, "S1")
    session.store_grid_tree(nn.open_dataset(ds).subject("S1").manifold("helmet"))
    s = nn.open_dataset(ds).subject("S1")
    helmet, product = s.manifold("helmet"), s.manifold("helmet x clock")
    before = nn._core.arrays_opened()
    st, stp = helmet.grid_structure(), product.grid_structure(nn.GridMode(ratio=4))
    measure, box = helmet.measure, helmet.bounding_box
    assert nn._core.arrays_opened() == before and st["source"] == "rows" and stp["factors"][1]["source"] == "rows"
    g = helmet.grid()
    assert measure == pytest.approx(g.area) and st["lambda_max"] == pytest.approx(g.lambda_max) and [l["level"] for l in st["levels"]] == g.levels
    assert [l["scale"] for l in st["levels"]] == pytest.approx([g.scale(k) for k in g.levels])
    assert np.allclose(box["min"], P.min(axis=0)) and np.allclose(box["max"], P.max(axis=0))
    assert s.manifold("clock").measure == pytest.approx(1.0)


def test_graph_manifold_grid():
    """a graph manifold (a ring and a chain): its tree's grid cells contiguous, its measure the total length, Gershgorin's lambda_max"""
    t = np.linspace(0, 2 * np.pi, 40, endpoint=False)
    P = np.r_[np.c_[np.cos(t), np.sin(t), 0 * t], np.c_[3 + 0.1 * np.arange(20) ** 2, np.zeros(20), np.zeros(20)]]
    E = np.r_[np.c_[np.arange(40), (np.arange(40) + 1) % 40], np.c_[40 + np.arange(19), 41 + np.arange(19)]].astype(np.int32)
    g = nn.GraphGrid(P, E)
    assert isinstance(g, nn.TreeGrid) and g.depth == 4 and g.vertex_level == 5 and g.levels == list(range(6))
    assert g.length == pytest.approx(np.linalg.norm(P[E[:, 1]] - P[E[:, 0]], axis=1).sum())
    for k in g.levels:
        cells = g.cell_of(k)[g.order.order]
        assert all(np.ptp(np.flatnonzero(cells == c)) + 1 == (cells == c).sum() for c in np.unique(cells))
    assert g.lambda_max > 0 and g.scale(1) == pytest.approx(min((np.pi * 4 / g.length) ** 2, g.lambda_max))


def test_lattice_grid():
    """an image 5 x 6: blocks of samples, the array's own order, a product with time"""
    g = nn.LatticeGrid([5, 6], [1.0, 2.0])
    assert g.levels == [0, 1, 2, 3] and g.order.identity and g.blocks(2) == [3, 3] and g.cell_of(2, 29) == 8
    assert g.block(2, 8) == [(4, 5), (4, 6)] and sum(g.measure(2, c) for c in range(g.cells(2))) == pytest.approx(60.0)
    assert g.parent(3, 29) == (2, 8) and list(g.children(2, 8)[1]) == [28, 29] and list(g.neighbours(2, 4)) == [1, 3, 5, 7]
    with pytest.raises(ValueError, match="block"):
        g.range(2, 0)
    movie = nn.ProductGrid(g, nn.LineGrid(100, 0.01))
    assert movie.cells(2, 3) == 9 * 13 and len(movie.neighbours(nn.JointCell(2, 4, 3, 5))) == 6


def test_session_navigation(demo):
    """the heading and its preset through the binding: the screen directions, turning, stepping, a traced geodesic, a field followed (the numbers: test_navigation, test_session)"""
    ds, P, F = demo
    spin = np.cross([0, 0, 1], P)   # a rotation about z
    nn.add.field(dataset=ds, subject="S1", name="spin", manifold="helmet", values=spin, value_type="vector3")
    s = nn.open_dataset(ds).subject("S1")
    helmet = s.manifold("helmet")
    side = int(np.argmin(np.linalg.norm(P - [0, 0.1, 0], axis=1)))
    session = nn.Session()
    session.open_subject(ds, "S1")
    first = session.set_address(s.manifold("helmet x clock"), vertex=side, space_level=helmet.grid().levels[-1], time_level=3)
    assert first["result"] == "applied" and first["note"] == "" and session.state["address"]["preset"] == "screen"
    looking = dict(right=(-1, 0, 0), up=(0, 0, 1), view=(0, -1, 0))   # the host's camera: the session holds none, the move is given it
    assert "camera" not in session.state and not any("up" in op["arguments"] for op in session.log)
    assert session.set_navigation_preset("screen", screen=looking)["note"] == ""
    step = session.step_forward(screen=looking)
    assert step["result"] == "applied" and P[session.state["address"]["vertex"], 2] > P[side, 2]
    ahead = session.state["address"]["vertex"]
    assert session.step_backward(screen=looking)["result"] == "applied" and P[session.state["address"]["vertex"], 2] < P[ahead, 2]
    assert session.turn_left()["result"] == "applied"
    left = session.state["address"]["heading"]   # on an edge's direction now: left then right comes back to it
    assert session.turn_left()["result"] == "applied" and session.turn_right()["result"] == "applied" and session.state["address"]["heading"] == pytest.approx(left)
    path = session.trace_geodesic(0.05)
    assert path["positions"].shape[1] == 3 and path["length"] == pytest.approx(0.05) and not path["hit_boundary"]
    assert session.set_navigation_preset("field", field=s.field("spin"))["result"] == "applied"
    traced = session.trace_field(500)
    assert traced["stopped"].startswith("returned to vertex") and len(traced["vertices"]) > 8
    assert session.set_navigation_preset("sideways")["result"].startswith("refused")
    # the display layers through the binding (the numbers: test_session): a field's display layer, a gesture of three looks one undo step, a colormap by name
    d = session.add_display_layer("field", object=s.field("spin"))
    did = d["arguments"]["id"]
    assert d["result"] == "applied" and session.state["display_layers"][0]["slots"] == {"scalar": "abs", "vector": "v"}
    depth = session.state["undo"]
    for mm in (5, 6, 7):
        assert session.set_look(did, {"mm": mm}, form="v", gesture="drag")["result"] == "applied"
    assert session.state["undo"] == depth + 1 and session.state["display_layers"][0]["looks"]["v"]["mm"] == 7
    assert session.set_look(did, {"cmap": "cividis"}, form="abs")["result"] == "applied" and session.set_look(did, {"cmap": ""}, form="abs")["result"].startswith("refused")
    assert session.set_look(did, {"glow": 1}, form="v")["result"].startswith("refused")


def test_filterbank_from_rows(demo):
    """a manifold's filterbank from its rows (no array read): one filter per grid level in each mode; a tight frame; a product's atoms are pairs of filters"""
    ds, P, F = demo
    session = nn.Session()
    session.open_subject(ds, "S1")
    session.store_grid_tree(nn.open_dataset(ds).subject("S1").manifold("helmet"))
    s = nn.open_dataset(ds).subject("S1")
    helmet, clock, product = s.manifold("helmet"), s.manifold("clock"), s.manifold("helmet x clock")
    before = nn._core.arrays_opened()
    banks = {"helmet": helmet.filterbank(half_width=1 / 3), "clock": clock.filterbank(half_width=1 / 3)}
    ratio4, uniform, joint = helmet.filterbank(nn.GridMode(ratio=4), half_width=1 / 3), clock.filterbank(nn.GridMode(kind="uniform", grid_cell_samples=8), half_width=1 / 3), product.filterbank(half_width=1 / 3)
    assert nn._core.arrays_opened() == before
    st = helmet.grid_structure()
    surface = banks["helmet"].factors[0]
    assert surface["domain"]["coordinate"] == "eigenvalue" and surface["domain"]["source"] == "rows"
    assert surface["domain"]["top"] == pytest.approx(st["lambda_max"]) and len(surface["filters"]) == len(st["levels"])
    assert sorted(b["level"] for b in surface["filters"]) == sorted(l["level"] for l in st["levels"])
    line = banks["clock"].factors[0]
    assert line["domain"]["coordinate"] == "frequency" and line["domain"]["top"] == pytest.approx(500) and len(line["filters"]) == 11
    assert len(ratio4.factors[0]["filters"]) == len(helmet.grid_structure(nn.GridMode(ratio=4))["levels"])
    assert [b["level"] for b in uniform.factors[0]["filters"]] == [3, -1] and uniform.factors[0]["filters"][0]["hi"] == pytest.approx(500 / 8)
    lam = np.linspace(0, 2 * st["lambda_max"], 2001)
    assert np.allclose((banks["helmet"].gains([lam]) ** 2).sum(axis=1), 1, atol=1e-12)
    assert joint.size == len(surface["filters"]) * len(line["filters"])
    a = joint.atoms_at([surface["filters"][2]["level"], line["filters"][4]["level"]])
    assert len(a) == 1 and joint.levels_of(a[0]) == [surface["filters"][2]["level"], line["filters"][4]["level"]]
    cover = banks["helmet"].coverage(st["lambda_max"] / 4)
    assert cover[0] == 1 and cover[-1] < 1
    coefficients = np.random.default_rng(0).standard_normal((lam.size, 2)) + 0j   # the spectral form: analysis by every filter, synthesis by the duals
    blocks = banks["helmet"].analysis([lam], coefficients)
    assert len(blocks) == banks["helmet"].size and np.allclose(banks["helmet"].synthesis([lam], blocks), coefficients, atol=1e-12)
    assert np.allclose(nn.compute.spectral.gain("heat", lam, t=0.01), np.exp(-lam * 0.01))   # the gain library by name
    assert {"heat", "wave", "meyer_band", "kind_indicator"} <= {s["name"] for s in nn.compute.spectral.gainShapes()}


def test_made_manifolds_filterbank(demo, tmp_path):
    """a MADE line, surface and product: their filterbank from their properties equals the stored equivalents'; their arrays held without a copy;
    stored by the session under the same ids"""
    ds, P, F = demo
    s = nn.open_dataset(ds).subject("S1")
    helmet, product = s.manifold("helmet"), s.manifold("helmet x clock")
    clock = s.manifold("clock")
    line = nn.Manifold.line(clock.n_vertices, clock.spacing, clock.unit, name="made clock")
    assert not line.stored and line.filterbank(half_width=1 / 3).size == clock.filterbank(half_width=1 / 3).size
    freq = np.linspace(0, 1 / (2 * clock.spacing), 65)
    assert np.array_equal(line.filterbank(half_width=1 / 3).gains([freq]), clock.filterbank(half_width=1 / 3).gains([freq]))
    faces = np.ascontiguousarray(helmet.array("faces"))
    single = np.ascontiguousarray(P, dtype=np.float32)   # float32 stays float32, held without a copy
    held = nn.Manifold.surface(single, faces).array("positions")
    assert held.dtype == np.float32 and np.shares_memory(held, single) and not held.flags.writeable
    again = nn.Manifold.surface(held, faces)   # a read-only view is held as it is, again without a copy
    assert np.shares_memory(again.array("positions"), single)
    positions = np.ascontiguousarray(helmet.array("positions"))   # the stored helmet's precision, for an equal tree
    surface = nn.Manifold.surface(positions, faces, name="made helmet", coordinate_system={"name": "scs", "unit": "m"})
    joint = nn.product(surface, line)
    stored = product.filterbank(half_width=1 / 3)
    lam = np.linspace(0, 2 * stored.factors[0]["domain"]["top"], 101)
    made = joint.filterbank(half_width=1 / 3)
    assert made.size == stored.size
    assert np.array_equal(made.gains([lam, freq]), stored.gains([lam, freq]))
    chosen = made.gains([lam, freq], members=[3, 0])
    assert np.array_equal(chosen, made.gains([lam, freq])[:, [3, 0]])
    nn.create.dataset(dataset=str(tmp_path / "scratch"), name="scratch")
    nn.create.subject(dataset=str(tmp_path / "scratch"), name="S1")
    session = nn.Session()
    session.open_subject(str(tmp_path / "scratch"), "S1")
    assert session.store(joint)["result"] == "applied" and joint.stored and line.stored and surface.stored
    back = nn.open_dataset(tmp_path / "scratch").subject("S1").manifold(joint.id)
    assert back.made_by["of"][0].id == surface.id and back.made_by["of"][1].id == line.id

def test_made_surface_given_its_tree():
    """a made surface given its grid tree (made elsewhere, as SurfaceGrid.tree() gives it): its grid read from it, the same cells; another version refused"""
    P, F = icosphere(3)
    made = nn.Manifold.surface(P, F, name="made").grid()
    tree = made.tree()
    assert tree["codes"].dtype == np.int32 and tree["codes"].shape == (len(P),) and tree["record"]["version"] == 1
    surface = nn.Manifold.surface(P, F, name="given", tree=tree)   # held: a given tree's grid reads the surface's geometry when asked
    given = surface.grid()
    assert given.levels == made.levels
    for j in made.levels:
        assert np.array_equal(given.cell_of(j), made.cell_of(j))
    with pytest.raises(ValueError, match="another method or version"):
        nn.Manifold.surface(P, F, name="old", tree={"codes": tree["codes"], "record": {**tree["record"], "version": 99}}).grid()
    with pytest.raises(Exception, match="grid tree"):
        nn.Manifold.surface(P, F, name="short", tree={"codes": tree["codes"][:3], "record": tree["record"]})
