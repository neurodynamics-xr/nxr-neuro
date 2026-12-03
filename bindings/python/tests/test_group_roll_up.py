"""THE GROUP ROLL-UP of a measurement over the group tree, end to end through the Python face (synthetic meshes only): a template subject with its
group tree (`select_dyadic_surface --rule group`), two subjects carried onto it (`--rule transfer`), a map of each measured over the group tree's
finest level (`measure`), and the group run `roll_up` merging the members into the template: each measure by its rule, code for code (a count adds; a mean
through its weight measure, the area), over the template's own grid of the same codes. The group run hands the node the measures by name."""
import numpy as np
import nxr_neuro as nn
import pytest

DEPTH = 3
SURFACE = "cortex"


def icosphere(subdivisions):
    """a unit icosphere: the icosahedron, each face split in four `subdivisions` times"""
    t = (1 + 5 ** 0.5) / 2
    v = [(-1, t, 0), (1, t, 0), (-1, -t, 0), (1, -t, 0), (0, -1, t), (0, 1, t), (0, -1, -t), (0, 1, -t), (t, 0, -1), (t, 0, 1), (-t, 0, -1), (-t, 0, 1)]
    f = [(0, 11, 5), (0, 5, 1), (0, 1, 7), (0, 7, 10), (0, 10, 11), (1, 5, 9), (5, 11, 4), (11, 10, 2), (10, 7, 6), (7, 1, 8),
         (3, 9, 4), (3, 4, 2), (3, 2, 6), (3, 6, 8), (3, 8, 9), (4, 9, 5), (2, 4, 11), (6, 2, 10), (8, 6, 7), (9, 8, 1)]
    vertices = [np.array(p, float) / np.linalg.norm(p) for p in v]
    for _ in range(subdivisions):
        middle, faces = {}, []

        def mid(a, b):
            key = (min(a, b), max(a, b))
            if key not in middle:
                p = vertices[a] + vertices[b]
                vertices.append(p / np.linalg.norm(p))
                middle[key] = len(vertices) - 1
            return middle[key]
        for a, b, c in f:
            ab, bc, ca = mid(a, b), mid(b, c), mid(c, a)
            faces += [(a, ab, ca), (b, bc, ab), (c, ca, bc), (ab, bc, ca)]
        f = faces
    return np.array(vertices), np.array(f, np.int32)


def two_hemispheres(scale=1.0):
    """two icospheres side by side (metres), and each one's registered sphere (the unit sphere scaled to 10 cm)"""
    unit, faces = icosphere(2)
    n = len(unit)
    surface = np.vstack([unit * 0.04 * scale - [0.05, 0, 0], unit * 0.04 * scale + [0.05, 0, 0]])
    sphere = np.vstack([unit, unit]) * 0.1
    return surface, sphere, np.vstack([faces, faces + n]).astype(np.int32)


def add_surfaces(dataset, subject, scale):
    surface, sphere, faces = two_hemispheres(scale)
    nn.add.surface(dataset=dataset, subject=subject, name=SURFACE, vertices=surface, faces=faces)
    nn.add.surface(dataset=dataset, subject=subject, name=f"{SURFACE}_sphere", vertices=sphere, faces=faces, no_primary=True)
    return surface


def member_values(result):
    """a measurement query's values [rows x members] (an array, or scalar rows a member)"""
    result = result.get("result", result)
    if "values" in result:
        return np.asarray(result["values"]["data"], float).reshape(result["values"]["shape"])
    rows = result["rows"]
    out = np.full((1, max(r["code"] for r in rows) + 1), np.nan)
    for r in rows:
        out[0, r["code"]] = r["value"]
    return out


def group_world(tmp_path):
    D = str(tmp_path / "ds")
    nn.create.dataset(dataset=D)
    nn.create.subject(dataset=D, name="@default_subject", kind="template")
    add_surfaces(D, "@default_subject", 1.0)
    nn.run("select_dyadic_surface", dataset=D, subject="@default_subject", surface=SURFACE, rule="group", finest=f"parts {2 ** DEPTH}")
    grid = f"{SURFACE} group tiles L{DEPTH}"
    for name, scale in (("S1", 1.0), ("S2", 1.1)):
        nn.create.subject(dataset=D, name=name)
        surface = add_surfaces(D, name, scale)
        values = (1.0 + surface[:, 2] * 10).astype(np.float32)
        nn.add.field(dataset=D, subject=name, manifold=SURFACE, name="map", kind="map", unit="1", values=values)
        nn.run("surface_frames", dataset=D, subject=name, surface=SURFACE)
        nn.run("select_dyadic_surface", dataset=D, subject=name, surface=SURFACE, rule="transfer")
        nn.run("measure", dataset=D, subject=name, all=True, field="map", over=grid, measures=["count", "area", "mean"], weight="voronoi")
    return D, grid


def query(D, subject, grid, measure, field=None):
    kw = {"field": field} if field else {}
    return member_values(nn.query.measurements(dataset=D, subject=subject, selection=grid, measure=measure, where="compute", **kw))


def test_the_members_maps_over_the_group_tree_roll_up_into_the_template(tmp_path):
    D, grid = group_world(tmp_path)
    stored = nn.run("roll_up", dataset=D, subjects=["S1", "S2"], measure="count", over=grid)
    names = [x["name"] for x in stored.get("stored") or []]
    assert names, stored
    tree = f"{SURFACE} tiles L{DEPTH}"                     # the template's own group tree, the level the members' grid carries
    rows = [r for r in nn.list.selections(dataset=D, subject="@default_subject")["rows"] if r["name"] == tree]
    assert rows and any(m["measure"] == "count" for m in (rows[0].get("measures") or []))
    # the counts ADD, code for code: the template's count of a tile is the members' counts of that tile summed
    s1, s2 = query(D, "S1", grid, "count", "map"), query(D, "S2", grid, "count", "map")
    group = query(D, "@default_subject", tree, "count")
    assert group.shape == s1.shape == s2.shape
    ok = ~np.isnan(group)
    assert ok.any() and np.array_equal(group[ok], (s1 + s2)[ok])
    # a tile empty in a member (no vertex carried onto it) is not merged: NaN in the group
    assert np.all(((s1 == 0) | (s2 == 0) | np.isnan(s1) | np.isnan(s2))[~ok])


def test_a_mean_merges_through_its_weight_measure(tmp_path):
    D, grid = group_world(tmp_path)
    nn.run("roll_up", dataset=D, subjects=["S1", "S2"], measure="mean", over=grid)
    m1, m2 = query(D, "S1", grid, "mean", "map"), query(D, "S2", grid, "mean", "map")
    a1, a2 = query(D, "S1", grid, "area", "map"), query(D, "S2", grid, "area", "map")
    group = query(D, "@default_subject", f"{SURFACE} tiles L{DEPTH}", "mean")
    ok = ~np.isnan(group)
    assert ok.any()
    np.testing.assert_allclose(group[ok], ((m1 * a1 + m2 * a2) / (a1 + a2))[ok], rtol=1e-6)

