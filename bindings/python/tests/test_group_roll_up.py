"""THE GROUP ROLL-UP of a measurement over the group tree, end to end through the Python face (synthetic meshes only): a template subject with its
group tree (`select_dyadic_surface --rule group`), two subjects carried onto it (`--rule transfer`), a map of each measured over the group tree's
finest level (`measure`), and the group run `roll_up` summing the members into the template. The group run hands the node the measures by name."""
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


@pytest.mark.xfail(reason="#328: measurement.roll_up does not sum the members of a group run yet", strict=True)
def test_the_members_maps_over_the_group_tree_roll_up_into_the_template(tmp_path):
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
        nn.run("measure", dataset=D, subject=name, all=True, field="map", over=grid, measures=["count"], weight="voronoi")
    stored = nn.run("roll_up", dataset=D, subjects=["S1", "S2"], measure="count", over=grid)
    names = [x["name"] for x in stored.get("stored") or []]
    assert names, stored
    rows = [r for r in nn.list.selections(dataset=D, subject="@default_subject")["rows"] if r["name"] == grid]
    assert rows and any(m["measure"] == "count" for m in (rows[0].get("measures") or []))
