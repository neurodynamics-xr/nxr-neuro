"""`add operator` and `add surface` store what an MNE inverse is (2026-11-29, so nxr's converters write through the bindings and nxr's own writer of the older
format is retired): a source space of two hemispheres as components in its coordinate system; a free-orientation kernel [3 V x picked channels] with its
channel pick, its inverse's parameters, its acquisition and its forward model; the noise covariance on the pick (channels -> channels, both ends the pick).
Each refusal names what is wrong."""
import numpy as np
import pytest

import nxr_neuro as nn

CHANNELS, SFREQ, SECONDS = 6, 200.0, 2.0


@pytest.fixture
def demo(tmp_path):
    return nn._core._synthetic_dataset(str(tmp_path), "demo", "S1", "rest", CHANNELS, SFREQ, SECONDS)


def octahedron(centre):
    v = np.array([[1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0], [0, 0, 1], [0, 0, -1]], float) * 0.01 + np.asarray(centre, float)
    f = np.array([[0, 2, 4], [2, 1, 4], [1, 3, 4], [3, 0, 4], [2, 0, 5], [1, 2, 5], [3, 1, 5], [0, 3, 5]], np.int32)
    return v, f


def two_hemispheres():
    (vl, fl), (vr, fr) = octahedron([-0.03, 0, 0]), octahedron([0.03, 0, 0])
    return np.vstack([vl, vr]), np.vstack([fl, fr + len(vl)]).astype(np.int32)


def test_a_source_space_of_two_hemispheres_in_its_coordinate_system(demo):
    V, F = two_hemispheres()
    out = nn.add.surface(dataset=demo, subject="S1", name="src", vertices=V, faces=F, no_primary=True, coordinate_system="scs", left_vertices=6)
    assert out["hemispheres"] == 2
    names = {m["name"] for m in nn.list.manifolds(dataset=demo, subject="S1")["rows"]}
    assert {"src", "src_1", "src_2"} <= names
    with pytest.raises(nn.InvalidArgumentError, match="joins the two hemispheres"):
        G = F.copy(); G[0] = [0, 7, 4]
        nn.add.surface(dataset=demo, subject="S1", name="bad", vertices=V, faces=G, no_primary=True, left_vertices=6)



def test_a_surface_with_its_registration_sphere_and_parcellations(demo):
    """a reconstruction made elsewhere: the registration sphere (vertex i of the sphere is vertex i) and the parcellations, stored as a Brainstorm import stores them"""
    V, F = two_hemispheres()
    sphere = V / np.linalg.norm(V, axis=1, keepdims=True)
    codes = np.array([[0, 1, 1, 2, 2, 0, 0, 3, 3, 4, 4, 0]], np.int32)
    atlases = [{"family": "Desikan-Killiany", "levels": ["unassigned", "a L", "b L", "a R", "b R"],
                "colours": [[0, 0, 0], [10, 20, 30], [40, 50, 60], [10, 20, 30], [40, 50, 60]]}]
    out = nn.add.surface(dataset=demo, subject="S1", name="cortex", vertices=V, faces=F, left_vertices=6, coordinate_system="scs",
                         sphere=sphere, atlas_codes=codes, atlases=atlases)
    assert out["registration"] and out["atlases"] == 1
    assert {"cortex_sphere"} <= {m["name"] for m in nn.list.manifolds(dataset=demo, subject="S1")["rows"]}
    assert np.allclose(nn.read.manifold(dataset=demo, subject="S1", name="cortex_sphere").arrays["positions"], sphere)
    with pytest.raises(nn.InvalidArgumentError, match="atlas-codes"):
        nn.add.surface(dataset=demo, subject="S1", name="bad", vertices=V, faces=F, no_primary=True, atlas_codes=codes[:, :5], atlases=atlases)
    with pytest.raises(nn.InvalidArgumentError, match="sphere"):
        nn.add.surface(dataset=demo, subject="S1", name="bad2", vertices=V, faces=F, no_primary=True, sphere=sphere[:5])

def test_a_free_kernel_on_its_pick_with_its_inverse_acquisition_forward_and_noise(demo):
    V, F = two_hemispheres()
    nn.add.surface(dataset=demo, subject="S1", name="src", vertices=V, faces=F, no_primary=True, left_vertices=6)
    pick = np.array([0, 2, 3, 5], np.int32); m, nv = len(pick), len(V)
    nn.add.selection(dataset=demo, subject="S1", name="mn_channels", type="indices", manifold="sensors", indices=pick)
    rng = np.random.default_rng(0)
    G = rng.standard_normal((CHANNELS, 3 * nv))                               # the forward model: every channel from x y z a source
    nn.add.operator(dataset=demo, subject="S1", name="fwd", kind="forward", from_manifold="src", to_manifold="sensors", values=G, from_value_type="vector3",
                    acquisition="rest")
    K = rng.standard_normal((3 * nv, m)).astype(np.float32)                   # the free kernel: x y z a source from the picked channels
    nn.add.operator(dataset=demo, subject="S1", name="mn", kind="inverse kernel", from_manifold="sensors", from_selection="mn_channels", to_manifold="src",
                    to_value_type="vector3", values=K, params={"inverse": {"measure": "MNE", "snr": 3}}, acquisition="rest", inverts="fwd")
    C = np.cov(rng.standard_normal((m, 50)))
    nn.add.operator(dataset=demo, subject="S1", name="mn_noisecov", kind="noise covariance", from_manifold="sensors", from_selection="mn_channels",
                    to_manifold="sensors", to_selection="mn_channels", values=C, acquisition="rest")
    k = nn.read.operator(dataset=demo, subject="S1", name="mn")
    assert np.allclose(np.asarray(k.arrays["values"]), K)
    rows = {o["name"]: o for o in nn.read.subject(dataset=demo, subject="S1")["operators"]}
    kr, nr = rows["mn"], rows["mn_noisecov"]
    assert kr["parameters"]["inverse"]["measure"] == "MNE" and kr["acquisition"] == "rest" and kr["shape"] == {"rows": 3 * nv, "columns": m, "nonzeros": None}
    assert kr["lineage"]["inverts"] == "fwd" and kr["lineage"]["inverse_kind"] == "regularized"
    assert kr["from"]["selection"] == "mn_channels" and nr["from"]["selection"] == nr["to"]["selection"] == "mn_channels"
    assert nr["shape"]["rows"] == nr["shape"]["columns"] == m and rows["fwd"]["shape"] == {"rows": CHANNELS, "columns": 3 * nv, "nonzeros": None}


def test_refusals_name_what_is_wrong(demo):
    V, F = two_hemispheres()
    nn.add.surface(dataset=demo, subject="S1", name="src", vertices=V, faces=F, no_primary=True)
    nn.add.selection(dataset=demo, subject="S1", name="pick", type="indices", manifold="sensors", indices=np.array([0, 1], np.int32))
    with pytest.raises(nn.InvalidArgumentError, match=r"\[36 x 2\]"):                # vector3 rows: three a source
        nn.add.operator(dataset=demo, subject="S1", name="k", from_manifold="sensors", from_selection="pick", to_manifold="src", to_value_type="vector3",
                        values=np.zeros((12, 2)))
    with pytest.raises(nn.InvalidArgumentError, match="scalar or vector3"):
        nn.add.operator(dataset=demo, subject="S1", name="k", from_manifold="sensors", to_manifold="src", to_value_type="tensor", values=np.zeros((12, CHANNELS)))
    with pytest.raises(nn.InvalidArgumentError, match="ends swapped"):                # a kernel inverts a forward that maps its ends swapped
        nn.add.operator(dataset=demo, subject="S1", name="mix", from_manifold="sensors", to_manifold="sensors", values=np.eye(CHANNELS))
        nn.add.operator(dataset=demo, subject="S1", name="k", from_manifold="sensors", to_manifold="src", values=np.zeros((12, CHANNELS)), inverts="mix")
