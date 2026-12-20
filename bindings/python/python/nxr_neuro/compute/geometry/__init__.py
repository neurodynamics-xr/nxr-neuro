"""The surface as data (`nxr/geometry/surface_arrays.h`, `nxr/geometry/intrinsic_surface.h`, `nxr::geometry`).

`surfaceArrays` makes the surface once: the input mesh and its intrinsic mollified Delaunay triangulation (the expensive step: mollification and edge
flips), as a dict of NumPy arrays. Every surface function takes that dict; nothing is cached between calls. The triangulation's arrays are
geometry-central's own layout: pass the dict on, do not edit it. `complex` reads the operator mesh from it in the face-corner layout.
The surface's operators (operators.py: the DEC, the Laplace-Beltrami and Hodge-Dirac modes, the Poisson solve) are read from the same dict.
"""

from __future__ import annotations

import numpy as np

from ... import _core


def surfaceArrays(vertices, faces, intrinsic_delaunay: bool = True, mollify: float = 1e-6, flip_eps: float = 1e-6, surface: str = "",
                  isolated_vertices: str = "refuse") -> dict:
    """The surface arrays of a mesh: its positions and faces, and the intrinsic triangulation every operator is built on.

    Parameters
    ----------
    vertices : array [n_vertices, 3]
        Positions (converted to float64).
    faces : array [n_faces, 3]
        Vertex indices, 0-based, consistently oriented (converted to int32).
    intrinsic_delaunay : bool
        True (the default): the intrinsic mollified Delaunay triangulation (geometry-central's signpost triangulation). False: the named option
        `mesh = embedded`, the input triangulation as it is (no mollification, no flips).
    mollify : float
        The mollification margin delta, relative to the mean input edge length (default 1e-6; 0 = no margin, epsilon is still added where a triangle
        is invalid).
    flip_eps : float
        An edge is flipped while its cotangent weight is below -flip_eps (default 1e-6).
    surface : str
        The surface's id, recorded in the gauge identity ("" when there is none).
    isolated_vertices : str
        What to do with a vertex that belongs to no face (a point of its own: it counts in b0, and no operator is defined on it). ``"refuse"`` (the
        default): an error naming them. ``"drop"``: the arrays are built on the vertices that belong to a face, renumbered, and the dict adds
        ``vertexMap`` (the input index of each vertex kept, int32 [nV]) and ``isolatedVertices`` (the input indices left out, int32); ``eulerCharacteristic`` and
        ``homology`` count them.

    Returns
    -------
    dict
        ``positions`` [nV, 3] float64, ``faces`` [nF, 3] int32 (the input), and ``triangulation``: ``options`` and ``record`` (what the construction
        was told and did: ``mesh``, ``mollify``, ``epsilon`` (the length added to every input edge), ``flipEps``, ``flips``, ``delaunay``, ``mass``,
        ``boundaryVertices``, ``geometryCentral``, ``fingerprint``, ``gauge``, ``gaugeId``), ``mass`` [nV] (the lumped mass the operators use),
        ``inputEdgeLength``, ``edgeLength`` [nE] (intrinsic), and geometry-central's halfedge arrays.

    Raises
    ------
    nxr_neuro.Error
        A face index outside [0, nV), a non-triangle, non-manifold or inconsistently oriented mesh, or a non-finite or non-positive edge length.
    """
    v = np.ascontiguousarray(vertices, dtype=np.float64)
    f = np.ascontiguousarray(faces, dtype=np.int32)
    if v.ndim != 2 or v.shape[1] != 3 or f.ndim != 2 or f.shape[1] != 3:
        raise ValueError("vertices and faces are [n, 3]")
    return _core.geometry_surfaceArrays(v, f, bool(intrinsic_delaunay), float(mollify), float(flip_eps), str(surface), str(isolated_vertices))


def complex(surface: dict) -> dict:  # noqa: A001 (the C++ word: IntrinsicSurface::complex)
    """The operator mesh of a surface (the intrinsic triangulation; with `mesh = embedded` the input) in the face-corner layout.

    Face f has the corners 3f + k (k = 0, 1, 2); the halfedge at corner (f, k) runs from ``faces[f, k]`` to ``faces[f, (k + 1) % 3]``. Edges are
    numbered as the triangulation numbers them and oriented tail -> tip. The intrinsic faces and edges can differ from the input's (edge flips).

    Parameters
    ----------
    surface : dict
        Made by :func:`surfaceArrays`.

    Returns
    -------
    dict
        ``faces`` [nF, 3] int32, the vertex at each corner; ``edges`` [nE, 2] int32, (tail, tip); ``faceEdges`` [nF, 3] int32, the signed 1-based
        edge of the halfedge at each corner (+(e + 1) along the edge's orientation, -(e + 1) against it); ``length`` [nE] the intrinsic edge
        lengths; ``angle`` [nF, 3] the raw signpost angle of each corner's halfedge, from the input's reference halfedge; ``angleSum`` [nV] the cone
        angle; ``reference`` [nV] int32, the vertex at angle 0 (the head of the input's reference halfedge).
    """
    return _core.geometry_complex(_contiguous(surface))


_INT_FIELDS = ("halfedgeNext", "halfedgeVertex", "halfedgeFace", "vertexHalfedge", "faceHalfedge")


def _contiguous(surface: dict) -> dict:
    """The surface dict with every array C-contiguous in the layout the core reads (a no-op for a dict made by surfaceArrays)."""
    if not isinstance(surface, dict) or "triangulation" not in surface:
        raise TypeError("expected the surface dict made by geometry.surfaceArrays(vertices, faces)")
    t = dict(surface["triangulation"])
    for k, a in t.items():
        if isinstance(a, np.ndarray):
            t[k] = np.ascontiguousarray(a, dtype=np.int64 if k in _INT_FIELDS else np.float64)
    return {"positions": np.ascontiguousarray(surface["positions"], dtype=np.float64),
            "faces": np.ascontiguousarray(surface["faces"], dtype=np.int32), "triangulation": t}


def meshTopology(surface: dict) -> dict:
    """The INPUT mesh's halfedge topology as arrays (geometry-central's ids, 0-based; -1 = none or exterior).

    Returns ``nV, nE, nF, nH, nC`` and, int64: ``vertexHalfedge``, ``edgeHalfedge``, ``faceHalfedge``, ``cornerHalfedge``, ``heTwin``, ``heNext``,
    ``heVertex`` (tail), ``heEdge``, ``heFace`` (-1 for exterior halfedges), ``heCorner``; uint8: ``heOrientation`` (1 when the halfedge runs along
    its edge), ``heIsInterior``. The boundary edges are ``heEdge[heIsInterior == 0]``, the boundary vertices ``heVertex[heIsInterior == 0]``;
    the number of boundary loops is ``surface["triangulation"]["boundaryLoops"]``.
    """
    return _core.geometry_meshTopology(_contiguous(surface))


def eulerCharacteristic(surface, n_vertices: int | None = None) -> int:
    """chi = nV - nE + nF of the input mesh (2 - 2 genus - boundary loops), counting every vertex (one in no face is a point of its own).

    Two forms. ``eulerCharacteristic(surface)``: the dict made by ``surfaceArrays`` (a surface made with ``isolated_vertices="drop"`` adds the vertices it left out).
    ``eulerCharacteristic(faces, n_vertices)``: the faces [nF, 3] alone and the vertex count, no surface object: chi of the triangle complex, from its Betti
    numbers (``homology``), so a mesh with an edge in more than two faces has its chi too."""
    if isinstance(surface, dict):
        if n_vertices is not None:
            raise TypeError("a surface dict carries its vertex count: give faces and n_vertices, or the dict alone")
        return int(_core.geometry_eulerCharacteristic(_contiguous(surface))) + int(len(surface.get("isolatedVertices", ())))
    if n_vertices is None:
        raise TypeError("eulerCharacteristic(faces, n_vertices): the vertex count is needed (a vertex in no face counts)")
    return int(homology(surface, n_vertices)["euler_characteristic"])


def homology(faces, n_vertices: int) -> dict:
    """The Betti numbers of a triangle mesh given by its faces [nF, 3] over ``n_vertices`` vertices, with no surface object: ``betti`` (int64 [3], b0 b1 b2), ``euler_characteristic``
    and ``method`` (how they were found: ``triangle mesh``, or ``general`` when an edge is in more than two faces). Over the field with two elements (exact; equal to the
    rational numbers when the homology has no 2-torsion). A vertex in no face is a point of its own and counts in b0."""
    return _core.geometry_bettiOfTriangleMesh(_i32(faces), int(n_vertices))


def homologyOfMask(mask) -> dict:
    """The Betti numbers of a voxel set: a 3-D mask, non-zero where a voxel is in, as the closed cubes of its voxels (the set's pieces are 26-connected, the complement's 6-connected;
    the space outside the lattice is empty). Returns ``betti`` (b0 pieces, b1 tunnels, b2 cavities), ``euler_characteristic`` and ``method``."""
    m = np.asarray(mask)
    if m.ndim != 3:
        raise ValueError("a mask is [n0, n1, n2]")
    return _core.geometry_bettiOfVoxelMask(np.ascontiguousarray(m != 0, dtype=np.uint8).ravel(), [int(n) for n in m.shape])


def vertexFrames(surface: dict) -> dict:
    """The tangent frame at each vertex: ``e1``, ``e2`` = n x e1, ``normals`` (corner-angle weighted), each [nV, 3].

    The frame is the gauge of the (mollified) input mesh: the tangent space the connection Laplacian's coordinates, the vector heat method and the
    transport use; a tangent vector with coordinates (a, b) is a e1 + b e2.
    """
    return _core.geometry_vertexFrames(_contiguous(surface))


def vertexNormals(vertices, faces) -> np.ndarray:
    """The outward unit vertex normals [nV, 3] of a mesh, corner-angle weighted (geometry-central's): the intrinsic complex's ``normals`` (whose tangent
    plane the sharp is in) and a forward model's ``normals: corner_angle``. Cheap (one pass over the faces): computed, not stored. A vertex in no face
    has a zero normal."""
    return np.asarray(_core.geometry_vertexNormals(np.ascontiguousarray(vertices, dtype=np.float64), np.ascontiguousarray(faces, dtype=np.int32)))


def frames(surface: dict) -> dict:
    """The tangent frame of each INPUT face: ``e1``, ``e2`` = n x e1, ``normals``, each [nF, 3]."""
    return _core.geometry_frames(_contiguous(surface))


def heat(surface: dict, sources, t_coef: float = 1.0, mesh: str = "intrinsic") -> np.ndarray:
    """Geodesic distances by the heat method (Crane et al. 2013).

    Parameters
    ----------
    surface : dict
        Made by :func:`surfaceArrays`.
    sources : int, sequence of int, or sequence of sequences of int
        One source set (a vertex or a list of vertices): the distance to the nearest of them, [nV]. A list of sets: one column per set, [nV, n_sets].
    t_coef : float
        The time step as a multiple of the squared mean edge length (default 1).
    mesh : str
        "intrinsic" (the default): on the operator mesh (the intrinsic Delaunay triangulation). "input": geometry-central's heat method on the input.
    """
    if np.isscalar(sources):
        sets, single = [[int(sources)]], True
    elif len(sources) and not np.isscalar(sources[0]):
        sets, single = [[int(v) for v in s] for s in sources], False
    else:
        sets, single = [[int(v) for v in sources]], True
    D = _core.geometry_heat(_contiguous(surface), sets, float(t_coef), str(mesh))
    return D[:, 0] if single else D


def logMap(surface: dict, source, strategy: str = "affine_local", t_coef: float = 1.0):
    """The log map at a source vertex: the geodesic polar coordinates of every vertex in the source's tangent plane (geometry-central's vector heat
    method, on the operator mesh, the intrinsic Delaunay triangulation).

    Parameters
    ----------
    source : int, a sequence of int, ``(face, (w0, w1, w2))``, or a sequence of such pairs
        One source vertex (one result), or several (a list of results, solved on one solver: the factorisation is shared). A pair is a point of an INPUT
        face: its index (a row of the surface's faces) and its barycentric weights (non-negative, summing to 1; weight k belongs to corner k of the face).
        A face point's log map blends its three corners' log maps (first order in the face's size; exact at a corner); one kind of source per call.
    strategy : str
        "affine_local" (the default: the affine heat method, prefactored), "affine_adaptive" (no prefactoring, the most accurate near the source),
        or "vector_heat" (the original vector heat method).
    t_coef : float
        The diffusion time as a multiple of the squared mean edge length (default 1).

    Returns
    -------
    dict (or a list of them)
        ``logCoords`` [nV, 2] (x, y) in the source's tangent plane: the norm is the geodesic distance from the source, atan2(y, x) the direction;
        ``sourceE1``, ``sourceE2`` [3] the plane's frame in R^3 (the gauge of `vertexFrames`); ``sourceNormal`` [3] = e1 x e2. A point near the source is
        approximately source + x e1 + y e2.
        For a face point the frame is the heaviest corner's, rotated into the face's plane (``sourceNormal`` is the face's unit normal), and
        ``sourcePoint`` [3] is the point in R^3 (the weighted sum of the corners).
    """
    def is_point(x):
        return not np.isscalar(x) and len(x) == 2 and np.isscalar(x[0]) and not np.isscalar(x[1])
    single = np.isscalar(source) or is_point(source)
    items = [source] if single else list(source)
    pts = [is_point(x) for x in items]
    if any(pts) and not all(pts):
        raise ValueError("logMap: the sources are vertices or (face, weights) pairs, not both")
    if items and all(pts):
        faces = [int(f) for f, _ in items]
        bary = np.array([np.asarray(w, dtype=float).reshape(3) for _, w in items]).reshape(-1, 3)
        out = _core.geometry_logMap(_contiguous(surface), [], faces, bary, str(strategy), float(t_coef))
    else:
        out = _core.geometry_logMap(_contiguous(surface), [int(v) for v in items], [], np.zeros((0, 3)), str(strategy), float(t_coef))
        for r in out:
            r["sourceNormal"] = np.cross(r["sourceE1"], r["sourceE2"])
    return out[0] if single else out



# ── volumes on a lattice and measures of surfaces in space (any float dtype and byte order in: native float64 / int32 at the call) ──

def _f64(a) -> np.ndarray:
    return np.ascontiguousarray(a, dtype=np.float64)


def _i32(a) -> np.ndarray:
    return np.ascontiguousarray(a, dtype=np.int32)


def _lattice(values) -> tuple[np.ndarray, list[int]]:
    v = np.asarray(values)
    if v.ndim != 3:
        raise ValueError("a lattice's values are [n0, n1, n2]")
    return _f64(v).ravel(), [int(n) for n in v.shape]


def sample(values, points, interpolation: str = "trilinear", outside: str = "border", fill: float = 0.0) -> np.ndarray:
    """The lattice's values [n0, n1, n2] read at points [m, 3] given as voxel indices (index i the centre of voxel i): trilinear or nearest; a point
    outside [0, n - 1] on an axis reads the border voxel (``outside="border"``) or gives ``fill`` (``outside="fill"``)."""
    flat, counts = _lattice(values)
    return _core.geometry_sample(flat, counts, _f64(np.reshape(points, (-1, 3))), str(interpolation), str(outside), float(fill))


def sampleMillimetres(values, voxel_to_mm, points, interpolation: str = "trilinear", outside: str = "border", fill: float = 0.0) -> np.ndarray:
    """The lattice's values [n0, n1, n2] read at points [m, 3] in MILLIMETRES: ``voxel_to_mm`` [4, 4] is the affine from a voxel index to millimetres (its last row 0 0 0 1; a
    singular linear part is refused); each point goes to voxel indices through its inverse, then is read as ``sample`` does."""
    flat, counts = _lattice(values)
    return _core.geometry_sampleMillimetres(flat, counts, _f64(voxel_to_mm), _f64(np.reshape(points, (-1, 3))), str(interpolation), str(outside), float(fill))


def sampleWithGradient(values, voxel_to_mm, points, outside: str = "border", fill: float = 0.0) -> dict:
    """The lattice's values read trilinear at points [m, 3] in millimetres, with their gradient in millimetres: ``values`` [m] and ``gradient`` [m, 3] (per unit of the values, along the
    millimetre axes x y z). The gradient is the interpolant's, the derivative on each axis taken in the cell the point lies in (a point on a voxel centre: the cell above it) and carried to
    millimetres by the inverse transpose of the map's linear part. A point outside [0, n - 1] on an axis: ``outside="fill"`` gives ``fill`` and a zero gradient; ``"border"`` clamps that
    axis (zero gradient along it)."""
    flat, counts = _lattice(values)
    return _core.geometry_sampleWithGradient(flat, counts, _f64(voxel_to_mm), _f64(np.reshape(points, (-1, 3))), str(outside), float(fill))


def signedDistanceGrid(positions, faces, counts, voxel_to_mm, batch: int = 1 << 20) -> np.ndarray:
    """The signed distance of a CLOSED surface at the centre of every voxel of a lattice of ``counts`` (3 numbers) whose voxel (i, j, k) sits at the millimetre position ``voxel_to_mm`` [4, 4]
    gives it (the positions in millimetres): the distance to the surface, negative inside and positive outside (the side of the outward pseudo-normal at the closest point; a voxel on
    the surface is 0). Returns [n0, n1, n2]. The voxels are read in batches of whole planes of at most ``batch`` voxels (about 90 bytes a voxel of working arrays). A surface with a boundary
    edge is refused: the inside of an open surface is undefined."""
    return _core.geometry_signedDistanceGrid(_f64(positions), _i32(faces), [int(n) for n in counts], _f64(voxel_to_mm), int(batch))


def resample(values, target_counts, target_to_source, interpolation: str = "trilinear", outside: str = "fill", fill: float = 0.0) -> np.ndarray:
    """The lattice's values read at every voxel of a target lattice of ``target_counts``: target voxel -> source voxel by ``target_to_source`` [4, 4]
    (the transitions composed into one affine first). Returns [t0, t1, t2]."""
    flat, counts = _lattice(values)
    return _core.geometry_resample(flat, counts, [int(n) for n in target_counts], _f64(target_to_source), str(interpolation), str(outside), float(fill))


def head(values, level: float = 0.05) -> np.ndarray:
    """The head of a volume (bool [n0, n1, n2]): every voxel the dark voxels (at most ``level`` x the 99.9th percentile, a robust maximum) connected to the border cannot reach."""
    flat, counts = _lattice(values)
    return _core.geometry_head(flat, counts, float(level)).astype(bool)


def registerAffine(moving, moving_to_mm, template, template_to_mm, template_brain, *, levels=(4, 2, 1), iterations=(200, 100, 50),
                   learning_rate: float = 1e-2, foreground: float = 0.05, start_pitches=(-30.0, -15.0, 0.0, 15.0, 30.0), start_rises=(0.0, 20.0, 40.0),
                   head_level: float = 0.05, max_cut: float = 0.01) -> dict:
    """A volume registered affinely (12 parameters) to a template: 1 - NCC at the template's foreground points (values above ``foreground`` x its
    maximum), Adam coarse to fine over block sizes ``levels``, every (pitch in degrees about left-right, rise in mm) start solved at the coarsest
    level and the best kept. Returns ``template_to_moving`` [4, 4] (template mm -> moving mm), ``loss``, ``start_pitch``, ``start_rise`` and
    ``cut_fraction`` (the share of ``template_brain`` outside the moving volume's head); refused above ``max_cut``."""
    m, mc = _lattice(moving)
    t, tc = _lattice(template)
    brain = np.ascontiguousarray(np.asarray(template_brain, dtype=bool).ravel(), dtype=np.uint8)
    return _core.geometry_registerAffine(m, mc, _f64(moving_to_mm), t, tc, _f64(template_to_mm), brain, [int(x) for x in levels],
                                         [int(x) for x in iterations], float(learning_rate), float(foreground), [float(x) for x in start_pitches],
                                         [float(x) for x in start_rises], float(head_level), float(max_cut))


def closestPoints(positions, faces, query) -> dict:
    """For each query point [m, 3], the closest point on the surface: ``distance`` [m], ``point`` [m, 3], ``face`` [m] and the surface's unit
    ``normal`` there [m, 3] (the angle-weighted pseudo-normal: at a vertex each face weighs its angle there, so the side is exact on a closed surface)."""
    return _core.geometry_closestPoints(_f64(positions), _i32(faces), _f64(np.reshape(query, (-1, 3))))


def thickness(white, pial, faces, cap: float = 5.0) -> np.ndarray:
    """The cortex's thickness at each vertex of two surfaces sharing ``faces``: the mean of the white->pial and pial->white closest distances, each
    searched from the corresponding vertex, capped at ``cap`` (in the positions' unit)."""
    return _core.geometry_thickness(_f64(white), _f64(pial), _i32(faces), float(cap))


def outside(points, positions, faces) -> np.ndarray:
    """bool [m]: the points on the side of the surface's outward normal at their closest point. Exact on a closed surface that does not cross
    itself; near a self-intersection the closest point can lie on a part folded through and the side is then wrong (``removeSelfIntersections``)."""
    return _core.geometry_outside(_f64(np.reshape(points, (-1, 3))), _f64(positions), _i32(faces)).astype(bool)


def selfIntersections(positions, faces) -> np.ndarray:
    """bool [f]: the faces crossing a face they share no vertex with."""
    return _core.geometry_selfIntersections(_f64(positions), _i32(faces)).astype(bool)


def removeSelfIntersections(positions, faces, max_rounds: int = 100) -> dict:
    """The surface with its self-intersections removed by local averaging (FreeSurfer's way: the crossing faces' vertices and their rings move
    half way to their neighbours' mean, each place reaching one more ring every 5 rounds it persists, at most 4; vertices away from every crossing
    never move): ``positions`` [n, 3], ``rounds``, ``crossing_before`` and ``crossing_after`` (faces), ``moved`` (vertices)."""
    return _core.geometry_removeSelfIntersections(_f64(positions), _i32(faces), int(max_rounds))


def repairWhitePial(white, pial, faces, gap: float = 0.1, max_rounds: int = 100, smoothing_times=(1, 2, 4, 8, 16, 32, 64), smoothing_rings: int = 2,
                    share: float = 0.9, least: float = 0.0, step_share: float = 0.5, tolerance: float = 1e-3, move_tolerance: float = 1e-3, max_steps: int = 500, stall_steps: int = 0,
                    gap_within_surface: bool = True, band: float = 1e-6, resolution: float = 0.0) -> dict:
    """A white and pial pair sharing ``faces`` put in order with no crossing (``gap`` in the positions' unit: 0.1 is 0.1 mm for surfaces in mm). A pair with
    nothing to repair is returned as it was. Otherwise the pial is regrown from the white: the white's self-intersections removed (``removeSelfIntersections``,
    ``max_rounds``; when crossings remain, its crossing patch grown by ``smoothing_rings`` rings is replaced by its implicit umbrella smoothing
    ``(I + t L) x = x0`` for each ``t`` of ``smoothing_times`` in turn, the first leaving none kept); the pial started at the white moved ``2 gap`` along a
    direction on the outer side of every face around each vertex (halved where it crosses); then both flowed back toward their inputs under the non-crossing barrier (``limitStep``, separation ``gap``,
    ``share``, ``least`` (0: a thousandth of the mean edge); each step at most ``step_share`` of the mean edge; ``tolerance`` a share of the mean edge, a vertex that near its input is on it; the flow stops after the first step in which no vertex moved further than ``move_tolerance`` (a share of the mean edge) or when every vertex is on its input, at most ``max_steps``; with ``stall_steps`` above 0 it also ends when the count of vertices on their inputs has not improved over that many steps, off by default; ``gap_within_surface`` True keeps the gap within each surface too, False between the white and the pial only, a pair within one surface still never crossing; ``band``, relative, a pair started within it of the gap counts as at the gap and keeps it; ``resolution``, a distance below which a pair is not brought closer at all). Returns ``white``, ``pial``
    [n, 3]; the counts ``white_crossing``, ``pial_crossing``, ``white_outside``, ``pial_inside`` and ``white_pial_crossing`` (faces crossing the other surface)
    before (``_before``) and after (``_after``); ``untangle_rounds``, ``smoothing_time`` (0: none) and ``smoothed_vertices``; ``fold_time`` and ``fold_vertices`` (the white smoothed where a crease
    is folded past a half turn, so the pial can start off it; 0: none); ``offset`` (the pial's start; 0:
    nothing repaired), ``steps``, ``held``, ``reached``; ``mean_moved`` and ``largest_moved`` (from the inputs); ``settled`` (the flow stopped by its rule, not by ``max_steps``), ``stalled`` (it stopped by ``stall_steps``), ``last_largest_move`` (the furthest a vertex moved in its last step) and ``grid_seconds``, ``pair_seconds``, ``round_seconds`` (the flow's wall time in the barrier's phases)."""
    return _core.geometry_repairWhitePial(_f64(white), _f64(pial), _i32(faces), float(gap), int(max_rounds), [float(t) for t in smoothing_times],
                                          int(smoothing_rings), float(share), float(least), float(step_share), float(tolerance), float(move_tolerance), int(max_steps), int(stall_steps),
                                          bool(gap_within_surface), float(band), float(resolution))


def limitStep(positions, faces, step, separation: float = 0.0, share: float = 0.9, least: float = 0.0, reach: float = 0.0, max_rounds: int = 16, max_iterations: int = 64) -> dict:
    """The NON-CROSSING BARRIER: the part of ``step`` [n, 3] that ``positions`` [n, 3] on ``faces`` may take without any point coming closer to a face it is not
    a vertex of, or an edge to an edge it shares no vertex with, than its floor (a pair at distance ``d0`` keeps ``separation + (1 - share)(d0 - separation)``,
    or ``(1 - share) d0`` when already closer, and never less than ``least`` (0: a thousandth of the mean edge) unless already closer), by conservative advancement, each vertex keeping its own share of its step. Several surfaces are one mesh
    (positions concatenated, faces offset). ``reach`` (0: twice the separation plus the mean edge) bounds the pairs tested. Returns ``step`` [n, 3] (allowed),
    ``scale`` [n] (each vertex's share), ``pairs``, ``rounds`` and ``held`` (vertices held still); ``candidates`` (pairs whose swept boxes overlap), ``exact_distances`` and the wall time of the phases ``grid_seconds``, ``pair_seconds``, ``round_seconds``."""
    return _core.geometry_limitStep(_f64(positions), _i32(faces), _f64(step), float(separation), float(share), float(least), float(reach), int(max_rounds), int(max_iterations))


def surfaceDistance(a_positions, a_faces, b_positions, b_faces, points: int = 100_000, seed: int = 0) -> dict:
    """``assd`` (the mean of the two directions' mean closest distances) and ``hd90`` (the larger 90th percentile), from ``points`` points sampled
    by area on each surface."""
    return _core.geometry_surfaceDistance(_f64(a_positions), _i32(a_faces), _f64(b_positions), _i32(b_faces), int(points), int(seed))


def scsFromLandmarks(nas, lpa, rpa) -> np.ndarray:
    """The head frame (SCS) from the nasion and the left and right preauricular points: [4, 4], the landmarks' unit in and out (origin the ears'
    midpoint, x to the nasion, y to the left ear, z up)."""
    return _core.geometry_scsFromLandmarks([float(x) for x in nas], [float(x) for x in lpa], [float(x) for x in rpa])

# the surface's operators (the DEC, the eigensolves, the Hodge-Dirac pencil): after _contiguous, which they use
from . import hodgedirac  # noqa: E402
from .operators import Eigenmodes, assembleDECOperators, assembleManifoldOperators, eigensolve, hodgeDiracEigensolve, hodgeDiracLaddersEigensolve, poisson  # noqa: E402
