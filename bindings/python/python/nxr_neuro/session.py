"""THE SESSION (session/include/nxr/session/session.h): the state every copy holds alike and the operations that change it. Each method is one operation,
proposed and applied (`apply(propose(name, arguments))`); it returns the operation as a dictionary: its `sequence`, `name`, `arguments` and `result`
("applied", or "refused: " and why; a refused operation changes nothing).

    s = nxr_neuro.Session()
    s.open_subject(dataset, "sub-01")
    a = s.make_selection(cortex, cells, name="front")          # cortex: a Manifold (or its id); the id is made now and kept when stored
    s.set_address(recording.manifold, vertex=10, space_level=3, time_level=8)
    s.set_grid_mode("dyadic", ratio=4)                          # the grid's mode, switched at any time (not undoable; the address moves to the nearest level)
    s.coarser("space"); s.move("time", s.state["address"]["time_cell"] + 1); s.seek(150.0)
    s.store(a["arguments"]["id"]); s.undo()

NAVIGATION (session/include/nxr/session/navigation.h): the address holds a HEADING at its anchor vertex (an angle in the vertex's tangent basis) and the
PRESET that carries it from vertex to vertex (screen, the starting one; anatomical; geodesic; field). A move whose preset is undefined where it lands is
carried by the geodesic rule, and the operation's `note` says so.

    view = dict(right=(1, 0, 0), up=(0, 0, 1), view=(0, 1, 0))   # the chart's camera: the session holds none, a move under the screen preset is GIVEN it
    s.turn_left(); s.step_forward(screen=view); s.coarser("space"); s.step_forward(screen=view)   # a step at the address's level: a vertex, or a grid cell
    s.set_navigation_preset("field", field=flow)                 # follow a vector field (a Field on the surface, [vertices x 3])
    s.trace_field(200); s.trace_geodesic(0.05)                   # queries: the field's curve from the anchor; the geodesic shot along the heading

THE DISPLAY LAYERS (shared by every copy): what the Stage draws, bottom to top, each showing one thing by id, with its looks (checked against the
schema's $defs.look and $defs.<kind>_look). The operations of one gesture (a slider's drag) carry one `gesture` and are one undo step.

    d = s.add_display_layer("field", object=flow)["arguments"]["id"]   # slots by the field's type (complex: |v| as colour, v as arrows)
    for k, mm in enumerate((4, 5, 6)): s.set_look(d, {"mm": mm}, form="v", gesture="drag-1")   # one undo step
    s.set_look(d, {"cmap": "cividis"}, form="abs")               # a built-in colormap of the atlas, by name

THE REPLICA PROTOCOL (session/include/nxr/session/replica.h; docs/specs/2026-12-12-replica-protocol.md): copies kept identical by messages over a
transport. The kernel's copy orders (a sequencer); another copy (a browser's Stage, a worker) follows: its operations are proposed, numbered and echoed by the
sequencer, and applied by every copy. A transport is the host's `send(structured, buffers)` and the messages it hands in (`receive`, `closed`).

    kernel, stage = Session(), Session()
    link = Loopback()                                            # in-process, for tests; a widget's comm is a Transport
    Replica(kernel, "sequencer").connect(link.a)
    Replica(stage, "follower").connect(link.b); link.pump()
    t = Transport(lambda structured, buffers: comm.send(structured, buffers))   # comm.on_msg: t.receive(msg["content"]["data"], msg["buffers"])
"""

from __future__ import annotations

import json

import numpy as np

from . import _core

__all__ = ["Session", "Replica", "Transport", "Loopback"]


def _id(x):
    return x if x is None or isinstance(x, str) else x.id


def _step(part, neighbour, field) -> dict:
    return {k: v for k, v in dict(part=part, neighbour=None if neighbour is None else int(neighbour), field=_id(field)).items() if v is not None}


def _screen(screen) -> dict:
    """the screen's directions a move under the screen preset is given: {right, up, view}, three 3-vectors (the host's camera; the session holds none)"""
    if screen is None:
        return {}
    return {k: [float(x) for x in screen[k]] for k in ("right", "up", "view")}


class Session:
    """A copy of the session. `state` (a dict, $defs.session_state), `log` (the operations), `object(id)` (the same instance every time),
    `value(id)` (a selection's elements), `grid(manifold)`, `cell()`, `subscribe(callback)` (returns the call that unsubscribes)."""

    def __init__(self, origin: str = "", grid_mode=None):
        self._s = _core._Session(origin, grid_mode if grid_mode is not None else _core.GridMode())

    # ── the operation format ──
    def propose(self, name: str, /, gesture: str = "", **arguments) -> dict:
        """an operation, not applied; `gesture`: the gesture it belongs to (consecutive undoable operations of one gesture are one undo step)"""
        return {**json.loads(self._s.propose(name, json.dumps(arguments))), "gesture": gesture}

    def apply(self, operation: dict) -> dict:
        return json.loads(self._s.apply(json.dumps(operation)))

    def resolve(self, operation: dict) -> list[dict]:
        """the operations to send for one: a navigation move under the screen preset reads the screen directions the move was given, so it becomes a `set_address` and a
        `set_heading` that every copy applies alike; any other operation is returned as it is"""
        return json.loads(self._s.resolve(json.dumps(operation)))

    def do(self, name: str, /, gesture: str = "", **arguments) -> dict:
        """propose, resolve and apply; the first operation applied (the move itself), or the one refused"""
        first = None
        for op in self.resolve(self.propose(name, gesture=gesture, **arguments)):
            done = self.apply(op)
            first = first or done
            if done["result"] not in ("applied", "proposed"):
                return done
        return first

    def open_file(self, path):
        """OPEN an object file, or every object file of a folder, as made objects of this copy (what each relates to first); returns the objects opened"""
        return list(self._s.open_file(str(path)))

    def put_made(self, made):
        """a MADE object put in this copy: in play for its operations before it is stored (and counted in the device memory plan when it is on a device)"""
        self._s.put_made(made)
        return made

    def set_device_budget(self, device: str, bytes: int | None) -> None:
        """THE DEVICE MEMORY PLAN: the bytes `device` may hold for this copy's made objects on it (None: no limit); a put or a budget over it is refused"""
        self._s.set_device_budget(device, None if bytes is None else int(bytes))

    device_plan = property(lambda self: json.loads(self._s.device_plan()),
                           doc="{device: {resident, budget, objects {id: bytes}}}: the made objects' bytes held on each device")

    def release(self, made) -> dict:
        """RELEASE a made object (or its id): out of the session, the state and every undo and redo step (not undoable); every array it holds on a
        device is freed by its engine (a tensor: its last reference dropped). Refused while a display layer draws it."""
        return self.do("release", id=_id(made))

    def admit_run(self, device: str, description: dict) -> dict:
        """a compute graph's run admitted on `device` before anything is uploaded: {device, resident, budget, peak}; ValueError over the budget"""
        return json.loads(self._s.admit_run(device, json.dumps(description)))

    def put_array(self, id: str, values) -> None:
        self._s.put_array(id, [int(v) for v in np.asarray(values).ravel()])

    # ── what it holds ──
    origin = property(lambda self: self._s.origin)
    grid_mode = property(lambda self: self._s.grid_mode)
    state = property(lambda self: json.loads(self._s.state()))
    log = property(lambda self: json.loads(self._s.log()))

    def subject(self, subject: str):
        """THE OPEN SUBJECT (by id or name) as this session holds it: its objects are the session's instances, one each; None when it is not open here.
        A host finds its objects through it (rows only) and reads their arrays through them, never by opening the dataset beside the session."""
        return self._s.subject(subject)

    def object(self, id: str):
        """an object by id: in play, else a stored one of an open subject (None: neither). One kept as a RECIPE (rows and derivation, no arrays)
        follows `missing`: made again from its derivation and held for the session's length, or refused naming its recipe and its bytes"""
        return self._s.object(id)

    @property
    def missing(self) -> str:
        """what reading an object that was not written (kept as a recipe) does: "recompute" (the default) or "refuse" """
        return self._s.missing

    @missing.setter
    def missing(self, missing: str) -> None:
        self._s.missing = missing

    def value(self, id: str):
        return self._s.value(id)

    def grid(self, manifold, through=None):
        """the joint grid (space x time, a missing factor a point) the address uses on `manifold`; points go `through=(surface, vertex_channel)`"""
        return self._s.grid(_id(manifold), None if through is None else (through[0], [int(v) for v in np.asarray(through[1]).ravel()]))

    def cell(self):
        return self._s.cell()

    def extent(self):
        """the union (start, stop) (s) of the time lines in play, each with its own origin: the clock's span when none is set; None: no time line in play"""
        return self._s.extent()

    def chunk(self, field, name: str = "values", index: int | None = None) -> dict:
        """the time chunk of a time-resolved field's array by the array's own chunking: `index`, or the one holding the clock's time (attributes only):
        {axis, chunk_samples, chunks, index (None: the time is outside the line), start, stop}"""
        return json.loads(self._s.chunk(_id(field), name, index))

    def cell_record(self, manifold) -> dict:
        """what a result stored per grid unit of `manifold` records: {grid_tree: the id of the manifold whose stored grid it is (added now if it has none), grid_mode}"""
        return json.loads(self._s.cell_record(_id(manifold)))

    def trace_geodesic(self, length: float) -> dict:
        """the geodesic shot from the anchor along the heading for `length` (the surface's unit): positions [n x 3], each point's vertices and weights
        on the mesh, its length and whether it hit the boundary"""
        out = json.loads(self._s.trace_geodesic(float(length)))
        return {**out, **{k: np.asarray(out[k]) for k in ("positions", "vertices", "weights")}}

    def trace_field(self, steps: int = 1000, sense: int = 1) -> dict:
        """the field preset's field followed from the anchor (sense -1: against it): the vertices, and why it stopped"""
        out = json.loads(self._s.trace_field(int(steps), int(sense)))
        return {**out, "vertices": np.asarray(out["vertices"], np.int64)}

    def shortest_path(self, to: int) -> np.ndarray:
        """on a graph manifold, "straight": the shortest path from the anchor to vertex `to`"""
        return np.asarray(json.loads(self._s.shortest_path(int(to)))["vertices"], np.int64)

    def subscribe(self, callback):
        return self._s.subscribe(lambda text: callback(json.loads(text)))

    def be_sequencer(self, handle=None):
        """this copy orders the operations and writes through `handle` (nxr_neuro.open(dataset, mode="write")); None: each store opens its own writer"""
        self._s.be_sequencer(None if handle is None else handle._through())

    # ── the operations ──
    def open_subject(self, dataset, subject: str) -> dict:
        return self.do("open_subject", dataset=str(dataset), subject=subject)

    def open_release(self, name: str, version: str, content_hash: str, templates=(), edition: str = "full") -> dict:
        """OPEN A RELEASED PACKAGE BY REFERENCE (a template, a model): its name, version and content hash, found through `templates` (folders), NXR_TEMPLATE_PATH and the user
        setting, in this order. The package is opened where it stands, read only, its one subject the subject opened: nothing is copied or imported. Refused when none has the hash."""
        release = {"name": name, "version": version, "content_hash": content_hash, "edition": edition, "templates": [str(t) for t in templates]}
        return self.do("open_subject", release=release)

    def close_subject(self, subject: str) -> dict:
        return self.do("close_subject", subject=subject)

    def make_selection(self, manifold, cells=None, name: str | None = None, gesture: str = "", rank: int = 0, bidegree=None, *, distance: dict | None = None) -> dict:
        """A selection of `manifold`'s elements: the given `cells`, or a DISTANCE BALL, `distance={"centre": element, "radius": r, "unit": ...}` found by the manifold's own
        metric (a lattice or a line: closed form; a surface or a tetrahedral mesh: the heat method, which states `time_coefficient`, `boundary`, `mass` and, on a tetrahedral
        mesh, `metric`; a product: the factors' distances composed, with `placements`). The heat method's `solve` is "factor" (the default: sparse Cholesky factors) or
        "iterative" (preconditioned conjugate gradients with an incomplete Cholesky preconditioner: no fill, a small memory, a cost per source; it states `tolerance`, the relative
        residual, and `max_iterations`, and is refused when it misses the tolerance; the distances far from the centre differ from the factored ones by more than the tolerance (the
        heat solution there is below it), so use it for a ball, not for the whole manifold's distances)
        The cells picked are vertices by default; `rank` (1 to 3) names cells of that rank, `bidegree` (a product only: one rank a factor, a volume x a line's
        [3, 1]) the product's cells of that bidegree, above rank 3 (their numbers below that bidegree's count); a distance ball takes neither."""
        if (cells is None) == (distance is None):
            raise ValueError("make_selection takes the cells or a distance, one of the two")
        given = {**({} if name is None else {"name": name}), **({"rank": int(rank)} if rank else {}), **({"bidegree": [int(r) for r in bidegree]} if bidegree else {}),
                 **({} if distance is None else {"distance": distance})}
        op = self.propose("make_selection", gesture=gesture, manifold=_id(manifold), **given)
        if cells is not None:
            self.put_array(op["arguments"]["id"], cells)
        return self.apply(op)

    def eigensolve(self, surface, intrinsic=None, **options) -> dict:
        """THE HODGE-DIRAC EIGENSOLVE of a surface of one closed piece (a Manifold or its id), made in the session: its made objects' ids are
        `result["arguments"]["made"]` (line, eigenvalues, kinds, triangulation when no stored `intrinsic` is named, eigenvectors), each read with
        `object(id)` and stored with `store(id)`. `options` as the eigensolve definition states them: modes (3000), shift (absolute), sigma, slice (0),
        normalize (False), star1_floor, dense_limit (3000), precision (float32), mollify and flip_eps (1e-6, without `intrinsic`)"""
        given = {"surface": _id(surface), **({} if intrinsic is None else {"intrinsic": _id(intrinsic)}), **options}
        return self.do("eigensolve", **given)

    def exterior_calculus(self, surface, **options) -> dict:
        """THE EXTERIOR CALCULUS of a surface made in the session: its operator mesh (the intrinsic Delaunay triangulation; `mesh="embedded"` the input
        itself) and on it d0, d1, hodge0, hodge1, hodge2, hodge1Inverse, `laplacian` (the cotangent stiffness d0^T hodge1 d0) and `bending` (the bending operator, laplacian hodge0^-1 laplacian) as sparse operators; their ids in `result["arguments"]["made"]`. Options: mesh,
        mollify, flip_eps (1e-6)"""
        return self.do("exterior_calculus", surface=_id(surface), **options)

    def parametric(self, domain: dict, positions: list, coordinate_system=None, name=None) -> dict:
        """A PARAMETRIC SURFACE made on the CPU: the cells of `domain` with positions given by three formulas of the domain's coordinates, evaluated once.
        `domain` is `{"lattice": {"vertices": [nu, nv], "origin": [u0, v0], "spacing": [du, dv]}}` (L-M26: a triangulated lattice, two triangles a square,
        coordinates u v; origin [0, 0] and spacing [1, 1] by default) or `{"icosahedral": {"subdivisions": k}}` (L-M27: the unit sphere, 10 * 4^k + 2
        vertices, coordinates x y z); `positions` the formulas of x, y and z of the coordinate system, e.g. `["50*x", "50*y", "50*z"]` for a sphere of
        radius 50 or `["u", "v", "0"]` for a plane; `coordinate_system` its name or `{"name": ..., "unit": "mm"}`. The same domain and formulas make the
        same surface with the same id: `result["arguments"]["made"]["surface"]`; `session.object(id)` is the Manifold"""
        given = {"domain": domain, "positions": list(positions)}
        if coordinate_system is not None:
            given["coordinate_system"] = coordinate_system
        if name is not None:
            given["name"] = name
        return self.do("parametric", **given)

    def slice(self, volume, axis: str, index: int) -> dict:
        """A SLICE OF A VOLUME made in the session: the cells of the volume's lattice with `axis` (the name of one of its axes) at voxel `index`. Its made objects'
        ids are `result["arguments"]["made"]`: `first_line` and `second_line` (the two remaining factor lines, the later axis first: a product's first factor is
        fastest), `manifold` (their product, placed in millimetres: its `slice_of` says what it is the slice of and its `placement` where it is: `origin`, `first`,
        `second`, `normal`) and `operator` (a `restriction`, L-M14, from the volume to it). The values of a field on the volume are gathered by running it:
        `operations.execute({"fields": [field], "steps": [{"operator": op, "inputs": {"x": field.id}, "output": "slice"}], "held": ["slice"]})`; the slice keeps the
        other two axes in the volume's stored order (the later fastest). The same volume, axis and index make the same ids. Refused: an axis the volume lacks, an
        index outside it, a manifold that is no volume"""
        return self.do("slice", volume=_id(volume), axis=axis, index=int(index))

    def register_affine(self, moving, template, brain, **options) -> dict:
        """AN AFFINE REGISTRATION OF VOLUMES (L-M28) made in the session: `moving` and `template`, fields (one channel) on volumes, and `brain`, a field on the template's
        lattice, non-zero where its brain is. The options are those of the registration, each stated back with the function's value when not given: `levels`
        ([4, 2, 1], block sizes in voxels, coarse to fine), `iterations` ([200, 100, 50], Adam steps a level), `learning_rate` (0.01), `foreground` (0.05, the
        template's points read: values above this share of its maximum), `start_pitches` ([-30, -15, 0, 15, 30], degrees about the left-right axis), `start_rises`
        ([0, 20, 40], mm along the third axis above the centroids' offset), `head_level` (0.05, the moving volume's dark voxels for its head: at most this share of its
        99.9th percentile) and `max_cut` (0.01). Its made objects' ids are `result["arguments"]["made"]` and derive from the inputs and the options: `transition` (an
        operator from the template volume's millimetres to the moving volume's: one affine [3 x 4], the template's point p is the moving volume's point A p), `record`
        (a manifold of one point) and on it the scalar fields `loss` (1 - the normalised cross-correlation), `start_pitch`, `start_rise` and `cut_fraction`.
        Refused, naming cut_fraction, when more than `max_cut` of the template's brain falls outside the moving volume's head"""
        return self.do("register_affine", moving=_id(moving), template=_id(template), brain=_id(brain), **options)

    def carry_by_transition(self, transition, surfaces=None, field=None, **options) -> dict:
        """WHAT LIES IN A TRANSITION'S FROM VOLUME CARRIED INTO ITS TO VOLUME (L-M23, L-M25), made in the session: `transition`, an operator of layout transition
        (register_affine's: the template volume's millimetres to the moving volume's); `surfaces`, surface manifolds in the from volume's millimetres (each vertex
        through the affine, the faces kept); `field`, a field on the from volume's lattice (a template's brain mask), read at every voxel of the to volume through
        the inverse affine with `interpolation` ("nearest" or "trilinear": it has no default) and `fill` (0) outside the from lattice; with `level`, values at or
        above it are 1 and the others 0. At least one of `surfaces` and `field`. Its made objects' ids are `result["arguments"]["made"]` and derive from the
        inputs and the options: `surface_0`, `surface_1`, ... and `field`, in the to volume."""
        given = {"transition": _id(transition)}
        if surfaces is not None:
            given["surfaces"] = [_id(s) for s in surfaces]
        if field is not None:
            given["field"] = _id(field)
        return self.do("carry_by_transition", **given, **options)

    def interpolate_sensors(self, from_points, to, **options) -> dict:
        """A TOPOGRAPHY AS A CONTINUOUS MAP (L-M23), made in the session: the spherical spline of Perrin et al. (1989) of the values at `from_points`, a points manifold (the
        sensors), onto `to`, a surface or points manifold in the same coordinate system (a sensor surface made from the sensors' points, a sphere or hull made of them, any
        surface). Made: a dense operator [to cells x sensors] (`result["arguments"]["made"]["interpolation"]`) from the sensors to `to`: applied to a field on the sensors it gives
        the field on `to`, and it composes with the rest of a chain. Options, each stated in the operator's producer: `stiffness` (4: the order of the spline), `legendre_terms` (50),
        `regularization` (1e-5, added to the sensors' kernel diagonal) and `centre` (three numbers in the points' frame; omitted: the centre of the sphere fitted to the sensors).
        Equal to MNE-Python's interpolation matrix. Refused: different coordinate systems, fewer than four sensors, an option out of range."""
        return self.do("interpolate_sensors", **{"from": _id(from_points), "to": _id(to)}, **options)

    def fit_sphere(self, points, **options) -> dict:
        """The sphere a set of points lies on (L-M23, nxr::optimisation::fitSphere): ``points`` a manifold with positions; ``cost`` "geometric" (the default) or
        "algebraic". Nothing is made: the answer is the applied operation's ``note``, the JSON {centre, radius, cost, rms_distance, unit, coordinate_system, points}."""
        return self.do("fit_sphere", points=_id(points), **options)

    def repair_white_pial(self, white, pial, gap: float, **options) -> dict:
        """A WHITE AND PIAL PAIR REPAIRED (L-M29) made in the session: `white` and `pial`, surface manifolds of one topology (the same faces), `gap` (above 0, in the
        positions' unit: it has no default). A pair with nothing to repair is made as it was; otherwise the white is untangled (`max_rounds`, 100; then, when crossings
        remain, its SMOOTHING FALLBACK: `smoothing_times`, default 1, 2, 4, 8, 16, 32, 64, above 0 and increasing, the empty list none; `smoothing_rings`, 2), the pial
        started just outside it, and both flowed back toward the inputs under the non-crossing barrier (`share` 0.9, `least` 0 meaning a thousandth of the mean edge, `step_share` 0.5, `tolerance` 0.001, `max_steps`
        500; `gap_within_surface` True, the gap kept within each surface too: False, between the white and the pial only; `band` 1e-6, relative, a pair within it (or within the
        resolution) below the gap counts as at the gap and is not brought closer; `resolution` 0, a distance below which a pair is not brought closer at all). Its made objects' ids are `result["arguments"]["made"]` and derive from the inputs and the options: `white` and `pial` (the repaired surfaces, manifolds
        named as the inputs with " repaired") and `record` (a manifold of one point) with the scalar fields: the counts `white_crossing`, `pial_crossing`,
        `white_outside`, `pial_inside` and `white_pial_crossing` (faces crossing the OTHER surface) before (`<count>_before`) and after (`<count>_after`);
        `untangle_rounds`, `smoothing_time` (0: none) and `smoothed_vertices`; `fold_time` and `fold_vertices` (0: none); `offset` (the pial's start; 0: nothing repaired), `steps`, `held`, `reached`;
        `mean_moved` and `largest_moved` (from the inputs)"""
        return self.do("repair_white_pial", white=_id(white), pial=_id(pial), gap=gap, **options)

    def thickness(self, white, pial, cap: float) -> dict:
        """THE CORTEX'S THICKNESS (L-ME18, the composite of the closest points) made in the session: `white` and `pial`, surface manifolds of one topology (the same
        faces), and `cap` (above 0, in the positions' unit: it has no default). Its id is `result["arguments"]["made"]["thickness"]` and derives from the inputs and
        the cap: a scalar field on the pial's vertices, the mean of the distance from each white vertex to the pial and from the pial vertex to the white,
        capped at `cap`, in the positions' unit (the pial's coordinate system unit)"""
        return self.do("thickness", white=_id(white), pial=_id(pial), cap=cap)

    def lattice_fourier(self, direction: str, *, field=None, spectrum=None, volume=None, read_shape=None) -> dict:
        """THE FOURIER TRANSFORM OF A FIELD ON A LATTICE (L-B01 on a lattice's three axes) made in the session; `direction` is "forward" or "inverse" (it has no default).
        forward (`field`: one real channel on a volume): the half spectrum of its lattice, made as `result["arguments"]["made"]`: `frequencies` (a points manifold, one a bin,
        its positions the signed frequencies along the lattice's axes in cycles per mm), `spectrum` (a complex field on them: numpy rfftn's unscaled values) and `radius`
        (the frequency radius |k|, a real field: the coordinate every gain on a lattice is a function of). inverse (`spectrum` and the `volume` it was made from): `values`,
        a real field on the volume, or on a finer lattice (`lattice`, made) when `read_shape` states its three counts, each at least the volume's: the spectrum zero-padded
        (band-limited interpolation), the same first point and the step divided by the count ratio. Its ids derive from the inputs and the options"""
        given = {"direction": direction, **({} if field is None else {"field": _id(field)}), **({} if spectrum is None else {"spectrum": _id(spectrum)}),
                 **({} if volume is None else {"volume": _id(volume)}), **({} if read_shape is None else {"read_shape": [int(n) for n in read_shape]})}
        return self.do("lattice_fourier", **given)

    def lattice_bank(self, spectrum, volume, members, riesz_order: int, read_shape=None) -> dict:
        """A BANK READ ON A LATTICE (L-F02 on the lattice's frequency radius) made in the session: `spectrum` (made by `lattice_fourier`), the `volume` it was made from, `members` (a list of
        {"shape": a real shape of one coordinate of the shared gain library, "parameters": {name: number}, "multiplier": number (no default)}: each one a level) and `riesz_order` (no default): 0 the
        band alone, 1 the band and its three Riesz parts i k_a / |k| times it (even and odd parts of the monogenic signal), 2 the Riesz transform twice (-k_a k_b / |k|^2 times the band:
        the six components of a Hessian when the band is lambda exp(-lambda s^2 / 2)). A shape of a wavenumber (log_gabor, gaussian, ...) is evaluated at |k| in cycles per mm; a shape of lambda
        (heat, mexhat_scale, mexican_hat, ...) at (2 pi |k|)^2. `read_shape` (three counts, each at least the volume's) reads at a finer lattice (the spectrum zero padded; `made["lattice"]`).
        `result["arguments"]["made"]`: `band`, or `even`, `odd_0`, `odd_1`, `odd_2`, or `h_00`, `h_11`, `h_22`, `h_01`, `h_02`, `h_12`: fields on the volume of [voxels x levels] values; `levels`
        (a points manifold, one a level) and `noise_gain` (on it: sqrt(mean over the source lattice's frequencies of the gain squared), what white noise of unit variance is scaled by)"""
        given = {"spectrum": _id(spectrum), "volume": _id(volume), "members": members, "riesz_order": int(riesz_order),
                 **({} if read_shape is None else {"read_shape": [int(n) for n in read_shape]})}
        return self.do("lattice_bank", **given)

    def lattice_symmetric_eigen(self, h_00, h_11, h_22, h_01, h_02, h_12) -> dict:
        """THE EIGEN-DECOMPOSITION OF A SYMMETRIC 3 x 3 FIELD (L-P12) at every voxel and level, made in the session: the six components (fields on one volume, [voxels x levels], e.g. a bank's
        order-2 read). `made`: `largest`, `middle`, `smallest` (eigenvalues, descending) and `direction_0`, `direction_1`, `direction_2` (the unit eigenvector of the largest; its first non-zero
        component positive: an axis, not an arrow)"""
        return self.do("lattice_symmetric_eigen", h_00=_id(h_00), h_11=_id(h_11), h_22=_id(h_22), h_01=_id(h_01), h_02=_id(h_02), h_12=_id(h_12))

    def lattice_argmax_levels(self, score, level_values, logarithmic: bool) -> dict:
        """THE BEST LEVEL OF A BANK (L-P13) at every voxel, made in the session: `score` (a field [voxels x levels]), `level_values` (the value of each level) and `logarithmic` (no default: the
        refinement between levels is on the logarithm of the values). `made`: `best` (the best score), `level` (the level value refined by a parabola through the best and its neighbours, limited to
        half a step; the first and last levels are not refined) and `index`"""
        return self.do("lattice_argmax_levels", score=_id(score), level_values=[float(v) for v in level_values], logarithmic=bool(logarithmic))

    def lattice_monogenic(self, even, odd_0, odd_1, odd_2) -> dict:
        """THE MONOGENIC SIGNAL (L-T02 on a lattice) of a bank's order-1 read, made in the session: `even` and the three `odd_*` parts. `made`: `amplitude` sqrt(f^2 + |R|^2), `phase`
        atan2(|R|, f) in [0, pi] (pi at the centre of a dark sheet) and `orientation_0..2` (R / |R|; not a number where |R| = 0), each [voxels x levels]"""
        return self.do("lattice_monogenic", even=_id(even), odd_0=_id(odd_0), odd_1=_id(odd_1), odd_2=_id(odd_2))

    def lattice_clip(self, field, level: float) -> dict:
        """A FIELD CUT AT A LEVEL (L-P02 on a lattice: the minimum with a constant), made in the session: `field` on a volume and `level` (no default; the value above which it is cut, for
        example the grey-matter level, so that bright tissue's contrast is not read as a sheet). `made`: `clipped`"""
        return self.do("lattice_clip", field=_id(field), level=float(level))

    def cross_spectrum(self, draws, right_draws=None) -> dict:
        """A CROSS-SPECTRUM AS A FIELD ON M x M (L-M40), made in the session and held as its DRAWS: `draws` a complex field on a manifold M, [cells x draws]; C(x, y) = sum over the draws of
        z(x) conj(z(y)), Hermitian by construction. With `right_draws` (a second field of the same shape on M) C(x, y) = sum l(x) conj(r(y)), not Hermitian. The dense values are never formed: a
        read of a region sums the draws for it. `made`: `spectrum`, a field on the product of M with itself, its values [cells x cells] flat with the first factor fastest"""
        return self.do("cross_spectrum", draws=_id(draws), **({} if right_draws is None else {"right_draws": _id(right_draws)}))

    def product_swap(self, spectrum) -> dict:
        """THE SWAP OF THE TWO FACTORS (L-E14) of a cross-spectrum, (swap C)(x, y) = C(y, x); for a Hermitian one its conjugate. `made`: `swapped`"""
        return self.do("product_swap", spectrum=_id(spectrum))

    def diagonal_pullback(self, spectrum) -> dict:
        """THE PULLBACK TO THE DIAGONAL (L-M41), C(x, x): the power of a cross-spectrum, a field on M (real when Hermitian, else complex). `made`: `power`"""
        return self.do("diagonal_pullback", spectrum=_id(spectrum))

    def phase_current(self, spectrum, interpolation=None, triangulation=None) -> dict:
        """THE PHASE CURRENT (L-D12) Im C(tip, tail) on the oriented edges M names (a manifold that names none is refused), a real field on its edges: A^2 sin of the phase step of a wave. `made`: `current`.
        With `interpolation` (a dense operator T from the factor to a surface) and `triangulation` (that surface, naming its edges): Im (T C T^T)(tip, tail) on its edges."""
        if interpolation is None and triangulation is None:
            return self.do("phase_current", spectrum=_id(spectrum))
        return self.do("phase_current", spectrum=_id(spectrum), interpolation=_id(interpolation), triangulation=_id(triangulation))

    def flow_split(self, current, surface, eigenvalues, kinds, eigenvectors, **options) -> dict:
        """THE HODGE SPLIT OF AN EDGE CURRENT (L-E10) on a surface's stored Hodge-Dirac modes, the part beyond the kept modes by the two Poisson solves (Neumann for the gradient
        potential, Dirichlet for the rotational stream function on an open surface). `options`: mollify, flip_eps, star1_floor (the solve's construction options). `made`: potential,
        stream, gradient_part, rotational_part, vertex_current, magnitude, coefficients, and the star1 energies (whole, gradient,
        rotational, beyond the kept modes) as `energies` on the line `parts`"""
        return self.do("flow_split", current=_id(current), surface=_id(surface), eigenvalues=_id(eigenvalues), kinds=_id(kinds), eigenvectors=_id(eigenvectors), **options)

    def standing_patterns(self, spectrum, count: int) -> dict:
        """THE STANDING PART OF A CROSS-SPECTRUM, split from the travelling part and analysed apart (L-M04): the `count` leading eigenvectors of Re C (no default) with their shares of
        its trace, and the off-diagonal energies of the standing part (Re C) and the travelling part (Im C) with their shares; per member (cross_spectrum_band's `events`) the
        same energies and shares, and the travelling energy summed over the members against the net. `made`: patterns, pattern_numbers, eigenvalues, shares,
        parts, energies, balance, events, event_energies, event_balance, sums, travelling_energies"""
        return self.do("standing_patterns", spectrum=_id(spectrum), count=int(count))

    def near_diagonal(self, spectrum, rings: int) -> dict:
        """THE CROSS-SPECTRUM NEAR THE DIAGONAL (L-M42): the pairs of cells within `rings` edges of each other (no default; both orders, the diagonal included; M's named edges). `made`: `pairs`
        (a points manifold, positions (first cell, second cell, 0)) and `values` (a complex field on it)"""
        return self.do("near_diagonal", spectrum=_id(spectrum), rings=int(rings))

    def product_gain(self, spectrum, left_gain, right_gain) -> dict:
        """A SEPARABLE GAIN (L-E15) h_left(x) h_right(y) on the cells (the modes, for a spectrum on a line of modes): `left_gain`, `right_gain` float64 fields on M. `made`: `gained`, still held as draws"""
        return self.do("product_gain", spectrum=_id(spectrum), left_gain=_id(left_gain), right_gain=_id(right_gain))

    def product_laplacian(self, spectrum, eigenvalues) -> dict:
        """THE PRODUCT LAPLACIAN (L-E13) of a spectrum on a line of eigenmodes: the gain lambda_a + lambda_b from the factor's `eigenvalues` (a float64 field on M), exact, twice the draws. `made`: `laplacian`"""
        return self.do("product_laplacian", spectrum=_id(spectrum), eigenvalues=_id(eigenvalues))

    def product_complex(self, factors) -> dict:
        """THE PRODUCT COMPLEX (L-M40) of `factors` (ids of points, line or surface manifolds), assembled: small products only. `made`: `degrees` (a points manifold, one a degree) and on it `cells`
        and `betti` (integers) and `residual` (the largest entry of d d)"""
        return self.do("product_complex", factors=[_id(f) for f in factors])

    def cross_spectrum_band(self, spectrum, *, bin: int | None = None, gains=None, shape: str | None = None, parameters: dict | None = None, events=None,
                            event_chunks: str | None = None, member: int | None = None) -> dict:
        """A BIN OR A BAND OF A CROSS-SPECTRUM ON M x M x F (L-E15, a weighting of the bins), held as its draws: sum_f g(f)^2 C(f), a cross-spectrum on M x M, still held as draws.
        The band is exactly one of `bin` (a bin's index), `gains` (g(f), one a bin) or `shape` with `parameters` (a shape of the gain library at each bin's frequency); no default.
        Only the band's bins are read from the draws. `made`: `band`. With `events` (a selection of spans on the recording's time line) and `event_chunks` (centre, overlapping
        or inside: which chunks an event holds; no default), one member an event (the sum over its chunks), and `made` adds `members`.
        THE BAND'S OWN TIME CELLS: with `member` (a band of a filterbank analysis's bank), `spectrum` is that analysis's `coefficients` (on sensors x its time grid) and the band is
        its member: C = sum over the time cells of dtau z z^H; with `events`, each event sums the cells whose time lies in its span, at the grid's resolution whatever the chunks were
        (`event_chunks` is not read)."""
        if member is not None:
            if bin is not None or gains is not None or shape is not None or event_chunks is not None:
                raise ValueError("cross_spectrum_band: with `member` the band is the analysis's member; `bin`, `gains`, `shape` and `event_chunks` are not read")
            arguments = {"coefficients": _id(spectrum), "member": int(member)}
            if events is not None:
                arguments["events"] = _id(events)
            return self.do("cross_spectrum_band", **arguments)
        given = [k for k, v in (("bin", bin), ("gains", gains), ("shape", shape)) if v is not None]
        if len(given) != 1:
            raise ValueError("cross_spectrum_band: the band is exactly one of `bin`, `gains` or `shape`")
        arguments = {"spectrum": _id(spectrum)}
        if bin is not None:
            arguments["bin"] = int(bin)
        elif gains is not None:
            arguments["gains"] = [float(g) for g in gains]
        else:
            arguments["shape"] = str(shape)
            arguments["parameters"] = {k: float(v) for k, v in (parameters or {}).items()}
        if events is not None:
            arguments["events"] = _id(events)
            if event_chunks is not None:
                arguments["event_chunks"] = str(event_chunks)
        return self.do("cross_spectrum_band", **arguments)

    def mode_power(self, spectrum, interpolation, eigenvalues, kinds, eigenvectors, mass) -> dict:
        """THE POWER OF A CROSS-SPECTRUM ON A SURFACE'S MODES (L-ME06, the spatial spectrum): p_k = (A C A^H)_kk with A = R T composed once, T `interpolation` (a dense operator from the
        spectrum's factor to the surface) and R the analysis rows of the constant and the exact modes of the surface's solve at unit mass norm (`mass`: the vertex mass). With every mode
        kept, sum_k p_k = tr(T C T^H M). `made`: `modes` (a line of the kept modes), `eigenvalues` and `power` on it"""
        return self.do("mode_power", spectrum=_id(spectrum), interpolation=_id(interpolation), eigenvalues=_id(eigenvalues), kinds=_id(kinds), eigenvectors=_id(eigenvectors), mass=_id(mass))

    def sheet_position(self, even, odd_0, odd_1, odd_2, noise_volume, members, *, noise_sigma: float, noise_multiple: float, regularisation: float, energy_tie_break: float,
                       structure_sigma: float, suppression_step: float, congruency_threshold: float) -> dict:
        """WHERE A THIN DARK SHEET LIES (L-S13, a proposal for the library), made in the session from a bank's order-1 read (`even`, `odd_0..2`) of the `members` (the bank's, one level each;
        the noise of each from `noise_volume`, the volume the bank's spectrum was made from): the phase congruency, its ridge across the sheet along the normal of the structure tensor
        smoothed at `structure_sigma`, compared `suppression_step` either side, above `congruency_threshold`. Every number is stated (no defaults). `made`: `congruency`, `score`, `position`
        (1 on the ridge, 0 elsewhere) and `normal_0..2`"""
        return self.do("sheet_position", even=_id(even), odd_0=_id(odd_0), odd_1=_id(odd_1), odd_2=_id(odd_2), noise_volume=_id(noise_volume), members=members, noise_sigma=float(noise_sigma),
                       noise_multiple=float(noise_multiple), regularisation=float(regularisation), energy_tie_break=float(energy_tie_break), structure_sigma=float(structure_sigma),
                       suppression_step=float(suppression_step), congruency_threshold=float(congruency_threshold))

    def sheet_width(self, position, normal_0, normal_1, normal_2, largest, lowpass, *, reference_sigma: float, blur_sigma: float, outside_ratio: float, probe_distance: float,
                    minimum_contrast: float, lookup_points: int) -> dict:
        """THE WIDTH OF A SHEET AT ITS POSITION (L-ME20, a proposal for the library), made in the session: the mass of a blurred box at one fixed scale `reference_sigma` (the Hessian's largest
        eigenvalue `largest` over the contrast read from `lowpass` at `probe_distance` either side along the normal, with `blur_sigma`, `outside_ratio` and `minimum_contrast`), through a table of
        `lookup_points`. Every number is stated. `made`: `width` (mm; not a number off the position)"""
        return self.do("sheet_width", position=_id(position), normal_0=_id(normal_0), normal_1=_id(normal_1), normal_2=_id(normal_2), largest=_id(largest), lowpass=_id(lowpass),
                       reference_sigma=float(reference_sigma), blur_sigma=float(blur_sigma), outside_ratio=float(outside_ratio), probe_distance=float(probe_distance),
                       minimum_contrast=float(minimum_contrast), lookup_points=int(lookup_points))

    def homology(self, manifold=None, *, boundary=None, field=None, threshold: float | None = None) -> dict:
        """A MANIFOLD'S BETTI NUMBERS (L-ME19: b0 pieces, b1 independent loops, b2 cavities, over the field with two elements), found on request and kept as its rows
        (in the open subject's package when it is stored, on the made object otherwise). `manifold` alone: a surface, tetrahedral mesh, graph, points, line, volume or
        a product (its factors' numbers multiplied); one that has rows already is answered from them, reading no array. `boundary`: the operator of cells 1 to 2 of a
        surface whose edges are named by an operator (an intrinsic triangulation); refused without it, with the reason. Or `field` (one channel on a volume) with
        `threshold` (no default): the voxels above it are the mask, as closed cubes, and the numbers are made as a record (`result["arguments"]["made"]`: `record`, a
        manifold of one point, with the scalar fields `b0`, `b1` and `b2`). The result's `betti` is the list by rank and `euler_characteristic` its alternating sum"""
        import json
        if field is not None:
            op = self.do("homology", field=_id(field), threshold=threshold)
        else:
            op = self.do("homology", manifold=_id(manifold), **({} if boundary is None else {"boundary": _id(boundary)}))
        if op.get("result") == "applied" and op.get("note"):
            op.update(json.loads(op["note"]))
        return op

    def repair_shells(self, shells, gap, **options) -> dict:
        """NESTED CLOSED SURFACES REPAIRED (L-M29) made in the session: `shells`, at least two surface manifolds (ids or manifolds), innermost first, each with its own faces
        (they need not share a topology); `gap` (above 0, in the positions' unit: it has no default), one number for every neighbouring pair or a list with one for each;
        `max_rounds` (100, rounds of averaging that remove a shell's self-intersections) and `max_passes` (8, passes until one moves nothing). Every vertex of an inner shell
        ends at least `gap` inside the next shell and every vertex of an outer at least `gap` outside the inner (vertex to surface; the gap between two EDGES is not
        guaranteed: `check_shells` measures it exactly). Holes and handles are not repaired: `check_shells` reports them. Its made objects' ids are
        `result["arguments"]["made"]`: `shell_0`, `shell_1`, ... (the repaired surfaces, named as the inputs with " repaired") and `record` (a manifold of one point) with the
        scalar fields `passes`, `settled` (1 when the last pass moved nothing) and, before (`<count>_before`) and after (`<count>_after`), `self_crossing`, `crossing`
        (between shells), `nesting_violations`, `within_gap` and `least_gap` (exact, edge to edge included)"""
        return self.do("repair_shells", shells=[_id(s) for s in shells], gap=gap, **options)

    def check_shells(self, shells, gap) -> dict:
        """NESTED CLOSED SURFACES CHECKED (L-M29) made in the session: the same `shells` and `gap` as `repair_shells`, nothing moved. The made `record` (a manifold of one
        point; ids in `result["arguments"]["made"]`) has, for each shell i, the scalar fields `shell_i_closed` (1 when no edge is in one face or in more than two),
        `shell_i_b0`, `shell_i_b1`, `shell_i_b2` (the Betti numbers: pieces, independent cycles, closed sheets; a vertex in no face counts in b0), `shell_i_self_crossing`,
        `shell_i_boundary_edges` and `shell_i_nonmanifold_edges`; and for each neighbouring pair k `pair_k_crossing`, `pair_k_inner_not_inside`, `pair_k_outer_not_outside`,
        `pair_k_within_gap`, `pair_k_vertex_gap` (the least signed distance of a vertex to the other shell, negative on the wrong side) and `pair_k_least_gap` (exact)"""
        return self.do("check_shells", shells=[_id(s) for s in shells], gap=gap)

    def restrict_to_mesh(self, positions, mesh) -> dict:
        """A SURFACE PLACED FROM A POSITIONS FIELD (L-M14, a restriction to a block of rows), made in the session: `positions` a field [vertices x 3] on a manifold that
        holds the vertices of several meshes one block after another, `mesh` one of those meshes (a surface of the same package). The block is the one the package's
        description states for the positions' manifold under the mesh's name (its `vertex_blocks`). The made surface (`result["arguments"]["made"]["surface"]`) has
        the field's rows of that block as its positions, the mesh's faces, the positions' manifold's coordinate system as its frame and the field's unit. Refused, with
        the reason, when the package states no block for the mesh, the manifold has no coordinate system or the field has no unit"""
        return self.do("restrict_to_mesh", positions=_id(positions), mesh=_id(mesh))

    def filterbank_design(self, manifold, lines, members=None, **options) -> dict:
        """THE FILTERBANK DESIGN of a manifold (its graph, time or joint filterbank, Manifold.filterbank()) made in the session: each member's gains a
        diagonal operator on the spectral points. `lines`: one a factor, an eigenvalue factor's eigenvalues Field (lambda), a frequency factor's frequency
        line; a product's gains lie on the product of the lines (`result["arguments"]["made"]["on"]`). The filters' ids: `made["filter_<member>"]`.
        `members` (default every one); options: mode, ratio, grid_cell_vertices, grid_cell_samples, half_width"""
        given = {"manifold": _id(manifold), "lines": [_id(l) for l in lines], **({} if members is None else {"members": [int(m) for m in members]}), **options}
        return self.do("filterbank_design", **given)

    def combine(self, how: str, first: str, second: str, name: str | None = None, gesture: str = "") -> dict:
        return self.do("combine_selections", gesture=gesture, how=how, first=first, second=second, **({} if name is None else {"name": name}))

    def select(self, id: str | None = None) -> dict:
        return self.do("select", id=id)

    def store(self, made, name: str | None = None, subject: str | None = None, *, primary: bool | None = None, left_vertices: int | None = None,
              sphere=None, atlas_codes=None, atlases=None, description: str | None = None, producer: str | None = None, by: str | None = None) -> dict:
        """store a made object under its id: a selection made in the session (its id), or a MADE manifold or field (the object: a made product's made
        factors and a made field's made manifold are stored with it); `subject`: the open subject to store it in (default: the subject its stored inputs
        lie in, else the one open). A made SURFACE's options, as `add surface` takes them: `primary`, `left_vertices`, `sphere` (a made surface, vertex for
        vertex: its registration sphere), `atlas_codes` [atlases x n] (ints) with `atlases` (their list {family, levels, colours}); a made FIELD's:
        `description`, `producer` (JSON text); either's `by` (the author)"""
        if not isinstance(made, str):
            self._s.put_made(made)
        if sphere is not None:
            self._s.put_made(sphere)
            sphere = sphere.id
        if atlas_codes is not None:
            key = f"{_id(made)}:atlas_codes"
            self.put_array(key, atlas_codes)
            atlas_codes, atlases = key, json.dumps(atlases) if not isinstance(atlases, str) else atlases
        given = dict(name=name, subject=subject, primary=primary, left_vertices=None if left_vertices is None else int(left_vertices), sphere=sphere,
                     atlas_codes=atlas_codes, atlases=atlases, description=description, producer=producer, by=by)
        return self.do("store", id=_id(made), **{k: v for k, v in given.items() if v is not None})

    def set_address(self, manifold, vertex=None, space_level=None, time_level=None, time_cell=None) -> dict:
        given = dict(vertex=vertex, space_level=space_level, time_level=time_level, time_cell=time_cell)
        return self.do("set_address", manifold=_id(manifold), **{k: int(v) for k, v in given.items() if v is not None})

    def set_grid_mode(self, kind: str = "dyadic", ratio: int = 2, grid_cell_vertices: int = 0, grid_cell_samples: int = 0) -> dict:
        return self.do("set_grid_mode", kind=kind, ratio=int(ratio), grid_cell_vertices=int(grid_cell_vertices), grid_cell_samples=int(grid_cell_samples))

    def store_grid_tree(self, manifold) -> dict:
        """the grid of a surface (a graph manifold) stored before grids were stored with it, added to it (io's add_grid: its arrays in its node, its record in its row); nothing when it has one"""
        return self.do("store_grid_tree", manifold=_id(manifold))

    def coarser(self, part: str) -> dict:
        return self.do("address_coarser", part=part)

    def finer(self, part: str) -> dict:
        return self.do("address_finer", part=part)

    def move(self, part: str, cell: int) -> dict:
        return self.do("address_move", part=part, cell=int(cell))

    def level(self, part: str, level: int) -> dict:
        return self.do("address_level", part=part, level=int(level))

    def seek(self, time: float) -> dict:
        return self.do("seek", time=float(time))

    def set_rate(self, rate: float) -> dict:
        return self.do("set_rate", rate=float(rate))

    def play(self) -> dict:
        return self.do("play")

    def pause(self, time: float | None = None) -> dict:
        return self.do("pause", **({} if time is None else {"time": float(time)}))

    def set_loop(self, on: bool) -> dict:
        return self.do("set_loop", on=bool(on))

    def set_span(self, span=None) -> dict:
        return self.do("set_span", span=None if span is None else [float(span[0]), float(span[1])])

    def set_clip_span(self, span=None) -> dict:
        return self.do("set_clip_span", span=None if span is None else [float(span[0]), float(span[1])])

    def set_cell_span(self, span=None) -> dict:
        """the address's time cell moved to the cell holding the span's centre (a cell picked on a time ruler); the cursor stays; None: back to the cursor's cell"""
        return self.do("set_cell_span", span=None if span is None else [float(span[0]), float(span[1])])

    def set_navigation_preset(self, preset: str, field=None, threshold: float | None = None, screen=None) -> dict:
        """screen, anatomical, geodesic or field (`field`: a vector field on the surface, or its id); the heading is read from it at the anchor.
        `screen` ({right, up, view}: three 3-vectors, the host's) is what the screen preset reads"""
        return self.do("set_navigation_preset", preset=preset, **({} if field is None else {"field": _id(field)}),
                       **({} if threshold is None else {"threshold": float(threshold)}), **_screen(screen))

    def set_heading(self, angle: float) -> dict:
        return self.do("set_heading", angle=float(angle))

    def turn_left(self, screen=None) -> dict:
        return self.do("turn_left", **_screen(screen))

    def turn_right(self, screen=None) -> dict:
        return self.do("turn_right", **_screen(screen))

    def step_forward(self, part: str | None = None, neighbour: int | None = None, field=None, screen=None) -> dict:
        """one step at the address's level along the heading (a line: along time; a graph manifold: to `neighbour` or along `field`'s steepest edge);
        under the screen preset `screen` ({right, up, view}: three 3-vectors, the host's) is what the heading is read from"""
        return self.do("step_forward", **_step(part, neighbour, field), **_screen(screen))

    def step_backward(self, part: str | None = None, neighbour: int | None = None, field=None, screen=None) -> dict:
        return self.do("step_backward", **_step(part, neighbour, field), **_screen(screen))

    # ── the display layers ──
    def add_display_layer(self, kind: str, object=None, manifold=None, level: int | None = None, name: str | None = None, looks: dict | None = None,
                          slots: dict | None = None, opacity: float | None = None, mask=None, index: int | None = None, params: dict | None = None,
                          gesture: str = "") -> dict:
        """kind field, selection, labelling (`object`), grid (`manifold`, `level`), surface (`manifold`), address or heading; on top unless `index`"""
        given = dict(name=name, looks=looks, slots=slots, opacity=None if opacity is None else float(opacity), mask=_id(mask),
                     index=None if index is None else int(index), params=params)
        shows = dict(kind=kind, object=_id(object), manifold=_id(manifold), level=None if level is None else int(level))
        return self.do("add_display_layer", gesture=gesture, shows=shows, **{k: v for k, v in given.items() if v is not None})

    def remove_display_layer(self, id: str, gesture: str = "") -> dict:
        return self.do("remove_display_layer", gesture=gesture, id=id)

    def update_display_layer(self, id: str, gesture: str = "", **changes) -> dict:
        """any of name, opacity, mask (None: none), shows (another object of the same kind: dict(kind=..., object=...))"""
        return self.do("update_display_layer", gesture=gesture, id=id, **{k: _id(v) if k == "mask" else v for k, v in changes.items()})

    def set_visible(self, id: str, visible: bool, gesture: str = "") -> dict:
        return self.do("set_visible", gesture=gesture, id=id, visible=bool(visible))

    def move_display_layer(self, id: str, index: int, gesture: str = "") -> dict:
        return self.do("move_display_layer", gesture=gesture, id=id, index=int(index))

    def set_look(self, id: str, look: dict, form: str | None = None, gesture: str = "") -> dict:
        """merge `look`'s keys into the look of `form` (a field's form id; None for every other kind's one look)"""
        return self.do("set_look", gesture=gesture, id=id, look=look, **({} if form is None else {"form": form}))

    def set_slot(self, id: str, slot: str, form: str | None, gesture: str = "") -> dict:
        return self.do("set_slot", gesture=gesture, id=id, slot=slot, form=form)

    def set_active_display_layer(self, id: str | None = None) -> dict:
        return self.do("set_active_display_layer", id=id)

    @property
    def history_limit(self) -> int:
        """the undo steps kept (default 200; 0: no limit); a new step past it drops the oldest. Every copy of a session uses the same limit"""
        return self._s.history_limit

    @history_limit.setter
    def history_limit(self, limit: int) -> None:
        self._s.history_limit = limit

    def undo(self, gesture: str = "") -> dict:
        """`gesture`: the gesture the undo opens (later operations carrying it change the restored present in place and keep the redo)"""
        return self.do("undo", gesture=gesture)

    def redo(self, gesture: str = "") -> dict:
        return self.do("redo", gesture=gesture)


class Transport:
    """A message transport for a Replica: `send(structured: dict, buffers: list[bytes])` is the host's (a widget's comm, a pipe); the host calls `receive`
    for each message that arrives and `closed()` when the link goes down."""

    def __init__(self, send):
        self._t = _core._CallbackTransport(lambda text, buffers: send(json.loads(text), buffers))

    def receive(self, structured, buffers=()) -> None:
        self._t.receive(structured if isinstance(structured, str) else json.dumps(structured), [bytes(b) for b in buffers])

    def closed(self) -> None:
        self._t.closed()

    open = property(lambda self: self._t.open)


class Loopback:
    """Two copies in one process (tests): ends `a` and `b`; `pump()` delivers what was sent, in order; `close()` takes the link down."""

    def __init__(self):
        self._l = _core._Loopback()
        self.a, self.b = self._l.a, self._l.b

    def pump(self) -> int:
        return self._l.pump()

    def close(self) -> None:
        self._l.close()


class Replica:
    """`session` kept identical with the other copies: role "sequencer" (orders the operations, echoes them; the kernel) or "follower" (its operations are
    proposed and applied when echoed; a follower's method returns the operation with result "proposed"). `diverged` is empty while the copies agree.
    `datasets=False`: a follower that reads no dataset (a browser's copy): its sequencer sends it the rows of what comes into play, and it reads arrays
    through the sequencer."""

    def __init__(self, session: Session, role: str = "follower", datasets: bool = True):
        self.session = session
        self._r = _core._Replica(session._s, role, bool(datasets))

    def connect(self, transport) -> None:
        self._r.connect(getattr(transport, "_t", transport))

    def read(self, object, name: str, done, start=(), stop=()) -> None:
        """an array of an object (a region [start, stop)): a follower's read through the sequencer; a sequencer's of what a copy that joined made and holds
        (a result computed on its device). `done(structured, buffers)`"""
        self._r.read(_id(object), name, [int(v) for v in start], [int(v) for v in stop], lambda text, buffers: done(json.loads(text), buffers))

    def read_cells(self, field, space_level: int, time_level: int, cells, done, name: str = "values") -> None:
        """a field's values at joint grid cells [(space cell, time cell)], read by the sequencer: `done(structured, buffers)`, the elements of each cell in
        the grid's order (structured["counts"] a cell), or a refusal"""
        self._r.read_cells(_id(field), int(space_level), int(time_level), [(int(s), int(t)) for s, t in cells],
                           lambda text, buffers: done(json.loads(text), buffers), name)

    def read_chunk(self, field, done, index: int, name: str = "values") -> None:
        """a follower: time chunk `index` of a field's array (Session.chunk), read through the sequencer, which keeps the last chunks read resident:
        `done(structured, buffers)`, structured["start"], ["stop"], ["resident"]"""
        self._r.read_chunk(_id(field), name, int(index), lambda text, buffers: done(json.loads(text), buffers))

    resident_chunks = property(lambda self: self._r.resident_chunks, lambda self, n: setattr(self._r, "resident_chunks", int(n)),
                               doc="a sequencer: the chunks it keeps resident (default 4; 0: none)")
    role = property(lambda self: self._r.role)
    connected = property(lambda self: self._r.connected)
    diverged = property(lambda self: self._r.diverged)
    refusals = property(lambda self: json.loads(self._r.refusals))
