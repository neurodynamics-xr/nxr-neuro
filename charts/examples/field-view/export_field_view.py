"""THE FIELD OF A CORTICAL SOURCE, FROM THE SOURCE TO THE SENSORS: the forms the page `field-view` draws, computed by the session's makes on a lattice.

    python export_field_view.py --dataset DATASET --subject NAME --out FOLDER --spacing 2 --skull-thickness 5 [--conductivity 0.33 0.0042 0.33]

DATASET holds the template subject NAME (its surfaces in metres): `inner_skull`, `head` (the scalp), `cortex_pial`, the EEG cap `eeg_1005`, the MEG
coils `ctf275_coils` with `ctf275_coils_orientation` and the channel weights `ctf275_coil_weights`, and the helmet `ctf275_surface`. Nothing is written
into the dataset. Every value the forward model uses is an argument (no default is hidden in the makes); the choices this script states are listed in
`scene.json` under `choices`.

The steps, each a session make (the operation library's rows):
  1. the outer skull: the inner skull moved toward the scalp by --skull-thickness along the line from each inner-skull vertex to the scalp vertex of the
     same index (the template's scalp is its inner skull moved 13 mm along those lines, so the outer skull nests between the two by construction);
  2. lattice_fill (L-M35): each closed surface's inside fraction per cube of the lattice (millimetres);
  3. lattice_conduction (L-E09, form conduction_solve): d star_sigma d phi = d J_p for each preset dipole; J_p, phi, E, J_v, J on the lattice's cells;
  4. lattice_biot_savart (L-M33): A = mu_0 G * J and B = dA;
  5. lattice_read_points (L-M25): phi at the electrodes and on the shells, E and J on a slice through the source, B at the coils;
  6. lattice_streamlines (L-DR04): lines of the total current J and of B.
The coil readings are B . n at each coil point, summed by the channel weights (the sparse operator stored with the template).

Output (FOLDER): `scene.json` (the layers, their units, ranges and the forms each is) and `arrays.bin` (float32 and int32 arrays at the offsets the JSON names).
"""
from __future__ import annotations

import argparse
import json
import resource
import sys
import time
from pathlib import Path

import numpy as np
import nxr_neuro as nn
from nxr_neuro.session import Session

MU0 = 1.25663706212e-6   # T m / A


class Arrays:
    """float32 / int32 arrays packed into one file, each named in the JSON by {offset, count, dtype}"""

    def __init__(self):
        self.parts, self.offset = [], 0

    def add(self, values, dtype="float32") -> dict:
        a = np.ascontiguousarray(np.asarray(values).ravel(), dtype=dtype)
        entry = {"offset": self.offset, "count": int(a.size), "dtype": dtype}
        self.parts.append(a.tobytes())
        self.offset += a.nbytes
        return entry

    def write(self, path: Path):
        with open(path, "wb") as f:
            for p in self.parts:
                f.write(p)


def vertex_normals(positions, faces):
    n = np.zeros_like(positions)
    a, b, c = positions[faces[:, 0]], positions[faces[:, 1]], positions[faces[:, 2]]
    fn = np.cross(b - a, c - a)
    for k in range(3):
        np.add.at(n, faces[:, k], fn)
    return n / np.linalg.norm(n, axis=1, keepdims=True)


def plane_grid(centre, u, v, half, step, inside):
    """the points of a square of side 2 half on the plane through `centre` spanned by the unit vectors u and v, `step` apart; its triangles"""
    t = np.arange(-half, half + step / 2, step)
    n = len(t)
    pts = centre + t[:, None, None] * u + t[None, :, None] * v
    pts = pts.reshape(-1, 3)
    i, j = np.meshgrid(np.arange(n - 1), np.arange(n - 1), indexing="ij")
    q = (i * n + j).ravel()
    faces = np.concatenate([np.stack([q, q + n, q + 1], 1), np.stack([q + 1, q + n, q + n + 1], 1)])
    keep = inside(pts)
    return pts, faces, keep, n


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--subject", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--spacing", type=float, required=True, help="the lattice step, mm")
    ap.add_argument("--skull-thickness", type=float, required=True, help="mm, from the inner skull toward the scalp")
    ap.add_argument("--conductivity", type=float, nargs=3, required=True, help="S/m: brain (inside the inner skull), skull, scalp; the air is 0")
    ap.add_argument("--mixing", choices=["arithmetic", "harmonic"], required=True)
    ap.add_argument("--moment", type=float, required=True, help="the dipole moment, A m")
    ap.add_argument("--tolerance", type=float, required=True)
    ap.add_argument("--supersampling", type=int, required=True)
    ap.add_argument("--current-seeds", type=int, default=200,
                    help="the current lines' seeds on a sphere round the source, spaced so each carries the same share of the source's outflow")
    ap.add_argument("--current-seed-radius", type=float, default=6.0, help="mm: the radius of that sphere")
    ap.add_argument("--current-seed-spacing", type=float, default=0.0,
                    help="mm between more seeds of the current lines on a grid filling the brain (inside the inner skull); 0: none, so the lines' density "
                         "follows |J| (the sphere's seeds alone)")
    ap.add_argument("--field-seed-radii", type=float, nargs="+", default=[5, 10, 15, 20, 30, 40],
                    help="mm: circles round the source's moment axis, in the plane through the source across the moment, where the magnetic field's lines start")
    ap.add_argument("--field-seeds-per-circle", type=int, default=3, help="seeds evenly spaced on each circle")
    ap.add_argument("--field-line-cap", type=float, default=1000.0, help="mm: the most a magnetic field line is followed each way; a line that has not "
                    "closed by then is dropped (the count is recorded)")
    a = ap.parse_args(argv)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    times = {}

    def timed(label, fn):
        t = time.perf_counter()
        r = fn()
        times[label] = round(time.perf_counter() - t, 2)
        return r

    subject = nn.open_dataset(a.dataset).subject(a.subject)
    mm = lambda name, array="positions": np.asarray(subject.manifold(name).array(array), dtype=np.float64) * (1000.0 if array == "positions" else 1)
    faces_of = lambda name: np.asarray(subject.manifold(name).array("faces"), dtype=np.int64)
    inner, inner_f = mm("inner_skull"), faces_of("inner_skull")
    scalp, scalp_f = mm("head"), faces_of("head")
    pial, pial_f = mm("cortex_pial"), faces_of("cortex_pial")
    if inner.shape != scalp.shape or not np.array_equal(inner_f, scalp_f):
        sys.exit("the outer skull is made between the inner skull and the scalp of one triangulation: these two differ")
    gap = np.linalg.norm(scalp - inner, axis=1)
    if a.skull_thickness >= gap.min():
        sys.exit(f"--skull-thickness {a.skull_thickness} mm reaches the scalp (the least gap is {gap.min():.2f} mm)")
    outer = inner + (scalp - inner) * (a.skull_thickness / gap)[:, None]
    electrodes = mm("eeg_1005")
    coils = mm("ctf275_coils")
    coil_normals = np.asarray(subject.field("ctf275_coils_orientation").array("values"), dtype=np.float64)
    weights = subject.operator("ctf275_coil_weights")
    data, indices, indptr = (np.asarray(weights.array(k)) for k in ("data", "indices", "indptr"))
    helmet, helmet_f = mm("ctf275_surface"), faces_of("ctf275_surface")

    # the lattice: every shell and every coil inside it, a margin of two steps; its origin off the anatomy's round numbers
    lo = np.minimum(scalp.min(0), coils.min(0)) - 2 * a.spacing
    hi = np.maximum(scalp.max(0), coils.max(0)) + 2 * a.spacing
    counts = np.ceil((hi - lo) / a.spacing).astype(int) + 1
    n_points = int(np.prod(counts))
    n_edges = int(sum(np.prod(counts - np.eye(3, dtype=int)[k]) for k in range(3)))
    padded = int(np.prod(2 * counts))
    print(f"lattice {counts.tolist()} at {a.spacing} mm: {n_points:,} points, {n_edges:,} edges; each edge field {n_edges * 8 / 1e6:.0f} MB; "
          f"the Biot-Savart transform on {padded:,} points: {padded * 8 / 1e6:.0f} MB real, {padded * 8 / 1e6:.0f} MB half spectrum", flush=True)

    s = Session()
    volume = s.put_made(nn.Manifold.volume(counts.tolist(), [a.spacing, 0, 0, lo[0], 0, a.spacing, 0, lo[1], 0, 0, a.spacing, lo[2], 0, 0, 0, 1], name="lattice"))
    shells = [s.put_made(nn.Manifold.surface(p, f.astype(np.int32), name=n)) for p, f, n in
              ((inner, inner_f, "inner skull"), (outer, inner_f, "outer skull"), (scalp, scalp_f, "scalp"))]

    def made(op):
        if op["result"] != "applied":
            sys.exit(f"{op['name']}: {op['result']}")
        return op["arguments"]["made"]

    fill = timed("fill", lambda: made(s.do("lattice_fill", volume=volume.id, surfaces=[m.id for m in shells], supersampling=a.supersampling)))
    inside_ids = [fill[f"inside_{k}"] for k in range(3)]
    values = lambda id: np.asarray(s.object(id).array("values"))
    points = lambda p, name: s.put_made(nn.Manifold.points(np.asarray(p, dtype=np.float64), name=name))

    # the presets, from the cortex: the source half a millimetre... 1.5 mm below the pial surface, along its normal (the pyramidal cells' axis)
    normals = vertex_normals(pial, pial_f)
    centre = inner.mean(0)
    radial = (pial - centre) / np.linalg.norm(pial - centre, axis=1, keepdims=True)
    cosine = np.einsum("ij,ij->i", normals, radial)
    from scipy.spatial import cKDTree
    depth = cKDTree(inner).query(pial)[0]   # mm from the inner skull
    # a gyral crown: the normal along the radius, the cortex nearest the skull, over the left central region (y > 0 is left in SCS, z high)
    crown_score = np.where((cosine > 0.97) & (pial[:, 1] > 20) & (pial[:, 2] > 50), -depth, -np.inf)
    crown = int(np.argmax(crown_score))
    # a sulcal wall: the normal across the radius, 10 to 20 mm below the skull, in the same region
    wall_score = np.where((np.abs(cosine) < 0.1) & (depth > 10) & (depth < 20) & (pial[:, 1] > 20) & (pial[:, 2] > 40), -np.abs(depth - 15), -np.inf)
    wall = int(np.argmax(wall_score))
    presets = [
        {"name": "radial, gyral crown", "position": pial[crown] - 1.5 * normals[crown], "direction": normals[crown]},
        {"name": "tangential, sulcal wall", "position": pial[wall] - 1.5 * normals[wall], "direction": normals[wall]},
        {"name": "deep", "position": centre + np.array([0.0, 0.0, 0.0]), "direction": np.array([1.0, 0.0, 0.0])},
    ]

    store = Arrays()
    scene = {
        "units": {"position": "mm", "potential": "uV", "electric": "V/m", "current": "A/m^2", "magnetic": "fT", "flux": "fT (coil-weighted)"},
        "lattice": {"counts": counts.tolist(), "origin": lo.tolist(), "spacing": a.spacing},
        "choices": {"conductivity_S_per_m": {"brain": a.conductivity[0], "skull": a.conductivity[1], "scalp": a.conductivity[2], "air": 0.0},
                    "skull_thickness_mm": a.skull_thickness, "mixing": a.mixing, "moment_A_m": a.moment, "tolerance": a.tolerance,
                    "supersampling": a.supersampling, "permeability": MU0, "current_seed_spacing_mm": a.current_seed_spacing, "current_seeds": a.current_seeds,
                    "current_seed_radius_mm": a.current_seed_radius, "field_seed_radii_mm": a.field_seed_radii,
                    "field_seeds_per_circle": a.field_seeds_per_circle, "field_line_cap_mm": a.field_line_cap},
        "shells": {}, "presets": [],
    }
    for name, p, f in (("cortex", pial, pial_f), ("inner skull", inner, inner_f), ("outer skull", outer, inner_f), ("scalp", scalp, scalp_f), ("helmet", helmet, helmet_f)):
        scene["shells"][name] = {"positions": store.add(p), "faces": store.add(f, "int32")}
    scene["electrodes"] = store.add(electrodes)
    scene["channel_positions"] = store.add(np.array([(abs(w)[:, None] * coils[i]).sum(0) / abs(w).sum() for i, w in
                                                     ((indices[indptr[c]:indptr[c + 1]], data[indptr[c]:indptr[c + 1]]) for c in range(len(indptr) - 1))]))
    sensor_points = {k: points(v, k) for k, v in (("electrodes", electrodes), ("coils", coils))}

    # the head on the lattice: a point is in the head when the cube it starts (the last point of an axis: the cube before it) is mostly inside the scalp
    scalp_inside = values(inside_ids[2]).reshape(counts - 1)
    clamp_index = lambda n: np.minimum(np.arange(n), n - 2)
    in_head = scalp_inside[np.ix_(clamp_index(counts[0]), clamp_index(counts[1]), clamp_index(counts[2]))] > 0.5
    # the box the potential is stored in: the scalp's points and two steps round them (lattice indices, inclusive)
    box_lo = np.maximum(np.floor((scalp.min(0) - lo) / a.spacing).astype(int) - 2, 0)
    box_hi = np.minimum(np.ceil((scalp.max(0) - lo) / a.spacing).astype(int) + 2, counts - 1)
    box = tuple(slice(l, h + 1) for l, h in zip(box_lo, box_hi))
    box_head = in_head[box]
    scene["potential_volume"] = {"counts": (box_hi - box_lo + 1).tolist(), "origin": (lo + box_lo * a.spacing).tolist(), "spacing": a.spacing,
                                 "layout": "x fastest (index = (k n_y + j) n_x + i); NaN outside the scalp"}
    # the current lines' far-field seeds: a grid filling the brain, `--current-seed-spacing` apart, on lattice points inside the inner skull (seeds in the
    # scalp give lines that circle the head in the scalp and hide the rest)
    brain_inside = values(inside_ids[0]).reshape(counts - 1)
    in_brain = brain_inside[np.ix_(clamp_index(counts[0]), clamp_index(counts[1]), clamp_index(counts[2]))] > 0.5
    stride = max(1, int(round(a.current_seed_spacing / a.spacing)))
    grid_idx = np.argwhere(in_brain[::stride, ::stride, ::stride]) * stride if a.current_seed_spacing > 0 else np.zeros((0, 3), dtype=int)
    head_seeds = lo + grid_idx * a.spacing
    # the sphere's seeds: on the hemisphere the moment points into, cos(theta) = sqrt(u) for u evenly spaced, so each seed carries an equal share of a
    # dipole's outflow (the outward flux through the sphere goes as cos(theta)); the angle round the moment by the golden angle
    n_seeds = a.current_seeds
    k_seed = np.arange(n_seeds)
    cos_theta = np.sqrt((k_seed + 0.5) / n_seeds)
    phi_seed = k_seed * np.pi * (3 - np.sqrt(5))
    sin_theta = np.sqrt(1 - cos_theta ** 2)
    print(f"current seeds: {len(head_seeds)} on the grid, {n_seeds} round the source; potential box {scene['potential_volume']['counts']}", flush=True)
    shell_points = {k: points(v, k) for k, v in (("cortex", pial), ("inner skull", inner), ("outer skull", outer), ("scalp", scalp))}

    for preset in presets:
        label = preset["name"]
        moment = a.moment * preset["direction"]
        t0 = time.perf_counter()
        solved = made(s.do("lattice_conduction", volume=volume.id, inside=inside_ids, conductivity=[*a.conductivity, 0.0], mixing=a.mixing,
                           dipole_position=preset["position"].tolist(), dipole_moment=moment.tolist(), tolerance=a.tolerance, max_iterations=20000))
        t1 = time.perf_counter()
        field = made(s.do("lattice_biot_savart", current=solved["current"], permeability=MU0))
        t2 = time.perf_counter()
        read = lambda id, measure, at: values(made(s.do("lattice_read_points", field=id, measure=measure, points=at.id))["values"])
        entry = {"name": label, "position": preset["position"].tolist(), "moment": moment.tolist(), "solve": s.object(solved["potential"]).name}
        phi_e = read(solved["potential"], "point", sensor_points["electrodes"]) * 1e6
        entry["eeg"] = store.add(phi_e - phi_e.mean())   # average reference
        b_coils = read(field["magnetic"], "face", sensor_points["coils"])   # T (the reads are in SI)
        per_point = np.einsum("ij,ij->i", b_coils, coil_normals)
        channels = np.array([np.dot(data[indptr[c]:indptr[c + 1]], per_point[indices[indptr[c]:indptr[c + 1]]]) for c in range(len(indptr) - 1)]) * 1e15
        entry["meg"] = store.add(channels)
        # each channel's reading point and field: the |weight|-weighted mean of its coil points (gradiometer weights cancel), and their weighted sum of B (fT)
        rows = [(indices[indptr[c]:indptr[c + 1]], data[indptr[c]:indptr[c + 1]]) for c in range(len(indptr) - 1)]
        entry["meg_vectors"] = store.add(np.array([(w[:, None] * b_coils[i]).sum(0) for i, w in rows]) * 1e15)
        phi = values(solved["potential"]).reshape(counts) * 1e6 - phi_e.mean()   # uV, average reference as the electrodes
        stored = np.where(box_head, phi[box], np.nan).astype(np.float32)
        entry["potential_volume"] = store.add(np.ascontiguousarray(stored.transpose(2, 1, 0)))   # x fastest
        entry["potential_volume_range"] = [float(np.nanmin(stored)), float(np.nanmax(stored))]
        entry["shells"] = {}
        for k, at in shell_points.items():
            v = read(solved["potential"], "point", at) * 1e6
            entry["shells"][k] = store.add(v - phi_e.mean())
        # the slice: the plane through the source holding its moment and the radius (for a radial source, the radius and the anterior axis)
        r = preset["position"] - centre
        r = r / np.linalg.norm(r) if np.linalg.norm(r) > 1e-6 else np.array([0.0, 0.0, 1.0])
        d = preset["direction"]
        u = d if abs(np.dot(d, r)) < 0.9 else np.array([1.0, 0.0, 0.0])
        v = r - np.dot(r, u) * u
        if np.linalg.norm(v) < 1e-6:
            v = np.array([0.0, 0.0, 1.0]) - u[2] * u
        v /= np.linalg.norm(v)
        u = u / np.linalg.norm(u)
        # a point is in the head when it lies behind the tangent plane of the nearest scalp vertex (presentation only: which of the slice's points to draw)
        scalp_tree = cKDTree(scalp)
        scalp_normals = vertex_normals(scalp, scalp_f)
        def conductor(p):
            d, k = scalp_tree.query(p)
            return np.einsum("ij,ij->i", p - scalp[k], scalp_normals[k]) < 0
        grid, grid_f, keep, n_side = plane_grid(preset["position"], u, v, 140.0, 1.0, conductor)
        g = points(grid, "slice")
        keep_faces = grid_f[keep[grid_f].all(axis=1)]
        entry["slice"] = {"positions": store.add(grid), "faces": store.add(keep_faces, "int32"), "u": u.tolist(), "v": v.tolist(),
                          "potential": store.add(read(solved["potential"], "point", g) * 1e6 - phi_e.mean())}
        coarse, _, coarse_keep, _ = plane_grid(preset["position"], u, v, 140.0, 5.0, conductor)
        coarse = coarse[coarse_keep]
        c = points(coarse, "slice arrows")
        entry["slice"]["arrows"] = {"positions": store.add(coarse), "electric": store.add(read(solved["electric"], "edge", c)),
                                    "current": store.add(read(solved["current"], "dual_face", c))}
        # current lines: from the grid filling the head and a sphere round the source, both ways (every line of the total current closes through the source)
        w = np.cross(u, v)
        axis = preset["direction"] / np.linalg.norm(preset["direction"])
        e1 = np.cross(axis, [1.0, 0, 0] if abs(axis[0]) < 0.9 else [0, 1.0, 0]); e1 /= np.linalg.norm(e1)
        e2 = np.cross(axis, e1)
        sphere = (cos_theta[:, None] * axis + sin_theta[:, None] * (np.cos(phi_seed)[:, None] * e1 + np.sin(phi_seed)[:, None] * e2))
        seeds_j = np.concatenate([preset["position"] + a.current_seed_radius * sphere, head_seeds])
        lines = made(s.do("lattice_streamlines", field=solved["current"], measure="dual_face", seeds=points(seeds_j, "current seeds").id, step=1.0, max_steps=400, stop_fraction=1e-4))
        entry["current_lines"] = {"positions": store.add(np.asarray(s.object(lines["paths"]).array("positions"))), "line": store.add(values(lines["line"]), "int32"),
                                  "magnitude": store.add(values(lines["magnitude"]))}
        # magnetic field lines: seeds on circles round the moment's axis through the source, in the plane across the moment; each followed both ways
        # until it returns to its seed (closed) or reaches the length cap; a line that does not close is dropped and counted
        dm = preset["direction"] / np.linalg.norm(preset["direction"])
        b1 = np.cross(dm, [1.0, 0, 0] if abs(dm[0]) < 0.9 else [0, 1.0, 0]); b1 /= np.linalg.norm(b1)
        b2 = np.cross(dm, b1)
        turn = 2 * np.pi * np.arange(a.field_seeds_per_circle) / a.field_seeds_per_circle
        seeds_b = np.array([preset["position"] + r * (np.cos(t + r) * b1 + np.sin(t + r) * b2) for r in a.field_seed_radii for t in turn])
        b_step = 0.5
        blines = made(s.do("lattice_streamlines", field=field["magnetic"], measure="face", seeds=points(seeds_b, "field seeds").id, step=b_step,
                           max_steps=int(a.field_line_cap / b_step), stop_fraction=1e-6))
        b_pos = np.asarray(s.object(blines["paths"]).array("positions")).reshape(-1, 3)
        b_line, b_mag = values(blines["line"]).astype(np.int64), values(blines["magnitude"])
        keep = np.zeros(len(b_line), dtype=bool)
        ids = np.unique(b_line)
        for i in ids:
            at = np.flatnonzero(b_line == i)
            # the make stops a line within a step of its seed when it closes, and then does not follow it backward: the line runs seed .. back to it
            if len(at) > 8 and np.linalg.norm(b_pos[at[-1]] - b_pos[at[0]]) < 2 * b_step and np.linalg.norm(b_pos[at[0]] - seeds_b[i]) < 1e-6:
                keep[at] = True
        closed = len(np.unique(b_line[keep]))
        entry["field_lines"] = {"positions": store.add(b_pos[keep]), "line": store.add(b_line[keep], "int32"), "magnitude": store.add(b_mag[keep] * 1e15),
                                "seeds": len(seeds_b), "closed": closed, "dropped": int(len(seeds_b) - closed)}
        print(f"magnetic field lines: {closed} of {len(seeds_b)} closed, {len(seeds_b) - closed} dropped", flush=True)
        t3 = time.perf_counter()
        entry["seconds"] = {"conduction": round(t1 - t0, 2), "biot_savart": round(t2 - t1, 2), "reads_and_lines": round(t3 - t2, 2)}
        print(f"{label}: {entry['solve']}; {entry['seconds']}; EEG range {phi_e.min():.3f}..{phi_e.max():.3f} uV, MEG {channels.min():.1f}..{channels.max():.1f} fT", flush=True)
        scene["presets"].append(entry)
        for id in [*solved.values(), *field.values()]:   # free the lattice fields before the next preset
            s.release(id)

    scene["seconds"] = times
    scene["peak_resident_MB"] = round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6, 1)   # bytes on macOS
    store.write(out / "arrays.bin")
    (out / "scene.json").write_text(json.dumps(scene, indent=1))
    print(f"fill {times['fill']} s; peak resident {scene['peak_resident_MB']} MB; wrote {out}")


if __name__ == "__main__":
    main()
