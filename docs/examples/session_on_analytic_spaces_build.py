import nbformat as nbf

nb = nbf.v4.new_notebook()
C = []
def md(t): C.append(nbf.v4.new_markdown_cell(t))
def code(t): C.append(nbf.v4.new_code_cell(t))

md("""# A session, end to end, on analytic spaces

This notebook drives the real nxr-neuro session (the installed Python binding, version shown below) on a space and fields that are given by formulas,
so every answer can be checked against mathematics. No data, no domain: a sphere and a flat sheet.

What it shows, in order:
1. **The library**: the catalogue of operations, and how many of them an engine can run from a description today.
2. **A manifold from a formula**, and its properties, read without touching an array.
3. **Operators**: built once (the exterior calculus, the eigenmodes) and checked against exact known values.
4. **A composition**: Operators applied to Fields, checked from attributes, described as one document, run on the C++ engine.
5. **Refusals**: a wrong connection, and an operator the engine cannot run yet. These are the gaps, shown plainly.

Pictures here are drawn with matplotlib. They are **not** the charts: connecting the charts' GPU scene to this session is a separate step, stated at the end.""")

code("""import numpy as np, matplotlib.pyplot as plt
import nxr_neuro as nn
from nxr_neuro import operations as ops
from nxr_neuro.session import Session
print("nxr_neuro", nn.__version__ if hasattr(nn, "__version__") else "")
plt.rcParams.update({"figure.dpi": 110, "axes.spines.top": False, "axes.spines.right": False})""")

md("## 1. The library: what operations exist, and which an engine can run")
code("""cov = ops.coverage()
runs = [c for c in cov if c["named_form"]]
print(f"{len(cov)} operations declared; {len(runs)} can be run from a description by an engine (a 'named form').")
by_tool = {}
for c in cov:
    t = by_tool.setdefault(c["toolbox"], [0, 0]); t[0] += 1; t[1] += bool(c["named_form"])
for t, (n, r) in sorted(by_tool.items(), key=lambda kv: -kv[1][0]): print(f"  {t:28s} {n:3d} declared, {r:3d} runnable")""")
code("""row = ops.search("laplacian")[0]
for k in ("id", "name", "family", "layer", "toolbox", "linear", "from", "to"): print(f"{k:8s}", row[k])""")
md("""Each entry carries what the session needs to check a computation without reading any data: the manifold and cells at its two ends, the value type, and whether it is linear.""")

md("## 2. A manifold from a formula")
code("""s = Session()
made = s.parametric({"icosahedral": {"subdivisions": 3}}, ["x", "y", "z"], coordinate_system={"name": "unit sphere", "unit": "m"}, name="sphere")
sphere_id = made["arguments"]["made"]["surface"]
sphere = s.object(sphere_id)
print("operation:", made["name"], "->", made["result"])
for k in ("kind", "n_vertices", "n_faces", "euler_characteristic", "betti"):
    print(f"{k:22s}", getattr(sphere, k))""")
md("""Those properties (a closed surface, Euler characteristic 2, Betti numbers 1, 0, 1) come from the object's attributes. A sphere has them exactly, and no array was read to learn them.""")

md("## 3. Operators, built once, checked against exact values")
code("""import time
t = time.time(); ec = s.exterior_calculus(sphere_id)["arguments"]["made"]; t_ec = time.time() - t
t = time.time(); eg = s.eigensolve(sphere_id)["arguments"]["made"]; t_eg = time.time() - t
print(f"exterior calculus {t_ec:.2f} s, eigensolve {t_eg:.2f} s")
for k, v in ec.items():
    o = s.object(v)
    if o.class_name == "operator": print(f"  {k:14s} {o.form:7s} {o.n_rows:5d} x {o.n_cols:<5d} library {o.library}")""")
code("""ev = np.asarray(s.object(eg["eigenvalues"]).array("values")).ravel()
exact = np.concatenate([[l * (l + 1)] * (2 * (2 * l + 1)) for l in range(1, 7)])
n = len(exact)
fig, ax = plt.subplots(figsize=(6.4, 3.2))
ax.plot(exact, "k_", ms=9, label=r"exact $\\ell(\\ell+1)$, $\\ell\\geq1$ x2: gradient and rotational modes"); ax.plot(np.sort(ev)[:n], ".", ms=4, label="the session's eigensolve")
ax.set_xlabel("mode"); ax.set_ylabel("eigenvalue"); ax.legend(frameon=False); plt.show()
print("first eigenvalues:", np.round(np.sort(ev)[:12], 3), "(exact: 2 x6, 6 x10, 12 x14 ...)")""")
md("""On a sphere the Laplace eigenvalues are $\\ell(\\ell+1)$, with $2\\ell+1$ modes each. The Hodge-Dirac spectrum holds every one **twice**: as a gradient (exact) mode and as a rotational (coexact) mode. So the exact multiplicities are 6 at 2, 10 at 6, 14 at 12. The solve recovers them from the mesh alone; the small drift at higher degree is the 642-vertex mesh.""")

md("## 4. Fields from formulas, and a composition")
code("""M = s.object(ec["laplacian"]).from_manifold
P = np.asarray(M.array("positions")).reshape(-1, 3)
x, y, z = P.T
fields = {
    "z  (degree 1)": nn.Field.made(M, z.astype(np.float32), name="z"),
    "3z^2-1  (degree 2)": nn.Field.made(M, (3 * z**2 - 1).astype(np.float32), name="3z2"),
    "constant 1": nn.Field.made(M, np.ones(len(z), np.float32), name="one"),
}
Lap, Mass, d0 = (s.object(ec[k]) for k in ("laplacian", "hodge0", "d0"))
steps, held = [], []
for i, (label, f) in enumerate(fields.items()):
    steps += [{"operator": Lap, "inputs": {"x": f.id}, "output": f"L{i}"}, {"operator": Mass, "inputs": {"x": f.id}, "output": f"M{i}"}]
    held += [f"L{i}", f"M{i}"]
steps.append({"operator": d0, "inputs": {"x": list(fields.values())[0].id}, "output": "gradient"}); held.append("gradient")
composition = {"fields": list(fields.values()), "steps": steps, "held": held}

checked = ops.check_fits(composition)
print(f"check_fits: {len(checked)} fields, every connection fits (nothing read)")
document, arrays = ops.describe(composition)
print("description: operators", len(document["operators"]), "| composed", len(document["composed"]), "| device bytes peak", document["bytes"]["peak"])
out, measured = ops.execute(composition, record=True)
print(f"C++ engine: {len(measured['steps'])} steps in {measured['seconds']*1e3:.2f} ms")""")
md("""The Laplacian here is the stiffness form $d_0^{\\top}\\star_1 d_0$, so for an eigenfunction $f$ with eigenvalue $\\lambda$ we expect $\\mathrm{Lap}\\,f = \\lambda\\,\\star_0 f$, where $\\star_0$ is the vertex mass. Both sides are computed by the session.""")
code("""fig, axes = plt.subplots(1, 3, figsize=(10, 2.8))
for ax, (i, (label, f)), lam in zip(axes, enumerate(fields.items()), (2, 6, 0)):
    Lf = np.asarray(out[f"L{i}"].array("values")).ravel(); mf = np.asarray(out[f"M{i}"].array("values")).ravel()
    ax.plot(lam * mf, Lf, ".", ms=2); lim = [min(Lf.min(), (lam * mf).min()), max(Lf.max(), (lam * mf).max())]
    ax.plot(lim, lim, "k-", lw=.6); ax.set_title(f"{label}\\nLap f  vs  {lam} x mass f", fontsize=8); ax.set_xlabel("expected"); ax.set_ylabel("session")
    err = np.abs(Lf - lam * mf).max() / (np.abs(Lf).max() + 1e-30)
    ax.text(.05, .85, f"max error {err:.1e}", transform=ax.transAxes, fontsize=8)
plt.tight_layout(); plt.show()""")

md("### Seeing a field on the sphere (matplotlib, not the charts)")
code("""g = np.asarray(out["gradient"].array("values")).ravel()
Lz = np.asarray(out["L0"].array("values")).ravel(); Mz = np.asarray(out["M0"].array("values")).ravel()
ratio = np.where(np.abs(Mz) > 0.3 * np.abs(Mz).max(), Lz / np.where(Mz == 0, 1, Mz), np.nan)
fig = plt.figure(figsize=(9, 3.6))
for k, (vals, title) in enumerate(((z, "z  (a field from a formula)"), (ratio, "Lap z / (mass x z): 2 everywhere except at the equator"))):
    ax = fig.add_subplot(1, 2, k + 1, projection="3d"); sc = ax.scatter(x, y, z, c=vals, s=5, cmap="cividis", vmin=(-1 if k == 0 else 1.5), vmax=(1 if k == 0 else 2.5)); ax.set_title(title, fontsize=9); ax.set_axis_off(); fig.colorbar(sc, ax=ax, shrink=.6)
plt.show()
print("gradient d0 z: a 1-form on", len(g), "edges")""")

md("## 5. The same composition on a different space")
code("""plane = s.parametric({"lattice": {"vertices": [41, 41], "origin": [-1, -1], "spacing": [0.05, 0.05]}}, ["u", "v", "0"], coordinate_system={"name": "sheet", "unit": "m"}, name="sheet")["arguments"]["made"]["surface"]
ecp = s.exterior_calculus(plane)["arguments"]["made"]
Lp, Mp = s.object(ecp["laplacian"]), s.object(ecp["hodge0"]); Mf = Lp.from_manifold
Q = np.asarray(Mf.array("positions")).reshape(-1, 3); q = Q[:, 0]**2 + Q[:, 1]**2
fq = nn.Field.made(Mf, q.astype(np.float32), name="u2+v2")
o = ops.execute({"fields": [fq], "steps": [{"operator": Lp, "inputs": {"x": fq.id}, "output": "L"}, {"operator": Mp, "inputs": {"x": fq.id}, "output": "M"}], "held": ["L", "M"]})
inner = (np.abs(Q[:, 0]) < .9) & (np.abs(Q[:, 1]) < .9)
Lq = np.asarray(o["L"].array("values")).ravel()
one = nn.Field.made(Mf, np.ones(len(q), np.float32), name="one")
mass = np.asarray(ops.execute({"fields": [one], "steps": [{"operator": Mp, "inputs": {"x": one.id}, "output": "M"}], "held": ["M"]})["M"].array("values")).ravel()
print("flat sheet: Laplacian of u^2+v^2 per unit area, away from the edge:", np.round(np.median(-Lq[inner] / mass[inner]), 3), "(exact magnitude 4)")""")
md("""The same operators and the same checks ran on a second space with no change: a sphere, then a flat sheet. The operator is attached to the space it belongs to, and the session only checks that they fit.""")

md("## 6. Refusals: what the session will not do, and says why")
code("""modes = s.object(eg["line"])
coef = nn.Field.made(modes, np.eye(modes.n_vertices, 1, dtype=np.float32).ravel(), name="coefficients")
wrong = {"fields": [coef], "steps": [{"operator": d0, "inputs": {"x": coef.id}, "output": "g"}], "held": ["g"]}
try: ops.check_fits(wrong)
except ValueError as e: print("1. a wrong connection (the gradient applied to mode coefficients):\\n  ", e)
V = s.object(eg["eigenvectors"])
synthesis = {"fields": [coef], "steps": [{"operator": V, "inputs": {"x": coef.id}, "output": "y"}], "held": ["y"]}
try: ops.execute(synthesis)
except ValueError as e: print("\\n2. the eigenmodes as an Operator (the spectral synthesis):\\n  ", e)""")
md("""The first refusal is the system working: the check is made from attributes, before any array is read.

The second is a **gap in the engine, not a feature**. The eigenmode operator exists, is stored, and its attributes are known, but a description can hold values on only one rank of cells and the operator spans vertices, edges and faces. Spectral operations (transform, analysis, synthesis, gain) are what the C++ engine lacks, and they are the main work of the core.""")

md("""## What this does and does not prove
- **Shown, with the real session:** analytic manifolds and fields, operators checked against exact values, a composition checked, described and run on the C++ engine, and refusals with reasons.
- **Not shown:** the charts. These pictures are matplotlib. Driving the charts' GPU scene from this session is separate work.
- **Not shown:** anything spectral running as an Operator on an engine (section 6, item 2), and the library's per-engine implementation being callable (the step under way now).
- **Version:** this is the installed binding, built before the latest changes; it may differ from the current `develop`.""")

nb["cells"] = C
nb["metadata"] = {"kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"}}
nbf.write(nb, "session_on_analytic_spaces.ipynb")
print("written")
