"""Forms on the intrinsic complex (`nxr/spectral_geometry/intrinsic_forms.h`, `nxr::signal`): 1-forms <-> tangent vectors (sharp, flat), the phase 1-forms of a
complex field (phaseCurrent, phaseGradient: on the edges with the intrinsic complex, at the vertices with a vertex gradient), and the Hodge–Dirac modes' reading of forms (modesOf, projectOneForm / synthesizeOneForm, projectTwoForm /
synthesizeTwoForm, exactPotential, coexactStream, splitPhase, vertexEnergy, hodgeAtoms).

Every function takes the INTRINSIC COMPLEX made once by `intrinsicComplex(surface)` (the intrinsic triangulation as a cell complex: edges tail -> tip,
faces, lengths, d0, d1, the three stars, and the signposts placing its edges in R^3), a dict of arrays passed on, never rebuilt. The modes must be solved
on the same surface (`operators.hodgedirac.assemble(surface)` with its default options), or they are refused.
"""

from __future__ import annotations

import numpy as np

from ... import _core
from ..geometry import _contiguous


def intrinsicComplex(surface: dict, star1_floor: float = 0.0) -> dict:
    """The intrinsic complex of a surface made by `geometry.surfaceArrays`, built once and passed to every function of this module.

    Returns ``nV``, ``nE``, ``nF``, ``edges`` [nE, 2] (tail, tip), ``length`` [nE], ``d0`` [nE, nV], ``d1`` [nF, nE] (sparse), ``star0`` [nV] (the
    mixed-Voronoi mass), ``star1`` [nE] (the cotan weights, raised to the floor exactly as `operators.hodgedirac.assemble(surface, star1_floor)` raises them, so the forms read
    the modes with the weights they were solved with; pass the same ``star1_floor``), ``star2`` [nF] (1 / area), ``angleTail``, ``angleTip`` [nE] (each edge's signpost angle at
    its ends), ``coneAngle`` [nV], ``reference`` [nV], ``positions``, ``normals`` [nV, 3], and the signposts' embedding (``fanStart`` [nV + 1],
    ``fanAngle``, ``fanDirection`` [n, 3]: per vertex its input edges' angles and directions).
    """
    return _core.spectral_intrinsicComplex(_contiguous(surface), float(star1_floor))


def _ic(complex):
    if not isinstance(complex, dict) or "fanStart" not in complex:
        raise TypeError("expected the intrinsic complex: build it once with nn.compute.spectral.intrinsicComplex(surface) and pass it on")
    return complex


def sharp(complex: dict, w) -> np.ndarray:
    """A 1-form on the intrinsic edges -> a tangent vector at each vertex, in R^3.

    At each vertex the least-squares tangent vector v with v . t_e = w_e / L_e over its edges, t_e the edge's direction at the vertex (its signpost
    angle placed between the input edges that bracket it). Edges as the complex holds them (tail -> tip).

    Parameters
    ----------
    w : array [nE] or [nE, m]
        The 1-form (m of them as columns).

    Returns
    -------
    array [nV, 3] or [nV, 3, m]
    """
    w = np.asarray(w, dtype=np.float64)
    single = w.ndim == 1
    J = _core.spectral_sharp(_ic(complex), w.reshape(len(w), -1))
    J = np.asarray(J).reshape(-1, 3, J.shape[1])
    return J[:, :, 0] if single else J


def currentDipoles(complex: dict) -> dict:
    """The dipole moments of a surface current given by its forms, as a head model takes them: two sparse operators (SciPy), rows x y z a vertex [3 nV],
    each moment the vertex's mass star0 times the current density there (units: the complex's area times the forms' density).

    ``normal`` [3 nV, nF]: the NORMAL current, a 2-form (its flux through each face, positive along the outward normal) -> star0_v vertexDensity(sigma)_v n_v,
    n_v the complex's ``normals``. ``tangential`` [3 nV, nE]: the TANGENT current, a 1-form (positive tail -> tip) -> star0_v sharp(w)_v.

    A Hodge-Dirac solve's modes: the normal current in the coexact modes' 2-form parts, the tangent current in every mode's 1-form part, each at sqrt(2) times
    the stored part (unit norm of the density). Coefficients a (coexact) and c (all) have the moments normal @ (sqrt(2) X2 a) + tangential @ (sqrt(2) X1 c).
    """
    return dict(_core.spectral_currentDipoles(_ic(complex)))


def hodgeAtoms(P, kind, mass, gains, vertices, type: str) -> np.ndarray:
    """THE VECTOR (HODGE-DIRAC) WAVELET ATOMS as mode coefficients [K, J]: column j = gains * P[:, v_j] * mass[v_j] on the modes of the type's kind, 0 elsewhere.

    ``P`` [K, V] the solve's vertex potentials, mode-major (an exact mode's 0-form part, a coexact mode's 2-form part at the vertices), ``kind`` [K] (0 exact,
    2 coexact), ``mass`` [V], ``gains`` [K] (one filterbank member's gain at each mode's mu^2), ``vertices`` the atoms' centres, ``type`` "exact" (a tangent
    current up a bump's gradient: the exact modes), "coexact" (a tangent current round the centre) or "normal" (the normal current, the coexact modes' 2-form
    parts): normal and coexact atoms share their coefficients, read through currentDipoles' normal or tangential operator."""
    return _core.spectral_hodgeAtoms(np.asarray(P, float), np.asarray(kind, float).ravel(), np.asarray(mass, float).ravel(), np.asarray(gains, float).ravel(),
                                     [int(v) for v in np.asarray(vertices).ravel()], str(type))


def flat(complex: dict, J) -> np.ndarray:
    """A vertex vector field in R^3 -> a 1-form on the intrinsic edges: w_e = 1/2 L_e (J_tail . t_tail + J_tip . t_tip) (the field integrated along the
    edge, trapezoid rule; t_e the edge's direction at each end, tail -> tip).

    Parameters
    ----------
    J : array [nV, 3] or [nV, 3, m]

    Returns
    -------
    array [nE] or [nE, m]
    """
    J = np.asarray(J, dtype=np.float64)
    single = J.ndim == 2
    if J.shape[1] != 3:
        raise ValueError("the vector field is [n_vertices, 3] or [n_vertices, 3, m]")
    w = _core.spectral_flat(_ic(complex), J.reshape(J.shape[0] * 3, -1))
    return np.asarray(w)[:, 0] if single else np.asarray(w)


def _is_complex(op):
    return isinstance(op, dict) and "fanStart" in op


def vertexGradient(positions, faces):
    """The mesh's vertex gradient (nxr's GV, the reference discretisation of the phase current and gradient): three sparse [nV, nV] operators (x, y, z), each
    the area-weighted mean of the incident faces' linear (P1) gradients. Positions in any length unit; the gradients are per that unit."""
    return _core.spectral_vertexGradient(np.ascontiguousarray(positions, dtype=np.float64), np.ascontiguousarray(faces, dtype=np.int32))


def phaseCurrent(operator, z, normals=None, components: int = 1) -> np.ndarray:
    """THE PHASE CURRENT Im(conj(z) dz) of complex vertex fields, discretised by the operator the caller passes (the choice is the caller's, never the function's).

    Parameters
    ----------
    operator : the intrinsic complex (`intrinsicComplex(surface)`) or a vertex gradient (`vertexGradient(positions, faces)`, the reference)
        The complex: a signed number on each intrinsic edge, J_e = Im(conj(z_tail) z_tip), the current integrated along the edge (tail -> tip): [nE] or
        [nE, m]. The vertex gradient: a vector at each vertex on its tangent plane (`normals` [nV, 3], unit), j = Im(conj(z) grad z): [nV, 3] or [nV, 3, m].
        The two agree through `flat` / `sharp` to second order in the phase step.
    z : complex array [nV] or [nV, m] (one column a frame); with the vertex gradient and `components` > 1, [nV * components(, m)], the components of a
        vertex consecutive (the formula sums over them).
    """
    z = np.asarray(z, dtype=np.complex128)
    single = z.ndim == 1
    Z = z.reshape(len(z), -1)
    if _is_complex(operator):
        J = _core.spectral_phaseCurrent(operator, Z)
        return J[:, 0] if single else J
    if normals is None:
        raise TypeError("phaseCurrent with a vertex gradient takes the unit vertex normals [nV, 3] (normals=)")
    import scipy.sparse as sp
    Gx, Gy, Gz = (sp.csc_matrix(g, dtype=np.float64) for g in operator)
    J = np.asarray(_core.spectral_phaseCurrent(Z, int(components), Gx, Gy, Gz, np.ascontiguousarray(normals, dtype=np.float64)))
    J = J.reshape(-1, 3, J.shape[1])
    return J[:, :, 0] if single else J


def phaseGradient(a, b) -> np.ndarray:
    """THE PHASE GRADIENT dphi, discretised by what the caller passes.

    phaseGradient(complex, x): on the intrinsic edges, the phase step w_e = arg(x_tip conj(x_tail)) (rad, in (-pi, pi]) of complex vertex fields x [nV(, m)]
    -> [nE(, m)]. phaseGradient(j, p): at the vertices (the reference), grad phi = j / |z|^2 from the vertex phase current j [nV, 3(, m)] and the power
    p [nV(, m)] (rad per length unit, pointing against the travel; NaN where p = 0) -> [nV, 3(, m)].
    """
    if _is_complex(a):
        x = np.asarray(b, dtype=np.complex128)
        w = _core.spectral_phaseGradient(a, x.reshape(len(x), -1))
        return w[:, 0] if x.ndim == 1 else w
    j = np.asarray(a, dtype=np.float64)
    single = j.ndim == 2
    p = np.asarray(b, dtype=np.float64).reshape(j.shape[0], -1)
    g = np.asarray(_core.spectral_phaseGradient(np.ascontiguousarray(j.reshape(j.shape[0] * 3, -1)), np.ascontiguousarray(p)))
    g = g.reshape(-1, 3, g.shape[1])
    return g[:, :, 0] if single else g


def modesOf(modes: dict, pencil: dict) -> dict:
    """The modes of a Hodge–Dirac solve (`operators.hodgeDiracEigensolve(pencil, ...)`, without both signs) as the forms read them: ``P`` [nV, K] the
    0-form parts psi / sqrt 2, ``X2`` [nF, K] the 2-form parts chi / sqrt 2, ``mu`` [K], ``kind`` [K] (0 exact, 2 coexact)."""
    return _core.spectral_modesOf(np.asarray(modes["eigenvectors"], dtype=np.float64), np.asarray(modes["eigenvalues"], dtype=np.float64),
                                np.asarray(modes["kind"], dtype=np.int32), int(pencil["nV"]), int(pencil["nE"]), int(pencil["nF"]))


def _columns(a):
    a = np.asarray(a, dtype=np.float64)
    return a.reshape(len(a), -1), a.ndim == 1


def _shaped(out, single):
    return out[:, 0] if single else out


def projectOneForm(complex: dict, modes: dict, w) -> np.ndarray:
    """A 1-form on the intrinsic edges -> its coefficients in the modes' 1-form parts phi_k (exact: d psi / (mu sqrt 2); coexact:
    *1^-1 d1' *2 chi / (mu sqrt 2)): c_k = 2 <w, phi_k>_*1, inner products, no solve. w [nE] or [nE, m] -> [K] or [K, m]."""
    a, single = _columns(w)
    return _shaped(_core.spectral_projectOneForm(_ic(complex), modes, a), single)


def synthesizeOneForm(complex: dict, modes: dict, coef) -> np.ndarray:
    """Coefficients -> the 1-form sum_k c_k phi_k on the intrinsic edges. Zero the coexact rows for the curl-free part, the exact rows for the
    divergence-free part, the rows with mu above a cut for a band-limited form. [K] or [K, m] -> [nE] or [nE, m]."""
    a, single = _columns(coef)
    return _shaped(_core.spectral_synthesizeOneForm(_ic(complex), modes, a), single)


def projectTwoForm(complex: dict, modes: dict, sigma) -> np.ndarray:
    """A 2-form on the intrinsic faces -> its coefficients in the coexact modes' 2-form parts (0 for the exact modes). [nF(, m)] -> [K(, m)]."""
    a, single = _columns(sigma)
    return _shaped(_core.spectral_projectTwoForm(_ic(complex), modes, a), single)


def synthesizeTwoForm(complex: dict, modes: dict, coef) -> np.ndarray:
    """Coefficients -> the 2-form sum over the coexact modes of c_k chi_k / sqrt 2. [K(, m)] -> [nF(, m)]."""
    a, single = _columns(coef)
    return _shaped(_core.spectral_synthesizeTwoForm(_ic(complex), modes, a), single)


def exactPotential(modes: dict, coef) -> np.ndarray:
    """The exact part's potential: Phi = sum_exact c_k P_k / mu_k at the vertices, whose d0 is exactly the exact part of synthesizeOneForm(coef). [K(, m)] -> [nV(, m)]."""
    a, single = _columns(coef)
    return _shaped(_core.spectral_exactPotential(modes, a), single)


def coexactStream(complex: dict, modes: dict, coef) -> np.ndarray:
    """The coexact part's stream function: the 2-form potential sum_coexact c_k X2_k / mu_k, read at the vertices (each vertex the area-weighted mean of
    its faces). Dirichlet (zero) on an open boundary. [K(, m)] -> [nV(, m)]."""
    a, single = _columns(coef)
    return _shaped(_core.spectral_coexactStream(_ic(complex), modes, a), single)


def splitPhase(complex: dict, modes: dict, w) -> dict:
    """The Hodge split of a 1-form w [nE] on the intrinsic edges by the modes, POINTWISE parts only: ``coef`` [K]; ``exact``, ``coexact`` [nE] (the curl-free
    and divergence-free parts; on an open surface the potential is Neumann and the stream function Dirichlet, on a closed one there is no boundary; the residual outside the modes is w - exact - coexact); ``potential`` [nV] (exactPotential), ``stream`` [nV] (coexactStream), ``propagation`` [nV, 3]
    (-grad potential, sharpened). The shares of the *1 energy and the misfit are ratios of reductions: sum ``vertexEnergy`` of w, of ``exact``,
    of ``coexact`` and of w - exact over a partition's members (the measures one_form_energy, exact_energy, coexact_energy, exact_misfit_energy);
    exact_share, coexact_share, residual_share and exact_misfit_share are the derived measures read from those sums."""
    out = _core.spectral_splitPhase(_ic(complex), modes, np.asarray(w, dtype=np.float64).ravel())
    out["propagation"] = np.asarray(out["propagation"]).reshape(-1, 3)
    return out


def vertexEnergy(complex: dict, w) -> np.ndarray:
    """The *1 energy of a 1-form at the vertices: each edge's *1_e w_e^2 shared equally between its two ends, so the energy over any set of vertices (a
    tile, the whole complex) is the SUM of their values. w [nE] or [nE, m] -> [nV] or [nV, m]."""
    a, single = _columns(w)
    return _shaped(_core.spectral_vertexEnergy(_ic(complex), a), single)
