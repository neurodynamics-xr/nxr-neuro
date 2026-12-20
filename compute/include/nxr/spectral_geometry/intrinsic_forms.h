#pragma once
// nxr::spectral — fields on the INTRINSIC complex the Hodge–Dirac modes are solved on, and their reading in the modes' FULL FORMS (spec
// docs/specs/2026-11-12-direction-timing.md;: one triangulation for the modes and everything applied to them). PURE MATHS: arrays in, arrays out.
//
//   IntrinsicComplex      the intrinsic complex as stored by `eigen solve`: its edges (tail, tip), lengths, d0 [E x V], d1 [F x E], the stars, the signposts (each edge's
//                angle at its tail and at its tip, each vertex's cone angle and reference neighbour), and, for what is AMBIENT, the input's vertex positions and
//                normals (the same vertices: the embedding)
//   tangentAt    an intrinsic edge's direction at one of its ends, as an ambient unit vector in the vertex's tangent plane: its signpost angle placed
//                between the two INPUT edges whose angles bracket it, their actual directions interpolated (exact on the input's own edges)
//   flat         an ambient vertex vector field (x y z a vertex) → a 1-form on the intrinsic edges: ω_e = ½ L_e (J_tail · t_tail + J_tip · t_tip), t the edge's
//                direction at each end (pointing tail → tip): the field integrated along the edge, trapezoid rule
//   sharp        a 1-form → a vertex vector field in the tangent planes: at each vertex the least-squares tangent vector v with v · t_e ≈ ω_e / L_e over its edges
//   area2form    a vertex density → a 2-form on the intrinsic faces (the density integrated: area × the mean of the face's vertices); vertexDensity: back (each
//                vertex the area-weighted mean of its faces' densities)
//   Modes        the full forms: P [V x K] the 0-form parts ψ/√2 (the eigenvectors), X2 [F x K] the 2-form parts χ/√2, μ, kind (0 exact, 2 coexact)
//   projectOneForm        a 1-form → the coefficients c [K x m] in the modes' 1-form parts φ_k (dψ/(μ√2) exact, ⋆1⁻¹ d1ᵀ ⋆2 χ/(μ√2) coexact), orthonormal in ⋆1 to 1/2:
//                c_k = 2 ⟨ω, φ_k⟩⋆1 — inner products, no solve
//   synthesizeOneForm       coefficients → the 1-form Σ c_k φ_k
//   projectTwoForm        a 2-form → the coefficients a [K x m] in the coexact 2-form parts (⋆2-orthonormal to 1/2): a_k = 2 ⟨σ, χ_k/√2⟩⋆2; synthesizeTwoForm: back
//   exactPotential  the exact part's potential: Σ_exact c_k P_k / μ_k, whose d0 IS the exact part of Σ c_k φ_k 
//   coexactStream   the coexact part's stream function: the 2-form potential Σ_coexact c_k X2_k / μ_k at the vertices (vertexDensity)
//   streamFunctionAtVertices  a 2-form part brought to the vertices as the solve's reference does (nxr.pipelines.hodge._W): each vertex the mean, over the faces round it, of
//                the dual 0-form ⋆2 X2 (one face one vote). How a coexact mode is drawn on the vertices: the mode's own 0-form part is 0
//   modesOf      the Hodge–Dirac mode solve's result (geometry::hodgeDiracEigensolve: rows 0-forms · 1-forms · 2-forms) as Modes
//   phaseCurrent  the phase current Im(z̄ dz) on the edges, J_e = Im(conj(z_tail) z_tip); phaseGradient: the phase step dφ on the edges. The same quantities as
//                 phase_gradient.h's (vectors at the vertices, by a vertex gradient): the discretisation is the operator the caller passes, never the function's
#include <Eigen/Dense>
#include <Eigen/Sparse>
#include <cstdint>
#include <vector>

#include "nxr/geometry/intrinsic_surface.h"
#include "nxr/geometry/surface_arrays.h"
#include "nxr/spectral_geometry/eigen.h"

namespace nxr::spectral {

struct IntrinsicComplex {
    int nV = 0, nE = 0, nF = 0;
    std::vector<std::int32_t> edges;           // [nE x 2] (tail, tip)
    Eigen::VectorXd length;                    // [nE]
    Eigen::SparseMatrix<double> d0, d1;        // [nE x nV], [nF x nE]
    Eigen::VectorXd star0, star1, star2;       // [nV], [nE], [nF]
    Eigen::VectorXd angleTail, angleTip;       // [nE] the signposts at each end (rad, in [0, cone angle))
    Eigen::VectorXd coneAngle;                 // [nV]
    std::vector<std::int32_t> reference;       // [nV] the reference neighbour
    Eigen::MatrixXd positions, normals;        // [nV x 3] the embedding: positions and unit outward vertex normals
    // the embedding of the signposts: per vertex its INPUT edges' signpost angles (ascending, the same coordinate as the intrinsic edges': flips keep the
    // reference and the cone angle) and their ambient unit directions (the input edge projected on the tangent plane); `attachEmbedding` fills them
    std::vector<std::vector<std::pair<double, Eigen::Vector3d>>> fans;
    // OPTIONAL: the face-to-vertex operator [nV x nF] of `vertexDensity` (faceToVertexOperator), built once by a caller that reads many 2-forms on this complex
    // (`attachFaceToVertex`); empty: vertexDensity builds it for its call
    Eigen::SparseMatrix<double> faceToVertex;
};

/** The embedding of the signposts from the INPUT mesh (`positions` [3 nV], `inputFaces` [3 nF_in], the same vertices; its own signposts, the input left
 *  as it is): normals (geometry-central's, corner-angle weighted) and, per vertex, its input edges' angles and directions. An intrinsic edge's direction is then interpolated between
 *  the two input edges whose angles bracket its own (exact on every input edge; no rescaling of the cone angle, which distorts on a rough mesh). */
void attachEmbedding(IntrinsicComplex& c, const double* positions, const std::int32_t* inputFaces, int nFin);

/** The embedding of the signposts from an geometry::IntrinsicSurface (normals: geometry-central's corner-angle-weighted; per vertex its input edges' raw signpost angles
 *  and directions). `intrinsicComplex` calls it. */
void attachEmbedding(IntrinsicComplex& c, nxr::geometry::IntrinsicSurface& surface);

/** The complex of a surface's arrays (geometry-central's intrinsic Delaunay triangulation, with signposts): its edges, lengths, d0, d1, the stars (⋆0 the mesh's recorded mass, ⋆1 the
 *  cotan weights, ⋆2 = 1 / area), the signposts, and the embedding (`positions` [3 nV], the INPUT `faces` [3 nF_in] for the vertex normals, corner-angle weighted).
 *  What `eigen solve` stores, built in memory (tests; a caller with no stored package). */
IntrinsicComplex intrinsicComplex(const nxr::geometry::SurfaceArrays& surface, double star1Floor = 0.0);
// ⋆1 is the modes' (geometry::hodgedirac::raiseStar1 with `star1Floor`, the same as hodgedirac::assemble's): the forms read the modes with the weights they were
// solved with (a raw weight of 0 would make ⋆1⁻¹ infinite in the coexact parts)

/** The direction of edge e at its tail (atTip false) or tip (atTip true), pointing ALONG the edge (tail → tip), as an ambient unit vector. */
Eigen::Vector3d tangentAt(const IntrinsicComplex& c, int e, bool atTip);

/** An ambient vertex field J [3V x m] (rows x y z per vertex) → a 1-form [nE x m] on the intrinsic edges. */
Eigen::MatrixXd flat(const IntrinsicComplex& c, const Eigen::MatrixXd& J);
/** THE SHARP: a 1-form [nE x m] → the vertex tangent vectors [3V x m] (least squares over each vertex's own edges: x_v = A_v⁻¹ Σ_e t_e (w_e / L_e) in the
 *  vertex's tangent basis, A_v = Σ_e t_e t_eᵀ). Linear in w, so it is one sparse operator [3V x nE] (at most 3 entries an edge end), built once and applied. */
Eigen::SparseMatrix<double> sharpOperator(const IntrinsicComplex& c);
/** THE SAME SHARP ON ANY EDGES: `edges` [nE x 2] (tail, tip) of `nV` vertices, their `length` [nE], `tangent` [2 nE] the unit direction of edge e at its tail (entry 2 e) and at its tip (2 e + 1), both pointing
 *  ALONG the edge (tail to tip; the intrinsic complex's are its signposts', a surface's own chords are the same at both ends), and `normals` [nV x 3] the vertex normals that give each tangent plane (a zero normal:
 *  the xy plane). An edge of no length is left out; a vertex whose edges do not span its plane (the determinant of A_v below 1e-12) gets no vector. `sharpOperator(c)` is this on the complex's own. */
Eigen::SparseMatrix<double> sharpOperator(int nV, const std::int32_t* edges, int nE, const double* length, const std::vector<Eigen::Vector3d>& tangent, const Eigen::MatrixXd& normals);
/** sharpOperator(c) w. */
Eigen::MatrixXd sharp(const IntrinsicComplex& c, const Eigen::MatrixXd& w);

/** THE DIPOLE MOMENTS OF A SURFACE CURRENT given by its forms, as a head model takes them: [3V x m], x y z a vertex, the vertex's mass ⋆0_v times the current density at v
 *  (units: the complex's area times the forms' density, e.g. m² × A·m/m² = A·m). Two sparse operators (local and linear: no synthesis on the vertices is formed):
 *  - `normal` [3V x nF]: the NORMAL current, a 2-form σ (its flux through each face, positive along the outward normal) -> ⋆0_v vertexDensity(σ)_v n_v, n_v the complex's
 *    unit outward vertex normal (`normals`, whose tangent plane the sharp is in);
 *  - `tangential` [3V x nE]: the TANGENT current, a 1-form w (its flow along each edge, positive tail -> tip) -> ⋆0_v ♯(w)_v (`sharpOperator`).
 *  A Hodge–Dirac solve's modes are the currents' bases as the forms split them (docs/specs/2026-11-13-cycle-pattern.md): the normal current in the coexact modes'
 *  2-form parts, the tangent current in every mode's 1-form part, each part √2 times the stored one (unit norm of the density: Σ ⋆2 X2² = Σ ⋆1 φ² = 1/2). The dipoles of
 *  coefficients a (coexact modes) and c (every mode) are normal √2 X2 a + tangential √2 φ c, φ the modes' 1-form parts (`oneFormParts`, or the solve's stored edge rows). */
struct CurrentDipoles {
    Eigen::SparseMatrix<double> normal;        // [3V x nF]
    Eigen::SparseMatrix<double> tangential;    // [3V x nE]
};
CurrentDipoles currentDipoles(const IntrinsicComplex& c);

/** THE POINTWISE FORMS of the exact tile integrals of a 1-form on the complex (the discrete Stokes and divergence theorems, additive up the tile tree). A tile's value is the SUM of these over
 *  its vertices: the measures `outflow` and `circulation`, `nxr::selection::reduce` with measure sum over the tile's vertices (a reduction is never a function here).
 *  vertexOutflow: the OUTFLOW of the vector field whose 1-form is u (u = d0 f for ∇f) out of each vertex's barycentric region = −(d0ᵀ ⋆1 u)_v (the interior edges cancel in a sum over a tile); a tile's mean divergence is its sum over the area.
 *  vertexCirculation: the circulation of w, each face's (d1 w)_f shared equally among its vertices (n/3 of it to each of the 3), so a tile's sum is Σ over faces of (d1 w)_f × (the share of the face's corners in the tile: n/3); a winding number × 2π round a phase defect.
 *  The extrinsic form for a vertex field (a face-constant tangent vector a face, nxr measure/integrals) is nxr::integrals. */
Eigen::VectorXd vertexOutflow(const IntrinsicComplex& c, const Eigen::VectorXd& u);
Eigen::VectorXd vertexCirculation(const IntrinsicComplex& c, const Eigen::VectorXd& w);
/** THE POINTWISE FORM of the ⋆1 ENERGY of a 1-form, Σ_e ⋆1_e w_e² (the squared norm the modes' 1-forms are orthonormal in): each edge's ⋆1_e w_e² shared equally between its two
 *  ends, so the whole complex's energy, and a tile's, is the SUM of its vertices' values (the measure sum over any partition, `nxr::selection::reduce`; a share of energy is a
 *  ratio of such sums, derived at read). w [nE x m], one column a frame → [V x m]. */
Eigen::MatrixXd vertexEnergy(const IntrinsicComplex& c, const Eigen::MatrixXd& w);

/** A vertex density [V x m] → a 2-form [nF x m] (area × the mean of the face's vertices); and back (the area-weighted mean of a vertex's faces). */
Eigen::MatrixXd area2form(const IntrinsicComplex& c, const Eigen::MatrixXd& rho);
Eigen::MatrixXd vertexDensity(const IntrinsicComplex& c, const Eigen::MatrixXd& sigma);
/** vertexDensity as ONE sparse operator [nV x nF] (L-H02): W(v, f) = 1 / (the area of the faces round v) for each face f round v, so vertexDensity(σ) = W σ for every column at
 *  once. Built in one pass over the faces; `attachFaceToVertex` keeps it in the complex so every later reading is one sparse product. */
Eigen::SparseMatrix<double> faceToVertexOperator(const IntrinsicComplex& c);
void attachFaceToVertex(IntrinsicComplex& c);

struct Modes {
    Eigen::MatrixXd P;                         // [V x K] the 0-form parts ψ/√2
    Eigen::MatrixXd X2;                        // [F x K] the 2-form parts χ/√2 (0 on an exact mode)
    Eigen::VectorXd mu;                        // [K]
    std::vector<int> kind;                     // [K] 0 exact · 2 coexact
    // OPTIONAL: each mode's 1-form part φ_k = dψ/(μ√2) (exact) or ⋆1⁻¹ d1ᵀ ⋆2 χ/(μ√2) (coexact) on the intrinsic edges, [nE x K], float32 as the package stores it
    // (`<stem>_forms1`). Empty (no columns): the readings below make it from P, X2, μ and the complex, the same numbers to float precision.
    Eigen::MatrixXf X1;
    bool hasOneFormParts() const { return X1.cols() > 0 && X1.cols() == mu.size(); }
};

/** The 1-form d0 A + ⋆1⁻¹ d1ᵀ ⋆2 B made by a 0-form part A [nV x m] and a 2-form part B [nF x m] (what the 1-form of a mixed form is: the exact part's d0 and the coexact part's codifferential).
 *  The one expression both `synthesizeOneForm` and `oneFormParts` use; a solve that has its modes' 0- and 2-form parts as plain arrays calls it with its own operators. */
Eigen::MatrixXd oneFormFromParts(const Eigen::SparseMatrix<double>& d0, const Eigen::SparseMatrix<double>& d1, const Eigen::VectorXd& star1, const Eigen::VectorXd& star2,
                                 const Eigen::MatrixXd& zeroFormPart, const Eigen::MatrixXd& twoFormPart);
/** THE MODES' 1-FORM PARTS [nE x K]: column k is φ_k = dP_k/μ_k (an exact mode) or ⋆1⁻¹ d1ᵀ ⋆2 X2_k/μ_k (a coexact one), the 1-form part of the mixed Hodge–Dirac mode, orthonormal in ⋆1 to 1/2.
 *  What `projectOneForm` and `synthesizeOneForm` read the modes by; the eigensolve stores it (`<stem>_forms1`) so a reading need not rebuild it. Made in blocks of columns (no [nE x K x anything] temporary). */
Eigen::MatrixXd oneFormParts(const IntrinsicComplex& c, const Modes& m);

Eigen::MatrixXd projectOneForm(const IntrinsicComplex& c, const Modes& m, const Eigen::MatrixXd& w);       // [K x m]; 0 on nothing (every mode has a 1-form part)
Eigen::MatrixXd synthesizeOneForm(const IntrinsicComplex& c, const Modes& m, const Eigen::MatrixXd& coef);   // [nE x m]
Eigen::MatrixXd projectTwoForm(const IntrinsicComplex& c, const Modes& m, const Eigen::MatrixXd& sigma);   // [K x m]; 0 on exact modes
Eigen::MatrixXd synthesizeTwoForm(const IntrinsicComplex& c, const Modes& m, const Eigen::MatrixXd& coef);   // [nF x m]
/** THE HODGE SPLIT AS A GAIN on the stored Hodge–Dirac modes (spectral form; the Poisson solves of hodge_split.h are its cell form): mode k's gain toward
 *  the potential of the parts of kind `kind`, the kind's indicator times 1/μ_k (nxr/signal/shapes.h: kindIndicator, diracInverse). The gradient potential α is
 *  Σ_k g_k(0) c_k P_k (exactPotential), the rotational stream function ψ the coexact modes' 2-form parts read the same way (coexactStream). */
double hodgePotentialGain(const Modes& m, Eigen::Index k, int kind);
Eigen::MatrixXd exactPotential(const Modes& m, const Eigen::MatrixXd& coef);                  // [V x m] Σ_exact c_k P_k / μ_k
Eigen::MatrixXd coexactStream(const IntrinsicComplex& c, const Modes& m, const Eigen::MatrixXd& coef);  // [V x m] vertexDensity(Σ_coexact c_k X2_k / μ_k)
/** THE STREAM FUNCTION AT THE VERTICES of 2-form parts `twoForm` [nF x m] on a triangulation of `nV` vertices (`faces` [3 nF] its faces' corners, `star2` [nF] its ⋆2 = 1 / area):
 *  S_v = (1 / n_v) Σ_{f ∋ v} ⋆2_f X2_f, n_v the faces round v (a vertex in no face: 0). The face-to-vertex operator of the reference solve (nxr.pipelines.hodge._W), by which a
 *  coexact Hodge–Dirac mode is drawn on the vertices; not a part of the mode (its 0-form part is 0). Throws std::invalid_argument on sizes that disagree or a corner outside [0, nV). */
Eigen::MatrixXd streamFunctionAtVertices(int nV, const std::vector<std::int32_t>& faces, const Eigen::VectorXd& star2, const Eigen::MatrixXd& twoForm);
/** The modes of a Hodge–Dirac solve (positive μ, kinds 0 exact and 2 coexact; nV, nE, nF the pencil's): P the 0-form rows, X2 the 2-form rows.
 *  Throws std::invalid_argument on a result whose rows are not nV + nE + nF, a negative μ (a `bothSigns` solve) or a harmonic mode. */
Modes modesOf(const nxr::geometry::EigenResult& r, int nV, int nE, int nF);

/** A PATTERN in a band's coefficients on the cortex (spec docs/specs/2026-11-13-cycle-pattern.md). `rows` names each coefficient: (mode k, part), part 2 the
 *  normal current's 2-form coefficient (a coexact mode), part 1 the tangent current's 1-form coefficient (any mode); `m` [rows] complex. Returns three
 *  complex vertex fields [V]: S, the stream function of the tangent part's divergence-free (coexact) piece, Σ (c_k / μ_k) P_k; A, the potential of its
 *  curl-free (exact) piece, Σ (c_k / μ_k) P_k; ρ, the normal current, vertexDensity(synthesizeTwoForm(a)). Throws std::invalid_argument on a row outside the modes
 *  or a normal row of an exact mode. */
struct PatternFields { Eigen::VectorXcd S, A, rho; };
PatternFields patternFields(const IntrinsicComplex& c, const Modes& m, const std::vector<std::pair<int, int>>& rows, const Eigen::VectorXcd& coef);

/** THE HODGE SPLIT OF A 1-FORM w on the intrinsic edges (e.g. `phaseGradient(complex, x)` or `phaseCurrent(complex, x)` of a complex field, or any edge values) by inner
 *  products with the modes' 1-forms: the exact (curl-free) part, d of a potential, and the coexact (divergence-free) part, the curl of a stream function; the residual
 *  (outside the modes) is w − exact − coexact. POINTWISE only: `potential` φ [V] with d0 φ = the exact part; `propagation` −∇φ at the vertices [3V] (sharpened);
 *  `stream` the coexact part's 2-form potential at the vertices. On an open surface the potential is Neumann (zero normal flux) and the stream function Dirichlet (zero
 *  on the rim); on a closed surface there is no boundary. The shares of the ⋆1 energy and the misfit are ratios of reductions: `vertexEnergy` of w, of the exact
 *  part, of the coexact part and of w − exact, summed over a partition's members (measures one_form_energy, exact_energy, coexact_energy,
 *  exact_misfit_energy), and the derived measures exact_share, coexact_share, residual_share and exact_misfit_share read from those sums. */
struct PhaseSplit {
  Eigen::VectorXd coef, exact, coexact;      // [K] the coefficients; [nE] the exact and coexact parts
  Eigen::VectorXd potential, stream;         // [V]
  Eigen::MatrixXd propagation;               // [3V x 1]
};
PhaseSplit splitPhase(const IntrinsicComplex& c, const Modes& m, const Eigen::VectorXd& w);
/** splitPhase on a batch of 1-forms [nE x m] (one column a sample) as matrix products, the sharp operator built once by the caller (sharpOperator). */
struct PhaseSplits {
  Eigen::MatrixXd coefficients, exact, coexact;          // [K x m]; [nE x m] the exact and coexact parts
  Eigen::MatrixXd potential, stream;                     // [V x m]
  Eigen::MatrixXd propagation;                           // [3V x m]
};
PhaseSplits splitPhases(const IntrinsicComplex& c, const Modes& m, const Eigen::MatrixXd& oneForms, const Eigen::SparseMatrix<double>& sharpWeights);
/** THE PHASE GRADIENT on the intrinsic edges: the phase step w_e = arg(x_tip conj(x_tail)) (rad, in (−π, π]) of complex vertex fields x [V x m], one column a frame:
 *  dφ integrated along each edge. The same quantity as the vertex `phaseGradient(j, p)` (phase_gradient.h), discretised on the edges of the complex given. [nE x m] */
Eigen::MatrixXd phaseGradient(const IntrinsicComplex& c, const Eigen::MatrixXcd& x);
/** THE PHASE CURRENT on the intrinsic edges: J_e = Im(conj(z_tail) z_tip) = |z_tail| |z_tip| sin(arg z_tip − arg z_tail) of complex vertex fields z [V x m], one
 *  column a frame: Im(z̄ dz) integrated along each edge (tail → tip). The same quantity as the vertex `phaseCurrent(Z, components, G, N)` (phase_gradient.h),
 *  discretised on the edges of the complex given; the two agree through `flat` / `sharp` to second order in the phase step. Which discretisation is the
 *  caller's: the operator it passes. [nE x m] */
Eigen::MatrixXd phaseCurrent(const IntrinsicComplex& c, const Eigen::MatrixXcd& z);

}  // namespace nxr::spectral
