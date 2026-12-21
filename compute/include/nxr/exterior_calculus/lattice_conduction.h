#pragma once
// nxr::geometry::lattice_conduction: THE VOLUME CONDUCTOR ON A LATTICE'S CELL COMPLEX, every quantity the form it is (quasi-static Maxwell; one complex
// for head, air and sensors; the materials enter only through the Hodge star).
//
// THE COMPLEX. A lattice of `counts` points (row-major, the last axis fastest), axis-aligned, point (i, j, k) at origin + (i h0, j h1, k h2) in mm. Its
// cells, in the order of a volume manifold's cell counts:
//   0-cells  the points;
//   1-cells  the edges: the edges along axis 0 ((n0-1) n1 n2, edge (i, j, k) from point (i, j, k) to (i+1, j, k)), then along axis 1, then along axis 2,
//            each block row-major over its own counts;
//   2-cells  the faces: normal to axis 2 ((n0-1)(n1-1) n2, spanned by axes 0 then 1), normal to axis 1 ((n0-1) n1 (n2-1), spanned by 2 then 0), normal
//            to axis 0 (n0 (n1-1)(n2-1), spanned by 1 then 2), each oriented by its normal (right-handed), at its lowest corner;
//   3-cells  the cubes ((n0-1)(n1-1)(n2-1)).
// A 2-form on the DUAL faces (the flux of a current) sits on the primal edge each dual face crosses: an "edge" array holds it.
//
// THE QUANTITIES (SI units in the values; mm for positions; the integrated values of forms, not densities):
//   conductivity sigma           per cube, S/m (a 3-form's density; the fill's fractions times the tissues' conductivities)
//   star_sigma                   per edge, S: the dual face's conductance, sigma averaged over the up to four cubes the dual face crosses, times the dual face's
//                                area over the edge's length (L-H01 with a material: the finite integration technique's averaging)
//   primary current J_p          per edge, A: a current dipole Q (A.m) at a point, its components spread over the edges of each axis by the trilinear weights
//                                of the point among their midpoints, Q_a / h_a (the flux whose moment, sum flux x edge length, is Q)
//   source density dJ_p          per point, A: the net current into the point's dual cell, d0^T J_p (sinks negative)
//   potential phi                per point, V: d0^T star_sigma d0 phi = d0^T J_p on the points of the conductor (those with an edge of star > 0), conjugate
//                                gradients with the Jacobi preconditioner; the mean over the conductor is 0; the points outside it take the mean of their
//                                conducting neighbours (one ring, so a read at a boundary point is the conductor's value), the rest 0
//   electric field E = -d0 phi   per edge, V (the voltage along it)
//   volume current J_v           per edge, A: star_sigma E (Ohm's law); the total J = J_p + J_v has d0^T J = 0 on the conductor (conservation)
//   vector potential A           per edge, T.m^2 = Wb: mu_0 G * J (G = 1 / (4 pi |r|)), the Green's convolution of each axis' edge block, free space (zero
//                                padding to twice the lattice; the kernel's own transform; at 0 the kernel's mean over a cube, 2.38008 / h for a cube of side h)
//   magnetic field B = d1 A      per face, Wb (the flux through it: the circulation of A round it, Stokes)
//
//   insideToConductivity, edgeStar, dipoleCurrent (one element), depositElements (many), latticeAround, coboundary0 (d0^T), d0, d1, solveConduction, freeSpacePotential (G * edge values), readAtPoints (the sharp
//   of a form at points: the value over the cell's measure, trilinear on the cell's own staggered sub-lattice), streamlines (through readAtPoints).
#include <array>
#include <cstdint>
#include <vector>

namespace nxr::geometry::lattice_conduction {

using Counts = std::array<std::int64_t, 3>;
using Triple = std::array<double, 3>;

struct Lattice {
  Counts counts{};
  Triple origin{};    // mm, the point (0, 0, 0)
  Triple spacing{};   // mm, along each axis
};
std::int64_t points(const Lattice& g);
std::int64_t edges(const Lattice& g);
std::int64_t faces(const Lattice& g);
std::int64_t cubes(const Lattice& g);

/** sigma per cube from the INSIDE fractions of S nested closed surfaces ([cubes x S] row-major, innermost first: each surface inside the next) and S + 1
 *  conductivities (S/m; region 0 inside the first surface, region r between surfaces r - 1 and r, region S outside the last), mixed by `mixing`; the
 *  fraction of region r the difference of consecutive insides (clamped at 0: surfaces that cross are read as nested) */
/** how a cube holding several regions mixes their conductivities: Arithmetic, sum_r f_r sigma_r (the regions side by side, current along the interface);
 *  Harmonic, 1 / sum_r (f_r / sigma_r) (the regions in series, current across the interface: a thin insulating layer stays insulating; 0 when any region in the cube has sigma 0) */
enum class Mixing { Arithmetic, Harmonic };
std::vector<double> insideToConductivity(const std::vector<double>& inside, std::int64_t surfaces, const std::vector<double>& conductivity, Mixing mixing);
/** the Hodge star of 1-forms with the conductivity, per edge, S */
std::vector<double> edgeStar(const Lattice& g, const std::vector<double>& cubeConductivity);
/** d0: point values -> edge values (the difference along each edge, tip minus tail) */
std::vector<double> d0(const Lattice& g, const std::vector<double>& pointValues);
/** d0^T: edge values -> point values (each point: the edges ending at it minus the edges leaving it) */
std::vector<double> coboundary0(const Lattice& g, const std::vector<double>& edgeValues);
/** d1: edge values -> face values (the circulation round each face, by its orientation) */
std::vector<double> d1(const Lattice& g, const std::vector<double>& edgeValues);
/** the primary current of a current dipole `moment` (A.m) at `position` (mm), per edge (A); std::invalid_argument when the point is outside the lattice */
std::vector<double> dipoleCurrent(const Lattice& g, const Triple& position, const Triple& moment);
/** the primary current (A, per edge) of many current elements, each as dipoleCurrent spreads one: `moments` (A.m, [E x 3]) at `centres` (m, [E x 3]; a tetrahedral
 *  mesh's current elements, volume_conduction::currentElements). It keeps each element's moment and centre (the trilinear weights' mean is the point), so the
 *  field it makes differs from the elements' own by a second moment of the spread, at most 3 h^2 / 4 an element. One pass over the elements a call.
 *  std::invalid_argument for sizes that disagree, or an element outside the lattice */
std::vector<double> depositElements(const Lattice& g, const std::vector<double>& moments, const std::vector<double>& centres);
/** the lattice of `spacing` mm on every axis that holds the box [low, high] (mm) and at least `padding` mm more on each side, centred on the box; each count is the
 *  least at or above the need whose only prime factors are 2, 3 and 5 (the free-space convolution's FFT runs on twice the counts) */
Lattice latticeAround(const Triple& low, const Triple& high, double spacing, double padding);

struct ConductionSolution {
  std::vector<double> potential;   // per point, V
  int iterations = 0;
  double relativeResidual = 0;     // |b - L phi| / |b| at the end
  std::int64_t conductorPoints = 0;
};
/** solve d0^T star d0 phi = rhs (rhs per point, A) on the points with a conducting edge: conjugate gradients with the Jacobi preconditioner, to `tolerance`
 *  (relative residual) or `maxIterations`. std::invalid_argument for sizes that disagree, or a right-hand side that is not zero on the points outside the conductor */
ConductionSolution solveConduction(const Lattice& g, const std::vector<double>& star, const std::vector<double>& rhs, double tolerance, int maxIterations);

/** THE CONDUCTION OF A CURRENT DIPOLE ON THE LATTICE, every form of it: the primary current J_p = dipoleCurrent(position, moment); the source density d0^T J_p; the
 *  potential solving d0^T star d0 phi = d0^T J_p (solveConduction); the electric field E = -d0 phi; the volume current J_v = star E; the total current J = J_p + J_v
 *  (conserved on the conductor: d0^T J = 0). `star` per edge (S: edgeStar, or any other star of the lattice's edges). Cost: one solve. */
struct Conduction {
  std::vector<double> primary;        // per edge, A
  std::vector<double> sourceDensity;  // per point, A
  std::vector<double> potential;      // per point, V
  std::vector<double> electric;       // per edge, V
  std::vector<double> volumeCurrent;  // per edge, A
  std::vector<double> current;        // per edge, A
  int iterations = 0;
  double relativeResidual = 0;
  std::int64_t conductorPoints = 0;
};
Conduction conduct(const Lattice& g, const std::vector<double>& star, const Triple& position, const Triple& moment, double tolerance, int maxIterations);

/** the free-space Green's convolution of an edge 1-form's or 2-form's values, each axis' block on its own staggered sub-lattice: out_e = sum_e' K(r_e - r_e')
 *  in_e' with K(d) = scale h_a^2 / (4 pi |d|) (d and h in metres), K(0) = scale h_a^2 2.38008 / (4 pi h) with h the cube root of the cell's volume. With scale
 *  mu_0 and the current's fluxes it is the vector potential's circulation along each edge (Wb). Spectral: one forward transform of the kernel, and one forward
 *  and one inverse transform an axis, on a lattice of twice the counts */
std::vector<double> freeSpacePotential(const Lattice& g, const std::vector<double>& edgeValues, double scale);

/** what a form's value is divided by to give its density at a point */
enum class Measure { Point, Edge, DualFace, Face };
/** a form's values read at points (mm, [P x 3]): Point gives [P] (trilinear on the points); the others [P x 3] (x y z), each axis' component trilinear on its
 *  own staggered sub-lattice over the cell's measure in m (an edge's length; a dual face's area; a face's area). Points outside are read at the border */
std::vector<double> readAtPoints(const Lattice& g, const std::vector<double>& values, Measure measure, const std::vector<double>& atPoints);

/** THE LATTICE'S OWN SHARE of some elements' field at points: what readAtPoints(Face) of d1(freeSpacePotential(depositElements(...), scale)) gives at point q for
 *  the elements listed for it alone (items[start[q] .. start[q + 1]]), by the four steps' stencils summed directly (no transform: the same linear map, exact to
 *  rounding). The near-field correction of particle-particle particle-mesh methods subtracts it and adds the listed elements' exact field. `moments` (A.m,
 *  [E x 3]) and `centres` (m, [E x 3]) as depositElements; `atPoints` (mm, [P x 3]) inside the lattice; out [P x 3] (T with scale mu_0). Threaded over the
 *  points; composed first: a point's read stencil and curl are applied to the kernel once over the box of deposit nodes its elements reach (three two-tap
 *  passes), so an element costs 48 table reads (its deposit's eight nodes for each of six component-axis pairs) */
std::vector<double> latticeShareOfElements(const Lattice& g, const std::vector<double>& moments, const std::vector<double>& centres, const std::vector<double>& atPoints,
                                           const std::vector<std::int64_t>& start, const std::vector<std::int32_t>& items, double scale);

struct Streamlines {
  std::vector<double> positions;        // [N x 3] mm, every line's points in turn
  std::vector<std::int32_t> line;       // [N] the line each point belongs to (the seed's index; a seed's two halves are one line, joined at the seed)
  std::vector<double> magnitude;        // [N] the field's density there
};
/** lines everywhere tangent to a form's density, from each seed (mm, [S x 3]) both ways: the midpoint rule with steps of `step` mm, ending outside the lattice,
 *  where the density falls below `stopFraction` times the seed's, after `maxSteps` steps a way, or when the line returns within a step of its seed (closed) */
Streamlines streamlines(const Lattice& g, const std::vector<double>& values, Measure measure, const std::vector<double>& seeds, double step, int maxSteps,
                        double stopFraction);

}  // namespace nxr::geometry::lattice_conduction
