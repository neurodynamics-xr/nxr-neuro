// nxr::geometry — the geometry toolbox's implementations run as steps (nxr/geometry/operation_implementations.h). Each wraps the toolbox's own function
// (cell_domains.h, homology.h, mesh_checks.h, lattice_spectrum.h) between the arrays its signature declares; nothing here is a second implementation of them.
#include "nxr/geometry/operation_implementations.h"

#include <cmath>
#include <complex>
#include <mutex>
#include <stdexcept>
#include <string>
#include <vector>

#include <Eigen/Dense>

#include "nxr/core/operation.h"
#include "nxr/geometry/cell_domains.h"
#include "nxr/geometry/homology.h"
#include "nxr/geometry/lattice_spectrum.h"
#include "nxr/geometry/mesh_checks.h"
#include "nxr/optimisation/sphere_fit.h"

namespace nxr::geometry {

namespace {

namespace ops = nxr::operators;
namespace ls = lattice_spectrum;

// THE SURFACE OF A PARAMETRIC MANIFOLD as its implementations give it: the domain's cells, the positions by the three formulas (positions_by_formulas), the
// Betti numbers of its cells (homology.h, the triangle mesh's fast path) and, on the sphere, its round sphere when it is one (mesh_checks.h). Cost: one pass a
// formula over the vertices, one over the faces for the homology and the sphere.
ops::OperationArrays parametricSurface(domain::TriangulatedDomain cells, const ops::OperationParameters& parameters, const std::string& domain_name) {
  std::vector<double> positions = domain::positions_by_formulas(cells, ops::textsOf(parameters, "positions"), domain_name);
  const auto vertices = cells.n_points(), faces = cells.n_faces();
  ops::OperationArrays out;
  out["surface/betti"] = ops::OperationArray::of(homology::bettiOfTriangleMesh(cells.faces, vertices).betti, {3});
  if (domain_name == "icosahedral")
    if (const auto sphere = round_sphere(positions, cells.faces)) out["surface/sphere"] = ops::OperationArray::of(std::vector<double>(sphere->begin(), sphere->end()), {4});
  out["surface/positions"] = ops::OperationArray::of(std::move(positions), {vertices, 3});
  out["surface/faces"] = ops::OperationArray::of(std::move(cells.faces), {faces, 3});
  return out;
}

// L-M27: the cells of the icosahedral subdivision, each vertex placed at the three formulas of its point (x y z) on the unit sphere.
ops::OperationArrays icosahedralSubdivision(const ops::OperationArrays&, const ops::OperationParameters& parameters) {
  const double subdivisions = ops::numberOf(parameters, "subdivisions");
  if (subdivisions < 0 || subdivisions > domain::kMaxIcosahedralSubdivisions)
    throw std::invalid_argument("icosahedral_subdivision: the icosahedral domain's subdivisions is a whole number from 0 to " + std::to_string(domain::kMaxIcosahedralSubdivisions));
  return parametricSurface(domain::icosahedral_subdivision(static_cast<int>(subdivisions)), parameters, "icosahedral");
}

// L-M26: the cells of the triangulated lattice, each vertex placed at the three formulas of its coordinates u v.
ops::OperationArrays triangulatedLattice(const ops::OperationArrays&, const ops::OperationParameters& parameters) {
  const auto& vertices = ops::numbersOf(parameters, "vertices");
  const auto& origin = ops::numbersOf(parameters, "origin");
  const auto& spacing = ops::numbersOf(parameters, "spacing");
  const auto& periodic = ops::numbersOf(parameters, "periodic");
  for (const double n : vertices)
    if (n != std::floor(n) || std::abs(n) > 1e9) throw std::invalid_argument("triangulated_lattice: the lattice's `vertices` is [vertices along u, vertices along v], two whole numbers");
  return parametricSurface(domain::triangulated_lattice(static_cast<std::int64_t>(vertices[0]), static_cast<std::int64_t>(vertices[1]), origin[0], origin[1], spacing[0], spacing[1],
                                                        periodic[0] != 0, periodic[1] != 0),
                           parameters, "lattice");
}

// a lattice's counts and spacing, as the dispatch states a read lattice's attributes (`<role>_shape`, `<role>_spacing`)
void latticeOf(const ops::OperationParameters& parameters, const std::string& role, ls::Counts& counts, ls::Spacing& spacing) {
  const auto& shape = ops::numbersOf(parameters, role + "_shape");
  const auto& steps = ops::numbersOf(parameters, role + "_spacing");
  if (shape.size() != 3 || steps.size() != 3) throw std::invalid_argument("lattice Fourier transform: '" + role + "' lies on no lattice of three axes");
  for (std::size_t a = 0; a < 3; ++a) {
    counts[a] = static_cast<std::int64_t>(shape[a]);
    spacing[a] = steps[a];
  }
}

// L-B01 forward: one real channel on a lattice -> its half spectrum (numpy rfftn, unscaled) on the lattice's frequencies (each bin's signed frequency along
// the three axes, cycles per length unit). Cost: one FFT of the lattice.
ops::OperationArrays latticeForward(const ops::OperationArrays& reads, const ops::OperationParameters& parameters) {
  ls::Counts counts{};
  ls::Spacing spacing{};
  latticeOf(parameters, "x", counts, spacing);
  const auto values = ops::realsOf(reads.at("x/values"), "the field x");
  if (static_cast<std::int64_t>(values.size()) != ls::voxels(counts))
    throw std::invalid_argument("lattice Fourier transform: the field x holds " + std::to_string(values.size()) + " values; one real channel on its " + std::to_string(ls::voxels(counts)) + " voxels is read");
  std::vector<ls::cd> spectrum = ls::forward(values, counts);
  const std::int64_t bins = ls::bins(counts);
  const auto kx = ls::frequencyAxes(counts, spacing, 0), ky = ls::frequencyAxes(counts, spacing, 1), kz = ls::frequencyAxes(counts, spacing, 2);
  std::vector<double> positions;
  positions.reserve(static_cast<std::size_t>(3 * bins));
  for (const double x : kx)
    for (const double y : ky)
      for (const double z : kz) positions.insert(positions.end(), {x, y, z});
  ops::OperationArrays out;
  out["frequencies/positions"] = ops::OperationArray::of(std::move(positions), {bins, 3});
  out["spectrum/values"] = ops::OperationArray::of(std::move(spectrum), {bins});
  return out;
}

// L-B01 inverse: the half spectrum of a lattice -> its real values on the lattice (numpy irfftn). Cost: one inverse FFT of the lattice.
ops::OperationArrays latticeInverse(const ops::OperationArrays& reads, const ops::OperationParameters& parameters) {
  ls::Counts counts{};
  ls::Spacing spacing{};
  latticeOf(parameters, "volume", counts, spacing);
  const ops::OperationArray& spectrum = reads.at("spectrum/values");
  if (spectrum.dtype != "complex128") throw std::invalid_argument("lattice Fourier transform: the spectrum holds " + spectrum.dtype + " values, not complex128");
  if (spectrum.size() != ls::bins(counts))
    throw std::invalid_argument("lattice Fourier transform: the spectrum has " + std::to_string(spectrum.size()) + " bins; the half spectrum of the volume has " + std::to_string(ls::bins(counts)));
  const auto* bins = static_cast<const ls::cd*>(spectrum.data);
  std::vector<double> values = ls::inverse(std::vector<ls::cd>(bins, bins + spectrum.size()), counts);
  ops::OperationArrays out;
  const auto voxels = static_cast<std::int64_t>(values.size());
  out["x/values"] = ops::OperationArray::of(std::move(values), {voxels});
  return out;
}

// L-M23 sphereThroughPoints: THE SPHERE THE POINTS LIE ON (optimisation/sphere_fit.h, fitSphere): `points` [n x 3], at least 4; the cost geometric (the distances
// to the sphere) or algebraic (closed form). Gives no object: its answer is the radius, the centre and the root mean square distance of the points to the sphere,
// in the points' unit. Cost: O(n) a cost evaluation.
ops::OperationArrays sphereThroughPoints(const ops::OperationArrays& reads, const ops::OperationParameters& parameters) {
  const std::string op = "sphere through points: ";
  const std::string& cost = ops::textOf(parameters, "cost");
  if (cost != "geometric" && cost != "algebraic") throw std::invalid_argument(op + "`cost` is \"geometric\" (the distances to the sphere) or \"algebraic\" (closed form), not \"" + cost + "\"");
  const std::vector<double> p = ops::realsOf(reads.at("points/positions"), "the points' positions");
  if (p.size() % 3 != 0) throw std::invalid_argument(op + "positions are [n x 3]");
  const auto n = static_cast<Eigen::Index>(p.size() / 3);
  if (n < 4) throw std::invalid_argument(op + "the points are " + std::to_string(n) + ": a sphere is fitted to at least 4");
  const Eigen::MatrixXd x = Eigen::Map<const Eigen::Matrix<double, Eigen::Dynamic, 3, Eigen::RowMajor>>(p.data(), n, 3);
  optimisation::SphereFitOptions options;
  options.cost = cost == "algebraic" ? optimisation::SphereCost::Algebraic : optimisation::SphereCost::Geometric;
  const optimisation::Sphere sphere = optimisation::fitSphere(x, Eigen::VectorXd(), options);
  const double rms = std::sqrt(((x.rowwise() - sphere.centre.transpose()).rowwise().norm().array() - sphere.radius).square().mean());
  ops::OperationArrays out;
  out["answer/radius"] = ops::OperationArray::of(std::vector<double>{sphere.radius}, {1});
  out["answer/centre"] = ops::OperationArray::of(std::vector<double>{sphere.centre[0], sphere.centre[1], sphere.centre[2]}, {3});
  out["answer/rms_distance"] = ops::OperationArray::of(std::vector<double>{rms}, {1});
  return out;
}

void bindOne(const char* id, const char* function, ops::OperationArrays (*call)(const ops::OperationArrays&, const ops::OperationParameters&)) {
  auto callable = std::make_shared<ops::ArrayCallable>();
  callable->call = call;
  ops::bindOperationCallable(id, "C++", function, std::move(callable));
}

}  // namespace

void bindGeometryImplementations() {
  static std::once_flag once;
  std::call_once(once, [] {
    bindOne("L-M26", "triangulated_lattice", triangulatedLattice);
    bindOne("L-M27", "icosahedral_subdivision", icosahedralSubdivision);
    bindOne("L-B01", "forward", latticeForward);
    bindOne("L-B01", "inverse", latticeInverse);
    bindOne("L-M23", "sphereThroughPoints", sphereThroughPoints);
  });
}

}  // namespace nxr::geometry
