// nxr::geometry — the geometry toolbox's implementations run as steps (nxr/geometry/operation_implementations.h). Each wraps the toolbox's own function
// (cell_domains.h, homology.h, mesh_checks.h, lattice_spectrum.h) between the arrays its signature declares; nothing here is a second implementation of them.
#include "nxr/geometry/operation_implementations.h"

#include <array>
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
#include "nxr/geometry/lattice.h"
#include "nxr/geometry/mesh_checks.h"
#include "nxr/geometry/point_transform.h"
#include "nxr/geometry/space_time_views.h"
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

// the faces of a surface as the int32 array the geometry functions read
std::vector<std::int32_t> faceIndices(const ops::OperationArray& faces, const std::string& what) {
  std::vector<std::int32_t> out;
  for (const auto i : ops::integersOf(faces, what)) out.push_back(static_cast<std::int32_t>(i));
  return out;
}

// L-DR01 restrictToGeodesicPath (with L-M14's read at the path's points): the field on the product of a surface and a line, restricted to the geodesic path
// between two vertices, and the speed of the pattern along it (space_time_views.h). `field/values` [n x T] the surface fastest, real or complex; `surface` the
// field's first factor, `line_cells`, `line_spacing` its second. Gives the path's points [N x 3], their arc length [N], the restricted field [N x T] (the path
// points fastest) and a record of one point with the speed. Cost: one read of the field (n T values), O(N T) for the restriction and the speed.
ops::OperationArrays restrictToPath(const ops::OperationArrays& reads, const ops::OperationParameters& parameters) {
  const std::string op = "restrict_to_path: ";
  const std::vector<double> positions = ops::realsOf(reads.at("surface/positions"), "the surface's positions");
  const std::vector<std::int32_t> faces = faceIndices(reads.at("surface/faces"), "the surface's faces");
  const auto vertices = static_cast<std::int64_t>(positions.size() / 3);
  const auto& line_cells = ops::numbersOf(parameters, "line_cells");
  const auto& line_spacing = ops::numbersOf(parameters, "line_spacing");
  if (line_cells.empty() || !(line_cells[0] >= 1) || line_spacing.size() != 1)
    throw std::invalid_argument(op + "`field` lies on a product of a surface and a line (the line's count of points and its spacing are stated)");
  const auto count = static_cast<std::int64_t>(line_cells[0]);
  const ops::OperationArray& values = reads.at("field/values");
  if (values.size() != vertices * count)
    throw std::invalid_argument(op + "`field` holds " + std::to_string(values.size()) + " values; [" + std::to_string(vertices) + " x " + std::to_string(count) + "] are read, the surface fastest");
  const bool complex = values.dtype == "complex128" || values.dtype == "complex64";
  std::vector<std::complex<double>> converted;   // a complex128 field is read in place
  const std::complex<double>* read_values = static_cast<const std::complex<double>*>(values.data);
  if (values.dtype != "complex128") {
    converted.resize(static_cast<std::size_t>(values.size()));
    if (values.dtype == "complex64") {
      const auto* narrow = static_cast<const std::complex<float>*>(values.data);
      for (std::size_t k = 0; k < converted.size(); ++k) converted[k] = std::complex<double>(narrow[k]);
    } else {
      const std::vector<double> real = ops::realsOf(values, "the field");
      for (std::size_t k = 0; k < converted.size(); ++k) converted[k] = real[k];
    }
    read_values = converted.data();
  }
  const PathRestriction path = restrictToGeodesicPath(positions.data(), static_cast<int>(vertices), faces.data(), static_cast<int>(faces.size() / 3), static_cast<std::int64_t>(ops::numberOf(parameters, "from")),
                                                      static_cast<std::int64_t>(ops::numberOf(parameters, "to")), ops::numberOf(parameters, "spacing"), read_values, complex, count, line_spacing[0],
                                                      ops::textOf(parameters, "part"));
  const auto points = static_cast<std::int64_t>(path.arclength.size());
  ops::OperationArrays out;
  out["path/positions"] = ops::OperationArray::of(std::vector<double>(path.positions), {points, 3});
  out["arclength/values"] = ops::OperationArray::of(std::vector<double>(path.arclength), {points});
  out["restricted/values"] = ops::OperationArray::of(std::vector<double>(path.shown), {points * count});
  out["record/positions"] = ops::OperationArray::of(std::vector<double>{0, 0, 0}, {1, 3});
  out["speed/values"] = ops::OperationArray::of(std::vector<double>{path.speed}, {1});
  return out;
}

// L-M21 logMapChart: the local chart of a surface about a vertex, (r cos theta, r sin theta) of each vertex's geodesic polar coordinates [n x 2] (space_time_views.h)
ops::OperationArrays logMapAbout(const ops::OperationArrays& reads, const ops::OperationParameters& parameters) {
  const std::vector<double> positions = ops::realsOf(reads.at("surface/positions"), "the surface's positions");
  const std::vector<std::int32_t> faces = faceIndices(reads.at("surface/faces"), "the surface's faces");
  const std::string& mesh = ops::textOf(parameters, "mesh");
  if (mesh != "intrinsic" && mesh != "embedded") throw std::invalid_argument("log_map: `mesh` is intrinsic or embedded (it has no default)");
  const auto vertices = static_cast<std::int64_t>(positions.size() / 3);
  ops::OperationArrays out;
  out["chart/values"] = ops::OperationArray::of(logMapChart(positions.data(), static_cast<int>(vertices), faces.data(), static_cast<int>(faces.size() / 3),
                                                               static_cast<std::int64_t>(ops::numberOf(parameters, "centre")), mesh == "intrinsic"),
                                                  {vertices, 2});
  return out;
}

// L-M23 carryByTransition (positions) with L-M25 (a field on a lattice): what lies in a transition's FROM volume carried into its TO volume. `transition/values` one
// affine [3 x 4] (to millimetres = A from millimetres + t). Each surface of the list `surfaces`: its vertices through the affine (transformPoints), the faces kept.
// The field `source` on the from lattice: read at every voxel of the to lattice through one composed affine (to voxel, to millimetres, the inverse of the affine,
// from voxel) with `interpolation` ("nearest" or "trilinear": no default) and `fill` (0) outside the from lattice; with `level` the values at or above it are 1, the
// others 0. The lattices' counts and transforms are the reads' attributes (`source_shape`, `source_voxel_to_mm`, `to_shape`, `to_voxel_to_mm`). Cost: one pass over the
// vertices; one read of the field at each voxel of the to lattice.
ops::OperationArrays carryByTransition(const ops::OperationArrays& reads, const ops::OperationParameters& parameters) {
  const std::string op = "carry_by_transition: ";
  const std::vector<double> affine = ops::realsOf(reads.at("transition/values"), "the transition");
  if (affine.size() != 12) throw std::invalid_argument(op + "`transition` holds " + std::to_string(affine.size()) + " values, not one affine [3 x 4]");
  const auto surfaces = static_cast<std::int64_t>(ops::numberOf(parameters, "surfaces_count"));
  const bool carries_field = reads.count("source/values") != 0;
  if (surfaces == 0 && !carries_field) throw std::invalid_argument(op + "nothing to carry: give `surfaces`, `field` or both");
  if (!carries_field)
    for (const char* key : {"interpolation", "level", "fill"})
      if (ops::hasParameter(parameters, key)) throw std::invalid_argument(op + "`" + key + "` reads a field: give `field`, or leave `" + key + "` out");
  ops::OperationArrays out;
  const std::string from_frame = ops::hasParameter(parameters, "from_frame") ? ops::textOf(parameters, "from_frame") : std::string();
  for (std::int64_t k = 0; k < surfaces; ++k) {   // L-M23: each vertex through the affine, the faces kept
    const std::string role = "surfaces_" + std::to_string(k);
    const std::string own = ops::hasParameter(parameters, role + "_frame") ? ops::textOf(parameters, role + "_frame") : std::string();
    if (!own.empty() && !from_frame.empty() && own != from_frame)
      throw std::invalid_argument(op + "`" + role + "` lies in " + own + ", not in the transition's from system " + from_frame);
    std::vector<double> carried = transformPoints(ops::realsOf(reads.at(role + "/positions"), "the surface's positions"), affine, 3);
    const auto vertices = static_cast<std::int64_t>(carried.size() / 3);
    out["surface_" + std::to_string(k) + "/positions"] = ops::OperationArray::of(std::move(carried), {vertices, 3});
  }
  if (!carries_field) return out;
  if (!ops::hasParameter(parameters, "interpolation") || (ops::textOf(parameters, "interpolation") != "nearest" && ops::textOf(parameters, "interpolation") != "trilinear"))
    throw std::invalid_argument(op + "`interpolation` is \"nearest\" or \"trilinear\" (it has no default)");
  const double fill = ops::hasParameter(parameters, "fill") ? ops::numberOf(parameters, "fill") : 0.0;
  if (!std::isfinite(fill)) throw std::invalid_argument(op + "`fill` is a finite value");
  const bool leveled = ops::hasParameter(parameters, "level");
  const double level = leveled ? ops::numberOf(parameters, "level") : 0.0;
  if (leveled && !std::isfinite(level)) throw std::invalid_argument(op + "`level` is a finite value");
  const auto counts_of = [&](const std::string& role) {
    const auto& shape = ops::numbersOf(parameters, role + "_shape");
    if (shape.size() != 3) throw std::invalid_argument(op + "the volume '" + role + "' states no shape");
    return std::array<std::int64_t, 3>{static_cast<std::int64_t>(shape[0]), static_cast<std::int64_t>(shape[1]), static_cast<std::int64_t>(shape[2])};
  };
  const auto transform_of = [&](const std::string& role) {
    const auto& flat = ops::numbersOf(parameters, role + "_voxel_to_mm");
    if (flat.size() != 16) throw std::invalid_argument(op + "the volume '" + role + "' states no voxel_to_mm");
    Eigen::Matrix4d m;
    for (int r = 0; r < 4; ++r)
      for (int c = 0; c < 4; ++c) m(r, c) = flat[static_cast<std::size_t>(4 * r + c)];
    return m;
  };
  const auto source_counts = counts_of("source"), target_counts = counts_of("to");
  Eigen::Matrix4d to_mm = Eigen::Matrix4d::Identity();
  for (int r = 0; r < 3; ++r)
    for (int c = 0; c < 4; ++c) to_mm(r, c) = affine[static_cast<std::size_t>(4 * r + c)];
  const Eigen::Matrix4d composed = transform_of("source").inverse() * to_mm.inverse() * transform_of("to");
  std::array<double, 16> target_to_source{};
  for (int r = 0; r < 4; ++r)
    for (int c = 0; c < 4; ++c) target_to_source[static_cast<std::size_t>(4 * r + c)] = composed(r, c);
  const bool nearest = ops::textOf(parameters, "interpolation") == "nearest";
  std::vector<double> values = lattice::resample(ops::realsOf(reads.at("source/values"), "the field"), source_counts, target_counts, target_to_source,
                                                 nearest ? lattice::Interpolation::nearest : lattice::Interpolation::trilinear, lattice::Outside::fill, fill);
  if (leveled)   // at or above the level: 1, else 0 (a mask)
    for (double& x : values) x = x >= level ? 1.0 : 0.0;
  const auto cells = static_cast<std::int64_t>(values.size());
  out["field/values"] = ops::OperationArray::of(std::move(values), {cells});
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
    bindOne("L-DR01", "restrictToGeodesicPath", restrictToPath);
    bindOne("L-M21", "logMapChart", logMapAbout);
    bindOne("L-M23", "carryByTransition", carryByTransition);
  });
}

}  // namespace nxr::geometry
