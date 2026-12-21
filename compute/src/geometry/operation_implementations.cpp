// nxr::geometry — the geometry toolbox's implementations run as steps (nxr/geometry/operation_implementations.h). Each wraps the toolbox's own function
// (cell_domains.h, lattice_spectrum.h) between the arrays its signature declares; nothing here is a second implementation of them.
#include "nxr/geometry/operation_implementations.h"

#include <cmath>
#include <complex>
#include <mutex>
#include <stdexcept>
#include <string>
#include <vector>

#include "nxr/core/operation.h"
#include "nxr/geometry/cell_domains.h"
#include "nxr/geometry/lattice_spectrum.h"
#include "nxr/linear_algebra/expression.h"

namespace nxr::geometry {

namespace {

namespace ops = nxr::operators;
namespace ls = lattice_spectrum;

// L-M27: the cells of the icosahedral subdivision, each vertex placed at the three formulas of its point (x y z) on the unit sphere. Cost: one pass a formula
// over the vertices (Expression evaluates a column at a time).
ops::OperationArrays icosahedralSubdivision(const ops::OperationArrays&, const ops::OperationParameters& parameters) {
  const double subdivisions = ops::numberOf(parameters, "subdivisions");
  if (subdivisions < 0 || subdivisions > domain::kMaxIcosahedralSubdivisions)
    throw std::invalid_argument("icosahedral_subdivision: subdivisions is a whole number from 0 to " + std::to_string(domain::kMaxIcosahedralSubdivisions));
  const auto& formulas = ops::textsOf(parameters, "positions");
  if (formulas.size() != 3) throw std::invalid_argument("icosahedral_subdivision: positions is three formulas (x, y and z), not " + std::to_string(formulas.size()));
  domain::TriangulatedDomain cells = domain::icosahedral_subdivision(static_cast<int>(subdivisions));
  const std::size_t n = static_cast<std::size_t>(cells.n_points()), dimensions = cells.coordinates.size();
  std::vector<std::vector<double>> columns(dimensions, std::vector<double>(n));
  for (std::size_t v = 0; v < n; ++v)
    for (std::size_t c = 0; c < dimensions; ++c) columns[c][v] = cells.points[v * dimensions + c];
  std::vector<double> positions(3 * n), values(n);
  for (std::size_t axis = 0; axis < 3; ++axis) {
    const auto formula = operators::Expression::parse(formulas[axis]);
    std::vector<const double*> read;
    for (const auto& variable : formula.variables()) {
      std::size_t at = 0;
      while (at < dimensions && cells.coordinates[at] != variable) ++at;
      if (at == dimensions) throw std::invalid_argument("icosahedral_subdivision: the formula '" + formulas[axis] + "' reads '" + variable + "'; the domain offers x, y and z");
      read.push_back(columns[at].data());
    }
    formula.evaluate(read, n, values.data());
    for (std::size_t v = 0; v < n; ++v) {
      if (!std::isfinite(values[v])) throw std::invalid_argument("icosahedral_subdivision: the formula '" + formulas[axis] + "' is not finite at vertex " + std::to_string(v));
      positions[3 * v + axis] = values[v];
    }
  }
  const auto vertices = static_cast<std::int64_t>(n), faces = cells.n_faces();
  ops::OperationArrays out;
  out["surface/positions"] = ops::OperationArray::of(std::move(positions), {vertices, 3});
  out["surface/faces"] = ops::OperationArray::of(std::move(cells.faces), {faces, 3});
  return out;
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

void bindOne(const char* id, const char* function, ops::OperationArrays (*call)(const ops::OperationArrays&, const ops::OperationParameters&)) {
  auto callable = std::make_shared<ops::ArrayCallable>();
  callable->call = call;
  ops::bindOperationCallable(id, "C++", function, std::move(callable));
}

}  // namespace

void bindGeometryImplementations() {
  static std::once_flag once;
  std::call_once(once, [] {
    bindOne("L-M27", "icosahedral_subdivision", icosahedralSubdivision);
    bindOne("L-B01", "forward", latticeForward);
    bindOne("L-B01", "inverse", latticeInverse);
  });
}

}  // namespace nxr::geometry
