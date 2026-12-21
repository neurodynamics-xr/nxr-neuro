// THE VOLUME CONDUCTOR ON A TETRAHEDRAL MESH, as compute functions on arrays (nxr/exterior_calculus/volume_conduction.h: conduct; volume_magnetic.h: MagneticField;
// volume_complex.h: tetrahedralCalculus, compressedRows), against what the maths requires (synthetic only):
//   1. the calculus of one tetrahedron: counts 4, 6, 4, 1; d1 d0 = 0 and d2 d1 = 0; the first metric's total is the tetrahedron's volume (barycentric stars and Whitney
//      mass of 0-forms); the CSR arrays of d0 hold -1 and 1 on each row; an unknown metric is refused;
//   2. conduct on a block of 3 x 3 x 3 cubes (six tetrahedra each), by each source model: the partial-integration source has no net charge, the solve converged, the current is the
//      cellCurrents of the potential, and the subtraction also gives its correction;
//   3. MagneticField: the direct sum is cellCurrentField, the primary dipole adds mu_0 Q x d / (4 pi |d|^3) exactly, the grid agrees with the direct sum far from the
//      elements, a point outside the grid is undefined, and the component along a direction is v . d / |d|.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <stdexcept>
#include <vector>

#include "check.h"
#include "nxr/exterior_calculus/volume_complex.h"
#include "nxr/exterior_calculus/volume_conduction.h"
#include "nxr/exterior_calculus/volume_magnetic.h"

namespace vc = nxr::geometry::volume;
namespace vcd = nxr::geometry::volume_conduction;

namespace {

constexpr double kPi = 3.14159265358979323846;

template <class F>
bool refused(F f) {
  try {
    f();
  } catch (const std::invalid_argument&) {
    return true;
  }
  return false;
}

// a block of n x n x n cubes of `side` mm, each cut into six tetrahedra along a diagonal (Kuhn's triangulation)
struct Block {
  std::vector<double> positions;
  std::vector<std::int32_t> tetrahedra;
};
Block block(int n, double side) {
  Block b;
  const int m = n + 1;
  const auto vertex = [&](int i, int j, int k) { return static_cast<std::int32_t>((i * m + j) * m + k); };
  for (int i = 0; i < m; ++i)
    for (int j = 0; j < m; ++j)
      for (int k = 0; k < m; ++k) b.positions.insert(b.positions.end(), {i * side, j * side, k * side});
  const int paths[6][3] = {{0, 1, 2}, {0, 2, 1}, {1, 0, 2}, {1, 2, 0}, {2, 0, 1}, {2, 1, 0}};
  for (int i = 0; i < n; ++i)
    for (int j = 0; j < n; ++j)
      for (int k = 0; k < n; ++k)
        for (const auto& path : paths) {
          int at[3] = {i, j, k};
          std::int32_t tet[4];
          tet[0] = vertex(at[0], at[1], at[2]);
          for (int step = 0; step < 3; ++step) {
            ++at[path[step]];
            tet[step + 1] = vertex(at[0], at[1], at[2]);
          }
          b.tetrahedra.insert(b.tetrahedra.end(), tet, tet + 4);
        }
  return b;
}

double total(const vc::Sparse& m) {
  double s = 0;
  for (int k = 0; k < m.outerSize(); ++k)
    for (vc::Sparse::InnerIterator it(m, k); it; ++it) s += it.value();
  return s;
}

void the_calculus_of_one_tetrahedron() {
  vc::Positions p(4, 3);
  p << 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 1;
  const std::vector<std::int32_t> tet{0, 1, 2, 3};
  for (const char* metric : {"barycentric", "whitney"}) {
    const vc::TetrahedralCalculus c = vc::tetrahedralCalculus(p, tet, metric);
    CHECK_EQ(c.complex.count(0), std::int64_t(4));
    CHECK_EQ(c.complex.count(1), std::int64_t(6));
    CHECK_EQ(c.complex.count(2), std::int64_t(4));
    CHECK_EQ(c.complex.count(3), std::int64_t(1));
    CHECK_EQ(c.derivatives.size(), std::size_t(3));
    CHECK_EQ(c.metrics.size(), std::size_t(4));
    CHECK(vc::Sparse(c.derivatives[1] * c.derivatives[0]).norm() == 0 && vc::Sparse(c.derivatives[2] * c.derivatives[1]).norm() == 0);
    CHECK(std::abs(total(c.metrics[0]) - 1.0 / 6) < 1e-14);   // the dual volumes (or the Whitney mass of 0-forms) add to the volume
  }
  const vc::CompressedRows rows = vc::compressedRows(vc::tetrahedralCalculus(p, tet, "barycentric").derivatives[0]);
  CHECK_EQ(rows.indptr.size(), std::size_t(7));
  CHECK_EQ(rows.data.size(), std::size_t(12));
  for (std::size_t e = 0; e < 6; ++e) {
    CHECK_EQ(rows.indptr[e + 1] - rows.indptr[e], std::int64_t(2));
    CHECK(rows.data[static_cast<std::size_t>(rows.indptr[e])] + rows.data[static_cast<std::size_t>(rows.indptr[e]) + 1] == 0);
  }
  CHECK(refused([&] { vc::tetrahedralCalculus(p, tet, "voronoi"); }));
}

double charge(const std::vector<double>& v) {
  double s = 0, a = 0;
  for (const double x : v) {
    s += x;
    a += std::abs(x);
  }
  return a > 0 ? std::abs(s) / a : 0;
}

void conduction_by_each_source_model() {
  const Block b = block(3, 10);
  const std::vector<double> sigma(b.tetrahedra.size() / 4, 0.33);
  const vcd::Triple position{14, 16, 15}, moment{2e-9, -1e-9, 3e-9};
  for (const vcd::Source source : {vcd::Source::partial_integration, vcd::Source::saint_venant, vcd::Source::multipolar_venant, vcd::Source::subtraction}) {
    vcd::ConductionOptions options;
    options.source = source;
    options.tolerance = 1e-10;
    options.maxIterations = 5000;
    const vcd::Conduction c = vcd::conduct(b.positions, b.tetrahedra, sigma, position, moment, options);
    std::printf("  %s: %d iterations, relative residual %.2e, net charge share %.1e\n", vcd::sourceName(source), c.iterations, c.relativeResidual, charge(c.sourceDensity));
    CHECK_EQ(c.sourceDensity.size(), b.positions.size() / 3);
    CHECK_EQ(c.potential.size(), b.positions.size() / 3);
    CHECK_EQ(c.current.size(), b.tetrahedra.size() / 4 * 3);
    CHECK(c.relativeResidual < 1e-10);
    if (source == vcd::Source::partial_integration) CHECK(charge(c.sourceDensity) < 1e-12);   // d0^T j: a dipole's partial-integration source has no net charge, exactly
    if (source == vcd::Source::subtraction) {
      CHECK_EQ(c.correction.size(), c.current.size());
    } else {
      CHECK(c.correction.empty());
      CHECK(c.current == vcd::cellCurrents(b.positions, b.tetrahedra, sigma, c.potential));   // the current of the potential, exactly
    }
  }
  CHECK(refused([&] { vcd::conduct(b.positions, b.tetrahedra, sigma, {500, 0, 0}, moment, vcd::ConductionOptions{}); }));   // no tetrahedron holds the dipole
}

void the_magnetic_field_of_a_current() {
  const Block b = block(3, 10);
  const std::size_t m = b.tetrahedra.size() / 4;
  std::vector<double> current(3 * m);
  for (std::size_t t = 0; t < m; ++t) {
    current[3 * t] = 1.0 + 0.01 * static_cast<double>(t % 7);
    current[3 * t + 1] = -0.5;
    current[3 * t + 2] = 0.25 * static_cast<double>(t % 3);
  }
  const double mu0 = 1.2566370614359173e-6;
  const std::vector<double> points{60, 15, 15, -30, 20, 10, 15, 15, 80};
  vcd::MagneticField field(b.positions, b.tetrahedra, current, mu0);
  field.useDirect(5);
  const std::vector<double> direct = field.at(points);
  const std::vector<double> reference = vcd::cellCurrentField(b.positions, b.tetrahedra, current, points, mu0, 5);
  CHECK(direct == reference);
  // the primary dipole's own field, added: mu_0 Q x d / (4 pi |d|^3), d = r - r0 in metres
  const vcd::Triple r0{14, 16, 15}, Q{2e-9, -1e-9, 3e-9};
  vcd::MagneticField with(b.positions, b.tetrahedra, current, mu0);
  with.useDirect(5);
  with.addDipole(r0, Q);
  const std::vector<double> sum = with.at(points);
  double worst = 0;
  for (std::size_t q = 0; q < 3; ++q) {
    const double d[3] = {(points[3 * q] - r0[0]) * 1e-3, (points[3 * q + 1] - r0[1]) * 1e-3, (points[3 * q + 2] - r0[2]) * 1e-3};
    const double n3 = std::pow(d[0] * d[0] + d[1] * d[1] + d[2] * d[2], 1.5);
    const double want[3] = {Q[1] * d[2] - Q[2] * d[1], Q[2] * d[0] - Q[0] * d[2], Q[0] * d[1] - Q[1] * d[0]};
    for (int c = 0; c < 3; ++c) {
      const double expected = mu0 / (4 * kPi) * want[c] / n3;
      worst = std::max(worst, std::abs(sum[3 * q + static_cast<std::size_t>(c)] - direct[3 * q + static_cast<std::size_t>(c)] - expected) / (std::abs(expected) + 1e-30));
    }
  }
  std::printf("  dipole's own field: worst relative difference %.2e\n", worst);
  CHECK(worst < 1e-9);
  // the grid agrees with the direct sum far from the elements, and a point beyond it is undefined
  vcd::MagneticField grid(b.positions, b.tetrahedra, current, mu0);
  grid.useGrid(3, 40, points, 0);
  std::vector<std::uint8_t> defined;
  std::vector<double> far_points = points;
  far_points.insert(far_points.end(), {1000, 1000, 1000});
  const std::vector<double> read = grid.at(far_points, &defined);
  CHECK(defined.size() == 4 && defined[0] && defined[1] && defined[2] && !defined[3]);
  CHECK(read[9] == 0 && read[10] == 0 && read[11] == 0);
  double scale = 0, diff = 0;
  for (std::size_t k = 0; k < 9; ++k) {
    scale = std::max(scale, std::abs(direct[k]));
    diff = std::max(diff, std::abs(read[k] - direct[k]));
  }
  std::printf("  grid against direct: largest difference %.2e of %.2e\n", diff, scale);
  CHECK(diff < 0.05 * scale);
  CHECK(refused([&] { grid.at(far_points); }));
  vcd::MagneticField bare(b.positions, b.tetrahedra, current, mu0);
  CHECK(refused([&] { bare.addUnboundedCurrents(b.positions, b.tetrahedra, std::vector<double>(m, 0.33), 4); }));   // it needs the dipole
  const std::vector<double> along = vcd::componentAlongDirections({1, 2, 3, 4, 0, 0}, {0, 0, 2, -3, 0, 0});
  CHECK(along.size() == 2 && along[0] == 3 && along[1] == -4);
  CHECK(refused([&] { vcd::componentAlongDirections({1, 2, 3}, {0, 0, 0}); }));
}

}  // namespace

int main() {
  the_calculus_of_one_tetrahedron();
  conduction_by_each_source_model();
  the_magnetic_field_of_a_current();
  return nxrtest::finish("volume_conduction");
}
