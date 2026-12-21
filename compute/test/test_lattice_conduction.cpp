// THE VOLUME CONDUCTOR ON A LATTICE (nxr/exterior_calculus/lattice_conduction.h) and THE FILL OF A CLOSED SURFACE (nxr/geometry/lattice_fill.h), against
// what the maths requires (synthetic only):
//   1. the fill of a sphere (an icosahedral subdivision) holds the mesh's own enclosed volume;
//   2. d1 d0 = 0 (the complex), and d0^T is the adjoint of d0;
//   3. a dipole in a conducting ball: the solve converges and the total current J_p + J_v is conserved on the conductor (d0^T J = 0);
//   4. the Biot-Savart convolution of the primary current alone gives B0 = mu_0 Q x d / (4 pi |d|^3) away from the dipole (the free-space Green's function).
#include <cmath>
#include <cstdio>
#include <map>
#include <random>

#include "check.h"
#include "nxr/exterior_calculus/lattice_conduction.h"
#include "nxr/geometry/lattice_fill.h"

namespace lc = nxr::geometry::lattice_conduction;
namespace lf = nxr::geometry::lattice_fill;

namespace {
// an icosahedral subdivision of the sphere of `radius` about `centre`: positions [V x 3], faces [F x 3] (outward)
void icosphere(int subdivisions, double radius, const lc::Triple& centre, std::vector<double>& positions, std::vector<std::int64_t>& faces) {
  const double t = (1 + std::sqrt(5.0)) / 2;
  std::vector<std::array<double, 3>> v = {{-1, t, 0}, {1, t, 0}, {-1, -t, 0}, {1, -t, 0}, {0, -1, t}, {0, 1, t},
                                          {0, -1, -t}, {0, 1, -t}, {t, 0, -1}, {t, 0, 1}, {-t, 0, -1}, {-t, 0, 1}};
  std::vector<std::array<std::int64_t, 3>> f = {{0, 11, 5}, {0, 5, 1}, {0, 1, 7}, {0, 7, 10}, {0, 10, 11}, {1, 5, 9}, {5, 11, 4}, {11, 10, 2}, {10, 7, 6}, {7, 1, 8},
                                                {3, 9, 4}, {3, 4, 2}, {3, 2, 6}, {3, 6, 8}, {3, 8, 9}, {4, 9, 5}, {2, 4, 11}, {6, 2, 10}, {8, 6, 7}, {9, 8, 1}};
  for (auto& p : v) {
    const double n = std::sqrt(p[0] * p[0] + p[1] * p[1] + p[2] * p[2]);
    for (auto& x : p) x /= n;
  }
  for (int s = 0; s < subdivisions; ++s) {
    std::map<std::pair<std::int64_t, std::int64_t>, std::int64_t> mid;
    const auto middle = [&](std::int64_t a, std::int64_t b) {
      const auto key = std::make_pair(std::min(a, b), std::max(a, b));
      const auto it = mid.find(key);
      if (it != mid.end()) return it->second;
      std::array<double, 3> m{};
      for (int c = 0; c < 3; ++c) m[c] = v[a][c] + v[b][c];
      const double n = std::sqrt(m[0] * m[0] + m[1] * m[1] + m[2] * m[2]);
      for (auto& x : m) x /= n;
      v.push_back(m);
      return mid[key] = static_cast<std::int64_t>(v.size() - 1);
    };
    std::vector<std::array<std::int64_t, 3>> g;
    for (const auto& tri : f) {
      const std::int64_t a = middle(tri[0], tri[1]), b = middle(tri[1], tri[2]), c = middle(tri[2], tri[0]);
      g.insert(g.end(), {{tri[0], a, c}, {tri[1], b, a}, {tri[2], c, b}, {a, b, c}});
    }
    f = g;
  }
  positions.clear();
  faces.clear();
  for (const auto& p : v)
    for (int c = 0; c < 3; ++c) positions.push_back(centre[c] + radius * p[c]);
  for (const auto& tri : f)
    for (const auto x : tri) faces.push_back(x);
}
double enclosedVolume(const std::vector<double>& p, const std::vector<std::int64_t>& f) {
  double v = 0;
  for (std::size_t k = 0; k < f.size(); k += 3) {
    const double* a = &p[3 * f[k]];
    const double* b = &p[3 * f[k + 1]];
    const double* c = &p[3 * f[k + 2]];
    v += (a[0] * (b[1] * c[2] - b[2] * c[1]) - a[1] * (b[0] * c[2] - b[2] * c[0]) + a[2] * (b[0] * c[1] - b[1] * c[0])) / 6;
  }
  return std::abs(v);
}
}  // namespace

int main() {
  const lc::Triple centre{1.3, -0.7, 2.1};
  std::vector<double> positions;
  std::vector<std::int64_t> faces;
  icosphere(4, 30, centre, positions, faces);
  lc::Lattice g;
  g.counts = {41, 37, 39};
  g.spacing = {2, 2, 2};
  g.origin = {-40, -35, -36};

  // 1. the fill holds the mesh's volume
  const std::vector<double> inside = lf::insideFractions(g.counts, g.origin, g.spacing, positions, faces, 4);
  CHECK(static_cast<std::int64_t>(inside.size()) == lc::cubes(g));
  double filled = 0;
  for (const double f : inside) filled += f * 8;
  const double mesh = enclosedVolume(positions, faces);
  std::printf("  fill: %.1f mm^3 of a mesh enclosing %.1f mm^3 (%.3f%%)\n", filled, mesh, 100 * std::abs(filled - mesh) / mesh);
  CHECK(std::abs(filled - mesh) / mesh < 2e-3);

  // 2. the complex: d1 d0 = 0, and <d0 x, y> = <x, d0^T y>
  std::mt19937 rng(7);
  std::normal_distribution<double> nd;
  std::vector<double> x(static_cast<std::size_t>(lc::points(g))), y(static_cast<std::size_t>(lc::edges(g)));
  for (auto& v : x) v = nd(rng);
  for (auto& v : y) v = nd(rng);
  const auto dx = lc::d0(g, x);
  double worst = 0;
  for (const double v : lc::d1(g, dx)) worst = std::max(worst, std::abs(v));
  CHECK(worst < 1e-12);
  double left = 0, right = 0;
  const auto dty = lc::coboundary0(g, y);
  for (std::size_t e = 0; e < y.size(); ++e) left += dx[e] * y[e];
  for (std::size_t p = 0; p < x.size(); ++p) right += x[p] * dty[p];
  CHECK(std::abs(left - right) < 1e-9 * std::abs(left));

  // 3. a dipole in a conducting ball (0.33 S/m inside, air outside): convergence and conservation
  const std::vector<double> sigma = lc::insideToConductivity(inside, 1, {0.33, 0.0}, lc::Mixing::Arithmetic);
  const std::vector<double> star = lc::edgeStar(g, sigma);
  const lc::Triple at{centre[0] + 7, centre[1] - 3, centre[2] + 5}, moment{2e-9, -1e-9, 3e-9};
  const auto primary = lc::dipoleCurrent(g, at, moment);
  const auto rhs = lc::coboundary0(g, primary);
  const auto solved = lc::solveConduction(g, star, rhs, 1e-10, 5000);
  std::printf("  solve: %d iterations, relative residual %.2e, %lld conductor points\n", solved.iterations, solved.relativeResidual, static_cast<long long>(solved.conductorPoints));
  CHECK(solved.relativeResidual < 1e-10);
  auto field = lc::d0(g, solved.potential);
  std::vector<double> total(primary);
  for (std::size_t e = 0; e < field.size(); ++e) total[e] += star[e] * -field[e];
  const auto leak = lc::coboundary0(g, total);
  double leakMax = 0, sourceMax = 0;
  for (std::size_t p = 0; p < leak.size(); ++p) {
    sourceMax = std::max(sourceMax, std::abs(rhs[p]));
    leakMax = std::max(leakMax, std::abs(leak[p]));
  }
  std::printf("  conservation: max |d0^T J| %.2e against max |d0^T J_p| %.2e\n", leakMax, sourceMax);
  CHECK(leakMax < 1e-8 * sourceMax);
  // conduct gives every form of that solve in one call: the same primary current, source density, potential and total current, the total conserved, J = J_p + star E
  const lc::Conduction whole = lc::conduct(g, star, at, moment, 1e-10, 5000);
  CHECK(whole.primary == primary && whole.sourceDensity == rhs && whole.potential == solved.potential && whole.iterations == solved.iterations);
  for (std::size_t e = 0; e < total.size(); ++e) CHECK(std::abs(whole.current[e] - total[e]) <= 1e-12 * (std::abs(total[e]) + 1e-30));   // the same sum (a fused multiply-add may differ in the last bit)
  for (std::size_t e = 0; e < field.size(); ++e) CHECK(whole.electric[e] == -field[e] && whole.current[e] == whole.primary[e] + whole.volumeCurrent[e]);
  CHECK(whole.relativeResidual < 1e-10 && whole.conductorPoints == solved.conductorPoints);

  // 4. Biot-Savart of the primary current alone: B0 at points 16 and 24 mm from the dipole, inside the lattice
  const double mu0 = 1.2566370614359173e-6;
  const auto potential = lc::freeSpacePotential(g, primary, mu0);
  const auto flux = lc::d1(g, potential);
  std::vector<double> at_points;
  const double dirs[6][3] = {{1, 0, 0}, {0, 1, 0}, {0, 0, 1}, {0.6, -0.48, 0.64}, {-0.7, 0.1, 0.7}, {0.2, -0.9, -0.38}};
  for (const auto& d : dirs) {
    const double n = std::sqrt(d[0] * d[0] + d[1] * d[1] + d[2] * d[2]);
    for (const double r : {16.0, 24.0})
      for (int c = 0; c < 3; ++c) at_points.push_back(at[c] + r * d[c] / n);
  }
  const auto b = lc::readAtPoints(g, flux, lc::Measure::Face, at_points);
  double err = 0, peak = 0;
  for (std::size_t p = 0; p < at_points.size() / 3; ++p) {
    double d[3];
    for (int c = 0; c < 3; ++c) d[c] = (at_points[3 * p + c] - at[c]) * 1e-3;
    const double dn = std::sqrt(d[0] * d[0] + d[1] * d[1] + d[2] * d[2]);
    const double q[3] = {moment[0], moment[1], moment[2]};
    const double want[3] = {q[1] * d[2] - q[2] * d[1], q[2] * d[0] - q[0] * d[2], q[0] * d[1] - q[1] * d[0]};
    for (int c = 0; c < 3; ++c) {
      const double w = 1e-7 * want[c] / (dn * dn * dn);
      err = std::max(err, std::abs(b[3 * p + c] - w));
      peak = std::max(peak, std::abs(w));
    }
  }
  std::printf("  Biot-Savart of the primary current: worst error %.3f%% of the largest component\n", 100 * err / peak);
  CHECK(err / peak < 0.03);

  // 5. the lattice's own share of some elements (latticeShareOfElements, the near-field correction's subtrahend) is the same linear map as deposit, convolution,
  // d1 and read: for elements listed at every point it equals the transform's result (on an anisotropic lattice, elements and points anywhere off the nodes)
  {
    lc::Lattice small;
    small.counts = {18, 16, 20};
    small.spacing = {2, 2.5, 1.5};
    small.origin = {-17, -19, -14};
    std::mt19937 rng(7);
    std::uniform_real_distribution<double> unit(-1, 1);
    std::vector<double> moments, centres, points;
    for (int e = 0; e < 25; ++e)
      for (int c = 0; c < 3; ++c) {
        moments.push_back(1e-9 * unit(rng));
        centres.push_back(1e-3 * 9 * unit(rng));
      }
    for (int q = 0; q < 12; ++q)
      for (int c = 0; c < 3; ++c) points.push_back(10 * unit(rng));
    const auto read = lc::readAtPoints(small, lc::d1(small, lc::freeSpacePotential(small, lc::depositElements(small, moments, centres), mu0)), lc::Measure::Face, points);
    std::vector<std::int64_t> start{0};
    std::vector<std::int32_t> items;
    for (int q = 0; q < 12; ++q) {
      for (int e = 0; e < 25; ++e) items.push_back(e);
      start.push_back(static_cast<std::int64_t>(items.size()));
    }
    const auto share = lc::latticeShareOfElements(small, moments, centres, points, start, items, mu0);
    double worst = 0, largest = 0;
    for (std::size_t k = 0; k < read.size(); ++k) {
      worst = std::max(worst, std::abs(share[k] - read[k]));
      largest = std::max(largest, std::abs(read[k]));
    }
    std::printf("  the lattice's share of listed elements against the transform: %.2e of the largest component\n", worst / largest);
    CHECK(worst < 1e-12 * largest);
  }
  // 6. streamlines of a uniform flux along axis 0 are straight lines along x, from border to border (one tracer: volume_field_lines::trace); a seed with no flux has no line
  {
    lc::Lattice box;
    box.counts = {11, 7, 7};
    box.spacing = {1, 1, 1};
    box.origin = {0, 0, 0};
    std::vector<double> flux(static_cast<std::size_t>(lc::edges(box)), 0.0);
    for (std::int64_t e = 0; e < 10 * 7 * 7; ++e) flux[static_cast<std::size_t>(e)] = 1.0;   // the edges along axis 0 come first
    const std::vector<double> seeds{5.3, 2.2, 3.1};
    const lc::Streamlines lines = lc::streamlines(box, flux, lc::Measure::Edge, seeds, 0.5, 100, 1e-4);
    CHECK(!lines.line.empty());
    double lowest = 1e9, highest = -1e9, drift = 0;
    for (std::size_t k = 0; k < lines.line.size(); ++k) {
      CHECK_EQ(lines.line[k], 0);
      lowest = std::min(lowest, lines.positions[3 * k]);
      highest = std::max(highest, lines.positions[3 * k]);
      drift = std::max(drift, std::abs(lines.positions[3 * k + 1] - 2.2) + std::abs(lines.positions[3 * k + 2] - 3.1));
    }
    CHECK(lowest <= 0.5 && highest >= 9.5 && drift < 1e-9);
    const lc::Streamlines none = lc::streamlines(box, std::vector<double>(flux.size(), 0.0), lc::Measure::Edge, seeds, 0.5, 100, 1e-4);
    CHECK(none.line.empty());
  }
  return nxrtest::finish("test_lattice_conduction");
}
