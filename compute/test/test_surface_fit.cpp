// nxr::geometry::surface_fit: the generative fit on a synthetic phantom (a bumpy closed white surface inside a bumpy pial, one topology) whose volume is the model's own
// image (the indicator spectra through the point spread, a Legendre bias, three levels), in a rotated and translated lattice frame. From a start displaced along the
// normals by a smooth field (0.3 mm rms), the fit brings both surfaces back to the truth (mean distance under a tenth of the start's) and recovers the levels; the
// regrowth offsets along the normals; refusals. It prints the time and the step of each iteration.
#include "check.h"
#include "nxr/geometry/lattice_spectrum.h"
#include "nxr/geometry/nonuniform_fourier.h"
#include "nxr/geometry/surface_fit.h"
#include "nxr/geometry/surface_measures.h"

#include <algorithm>
#include <cmath>
#include <map>
#include <stdexcept>
#include <utility>

namespace ls = nxr::geometry::lattice_spectrum;
namespace nu = nxr::geometry::nonuniform_fourier;
namespace sf = nxr::geometry::surface_fit;
namespace sm = nxr::geometry::surface_measures;
using cd = std::complex<double>;

namespace {
constexpr double kPi = 3.14159265358979323846;

void icosphere(int level, std::vector<double>& V, std::vector<std::int32_t>& F) {
  const double t = (1 + std::sqrt(5.0)) / 2;
  V = {-1, t, 0, 1, t, 0, -1, -t, 0, 1, -t, 0, 0, -1, t, 0, 1, t, 0, -1, -t, 0, 1, -t, t, 0, -1, t, 0, 1, -t, 0, -1, -t, 0, 1};
  F = {0, 11, 5, 0, 5, 1, 0, 1, 7, 0, 7, 10, 0, 10, 11, 1, 5, 9, 5, 11, 4, 11, 10, 2, 10, 7, 6, 7, 1, 8,
       3, 9, 4, 3, 4, 2, 3, 2, 6, 3, 6, 8, 3, 8, 9, 4, 9, 5, 2, 4, 11, 6, 2, 10, 8, 6, 7, 9, 8, 1};
  auto normalise = [&](std::size_t v) {
    const double L = std::sqrt(V[3 * v] * V[3 * v] + V[3 * v + 1] * V[3 * v + 1] + V[3 * v + 2] * V[3 * v + 2]);
    for (int x = 0; x < 3; ++x) V[3 * v + static_cast<std::size_t>(x)] /= L;
  };
  for (std::size_t v = 0; v < 12; ++v) normalise(v);
  for (int l = 0; l < level; ++l) {
    std::map<std::pair<int, int>, int> mid;
    auto m = [&](int a, int b) {
      const auto key = std::make_pair(std::min(a, b), std::max(a, b));
      const auto it = mid.find(key);
      if (it != mid.end()) return it->second;
      for (int x = 0; x < 3; ++x) V.push_back(V[3 * static_cast<std::size_t>(a) + static_cast<std::size_t>(x)] + V[3 * static_cast<std::size_t>(b) + static_cast<std::size_t>(x)]);
      normalise(V.size() / 3 - 1);
      return mid[key] = static_cast<int>(V.size() / 3 - 1);
    };
    std::vector<std::int32_t> G;
    for (std::size_t f = 0; f < F.size() / 3; ++f) {
      const int a = F[3 * f], b = F[3 * f + 1], c = F[3 * f + 2];
      const int ab = m(a, b), bc = m(b, c), ca = m(c, a);
      G.insert(G.end(), {a, ab, ca, b, bc, ab, c, ca, bc, ab, bc, ca});
    }
    F = G;
  }
}

std::vector<double> bumpy(const std::vector<double>& U, double radius, double amplitude, const double centre[3]) {
  std::vector<double> out(U.size());
  for (std::size_t v = 0; v < U.size() / 3; ++v) {
    const double x = U[3 * v], y = U[3 * v + 1], z = U[3 * v + 2];
    const double r = radius * (1 + amplitude * (x * y + 0.5 * z * z - 0.3 * x));
    for (int a = 0; a < 3; ++a) out[3 * v + static_cast<std::size_t>(a)] = centre[a] + r * U[3 * v + static_cast<std::size_t>(a)];
  }
  return out;
}

// the model's image of the phantom on a lattice of `counts` in the frame of voxel_to_length (rotation R times spacing 1, translation t): the forward model written with
// the transforms directly (an independent assembly of the same model)
std::vector<double> model_image(const ls::Counts& counts, const std::array<double, 16>& m, const std::vector<double>& white, const std::vector<double>& pial,
                                const std::vector<std::int32_t>& F, double sigma, const double levels[3], const double bias[4]) {
  // the surfaces in the frame: y_a = e_a . (p - t)
  auto frame = [&](const std::vector<double>& p) {
    std::vector<double> y(p.size());
    for (std::size_t v = 0; v < p.size() / 3; ++v)
      for (std::size_t a = 0; a < 3; ++a) {
        double s = 0;
        for (std::size_t r = 0; r < 3; ++r) s += m[4 * r + a] * (p[3 * v + r] - m[4 * r + 3]);
        y[3 * v + a] = s;
      }
    return y;
  };
  nu::Plan plan;
  plan.counts = counts;
  plan.spacing = {1, 1, 1};
  plan.origin = {0, 0, 0};
  const ls::Spacing step{1, 1, 1};
  auto image = [&](const std::vector<double>& V) {
    std::vector<double> points, weights;
    double vol = 0;
    const double bary[3][3] = {{2. / 3, 1. / 6, 1. / 6}, {1. / 6, 2. / 3, 1. / 6}, {1. / 6, 1. / 6, 2. / 3}};
    for (int r = 0; r < 3; ++r)
      for (std::size_t f = 0; f < F.size() / 3; ++f) {
        const double* a = &V[3 * static_cast<std::size_t>(F[3 * f])];
        const double* b = &V[3 * static_cast<std::size_t>(F[3 * f + 1])];
        const double* c = &V[3 * static_cast<std::size_t>(F[3 * f + 2])];
        const double u[3] = {b[0] - a[0], b[1] - a[1], b[2] - a[2]}, w[3] = {c[0] - a[0], c[1] - a[1], c[2] - a[2]};
        const double an[3] = {0.5 * (u[1] * w[2] - u[2] * w[1]), 0.5 * (u[2] * w[0] - u[0] * w[2]), 0.5 * (u[0] * w[1] - u[1] * w[0])};
        for (int x = 0; x < 3; ++x) points.push_back(bary[r][0] * a[x] + bary[r][1] * b[x] + bary[r][2] * c[x]);
        for (int x = 0; x < 3; ++x) weights.push_back(an[x] / 3);
        if (r == 0) vol += (a[0] * (b[1] * c[2] - b[2] * c[1]) + a[1] * (b[2] * c[0] - b[0] * c[2]) + a[2] * (b[0] * c[1] - b[1] * c[0])) / 6;
      }
    const auto J = nu::spectrum(plan, points, weights, 3);
    std::vector<cd> chi(J[0].size(), cd(0, 0));
    ls::GainFactor heat;
    heat.kind = "shape";
    heat.member.shape = "heat";
    heat.member.parameters = {{"t", sigma * sigma / 2}};
    for (int a = 0; a < 3; ++a) {
      ls::GainFactor riesz, power;
      riesz.kind = "riesz";
      riesz.axis = a;
      power.kind = "power";
      power.exponent = -1;
      const auto part = ls::applyGain(J[static_cast<std::size_t>(a)], counts, step, {riesz, power, heat});
      for (std::size_t b = 0; b < chi.size(); ++b) chi[b] += part[b] / (2 * kPi);
    }
    chi[0] = vol;
    return ls::inverse(chi, counts);
  };
  const auto XP = image(frame(pial)), XW = image(frame(white));
  std::vector<double> out(XP.size());
  for (std::int64_t i = 0; i < counts[0]; ++i)
    for (std::int64_t j = 0; j < counts[1]; ++j)
      for (std::int64_t k = 0; k < counts[2]; ++k) {
        const auto at = static_cast<std::size_t>((i * counts[1] + j) * counts[2] + k);
        const double u = -1 + 2.0 * static_cast<double>(i) / static_cast<double>(counts[0] - 1);
        const double v = -1 + 2.0 * static_cast<double>(j) / static_cast<double>(counts[1] - 1);
        const double w = -1 + 2.0 * static_cast<double>(k) / static_cast<double>(counts[2] - 1);
        const double B = bias[0] + bias[1] * u + bias[2] * v + bias[3] * w;
        out[at] = B * (levels[0] + levels[1] * XP[at] + levels[2] * XW[at]);
      }
  return out;
}

double mean_distance(const std::vector<double>& truth, const std::vector<std::int32_t>& F, const std::vector<double>& query) {
  const auto c = sm::closestPoints(truth, F, query);
  double s = 0;
  for (const double d : c.distance) s += d;
  return s / static_cast<double>(c.distance.size());
}

void the_fit_recovers_the_phantom() {
  std::vector<double> U;
  std::vector<std::int32_t> F;
  icosphere(3, U, F);
  // the lattice: 40^3 points of 1 mm, rotated about z by 30 degrees and translated; the phantom's centre inside it
  const double c30 = std::cos(kPi / 6), s30 = std::sin(kPi / 6);
  const std::array<double, 16> m{c30, -s30, 0, 5.0, s30, c30, 0, -7.0, 0, 0, 1, 3.0, 0, 0, 0, 1};
  const ls::Counts counts{40, 40, 40};
  // the centre at the lattice's point (19.3, 20.6, 19.8)
  const double y0[3] = {19.3, 20.6, 19.8};
  double centre[3];
  for (int r = 0; r < 3; ++r) centre[r] = m[static_cast<std::size_t>(4 * r + 3)] + m[static_cast<std::size_t>(4 * r)] * y0[0] + m[static_cast<std::size_t>(4 * r + 1)] * y0[1] + m[static_cast<std::size_t>(4 * r + 2)] * y0[2];
  const auto white = bumpy(U, 6.0, 0.08, centre), pial = bumpy(U, 8.5, 0.08, centre);
  const double levels[3] = {0.20, 0.42, 0.38}, bias[4] = {1.0, 0.05, -0.03, 0.02};
  sf::Volume volume;
  volume.counts = counts;
  volume.voxel_to_length = m;
  volume.values = model_image(counts, m, white, pial, F, 0.5, levels, bias);

  // the start: each surface moved along its normals by a smooth field of rms about 0.3 mm
  auto displaced = [&](const std::vector<double>& V, double phase) {
    std::vector<double> n, area;
    sf::normalsAndAreas(V, F, n, area);
    std::vector<double> out(V);
    for (std::size_t v = 0; v < V.size() / 3; ++v) {
      const double d = 0.42 * std::sin(1.3 * U[3 * v] + 0.7 * U[3 * v + 1] + phase) * std::cos(0.9 * U[3 * v + 2] - phase);
      for (int x = 0; x < 3; ++x) out[3 * v + static_cast<std::size_t>(x)] += d * n[3 * v + static_cast<std::size_t>(x)];
    }
    return out;
  };
  sf::Pair start{displaced(white, 0.3), displaced(pial, 1.1), F};
  const double start_white = mean_distance(white, F, start.white), start_pial = mean_distance(pial, F, start.pial);

  sf::Options o;
  o.iterations = 30;
  o.smoothing_times = {4, 2, 1};
  o.huber = 0;
  o.tangential = 0.1;
  o.energy_tolerance = 0;   // off: every iteration runs (the cap is the rule)
  const auto r = sf::fit(volume, {start}, {}, o);
  for (const auto& it : r.log)
    std::printf("  iteration %2d: E %.6g tau %g %s step white %.4f pial %.4f, %.2f s\n", it.index, it.energy, it.smoothing_time, it.rejected ? "rejected" : "", it.mean_step_white,
                it.mean_step_pial, it.seconds);
  const double end_white = mean_distance(white, F, r.pairs[0].white), end_pial = mean_distance(pial, F, r.pairs[0].pial);
  std::printf("  mean distance to the truth: white %.4f -> %.4f mm, pial %.4f -> %.4f mm; levels %.4f %.4f %.4f (x normalisation %.4f); crop %lld %lld %lld\n", start_white, end_white,
              start_pial, end_pial, r.levels[0] * r.normalisation, r.levels[1] * r.normalisation, r.levels[2] * r.normalisation, r.normalisation,
              static_cast<long long>(r.crop_counts[0]), static_cast<long long>(r.crop_counts[1]), static_cast<long long>(r.crop_counts[2]));
  CHECK(start_white > 0.1 && start_pial > 0.1);
  CHECK(end_white < 0.1 * start_white);
  CHECK(end_pial < 0.1 * start_pial);
  for (int a = 0; a < 3; ++a) CHECK(std::abs(r.levels[static_cast<std::size_t>(a)] * r.normalisation - levels[a]) < 0.02);
  CHECK(r.crop_counts[0] % 8 == 0 && r.crop_counts[1] % 8 == 0 && r.crop_counts[2] % 8 == 0);
  CHECK(r.log.size() == 30 && !r.converged);

  // THE STOPPING RULE: a stage whose energy changed by less than the tolerance ends and the next starts, the last stage ends the fit. With a tolerance of 1 (every change
  // is below it) each of the 3 stages ends at its second iteration (the first has nothing to compare with): 6 iterations, converged; the surfaces still move toward the truth
  sf::Options settled = o;
  settled.energy_tolerance = 1.0;
  const auto q = sf::fit(volume, {start}, {}, settled);
  CHECK(q.converged && q.log.size() == 6);
  CHECK(q.log.size() >= 3 && q.log[0].smoothing_time == 4 && q.log[2].smoothing_time == 2 && q.log[4].smoothing_time == 1);
  CHECK(mean_distance(white, F, q.pairs[0].white) < start_white);
}

void regrowth_and_refusals() {
  std::vector<double> U;
  std::vector<std::int32_t> F;
  icosphere(2, U, F);
  const auto grown = sf::offsetAlongNormals(U, F, 2.0);
  double worst = 0;
  for (std::size_t v = 0; v < U.size() / 3; ++v) {
    const double r = std::sqrt(grown[3 * v] * grown[3 * v] + grown[3 * v + 1] * grown[3 * v + 1] + grown[3 * v + 2] * grown[3 * v + 2]);
    worst = std::max(worst, std::abs(r - 3.0));
  }
  CHECK(worst < 1e-2);   // a unit sphere's area-weighted normals are radial to within the faces' tilt

  // facing-bank gaps: two spheres of radius 5 in one surface, 0.8 apart along the direction of vertex 0; alone, a sphere faces nothing
  {
    const std::size_t nv = U.size() / 3;
    std::vector<double> two(2 * U.size());
    std::vector<std::int32_t> two_faces(F);
    const double u0[3] = {U[0], U[1], U[2]};
    for (std::size_t v = 0; v < nv; ++v)
      for (int x = 0; x < 3; ++x) {
        two[3 * v + static_cast<std::size_t>(x)] = 5 * U[3 * v + static_cast<std::size_t>(x)];
        two[3 * (nv + v) + static_cast<std::size_t>(x)] = 10.8 * u0[x] + 5 * U[3 * v + static_cast<std::size_t>(x)];
      }
    for (const auto f : F) two_faces.push_back(f + static_cast<std::int32_t>(nv));
    std::vector<double> n, area;
    sf::normalsAndAreas(two, two_faces, n, area);
    const auto gaps = sm::facingGaps(two, two_faces, n);
    std::printf("  facing gap at vertex 0: %.6f mm\n", gaps.distance[0]);
    CHECK(std::abs(gaps.distance[0] - 0.8) < 1e-9);
    double nearest = 1e9;
    std::size_t facing = 0;
    for (std::size_t v = 0; v < 2 * nv; ++v) {
      nearest = std::min(nearest, gaps.distance[v]);
      facing += std::isfinite(gaps.distance[v]) ? 1 : 0;
    }
    CHECK(std::abs(nearest - 0.8) < 1e-9);
    CHECK(facing > 2 && facing < nv);
    std::vector<double> one(two.begin(), two.begin() + static_cast<std::ptrdiff_t>(3 * nv)), n1;
    sf::normalsAndAreas(one, F, n1, area);
    const auto alone = sm::facingGaps(one, F, n1);
    for (const double d : alone.distance) CHECK(std::isinf(d));
  }

  sf::Volume volume;
  volume.counts = {8, 8, 8};
  volume.voxel_to_length = {1, 0.5, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1};   // axes not orthogonal
  volume.values.assign(512, 1.0);
  bool refused = false;
  try { sf::fit(volume, {{U, U, F}}, {}, {}); } catch (const std::invalid_argument&) { refused = true; }
  CHECK(refused);
  volume.voxel_to_length = {1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1};
  sf::Options o;
  o.quadrature = 2;
  refused = false;
  try { sf::fit(volume, {{U, U, F}}, {}, o); } catch (const std::invalid_argument&) { refused = true; }
  CHECK(refused);
  refused = false;
  try { sf::fit(volume, {{U, U, F}}, std::vector<double>(7, 1.0), {}); } catch (const std::invalid_argument&) { refused = true; }
  CHECK(refused);
}
}  // namespace

// THE MASK: the weights counted by `weighted_voxels` (no iteration is run). A sphere's interior grown by a margin is the sphere of the radius plus the margin: the count
// matches the sphere's volume within a few percent for two margins (the voxels of a shell beyond the margin are out); the given weights grown by a margin are the voxels
// within it of the region, counted directly; and the intensity quantile measured inside the weights is that of the region's values, not of the whole crop
void the_mask_follows_the_pial_and_the_given_weights() {
  std::vector<double> U;
  std::vector<std::int32_t> F;
  icosphere(3, U, F);
  const double radius = 8.0;
  const ls::Counts counts{48, 48, 48};
  const std::array<double, 16> m{1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1};   // 1 mm, the lattice's own frame
  std::vector<double> pial(U), white(U);
  for (std::size_t v = 0; v < U.size() / 3; ++v)
    for (int x = 0; x < 3; ++x) {
      pial[3 * v + static_cast<std::size_t>(x)] = 24.3 + radius * U[3 * v + static_cast<std::size_t>(x)];
      white[3 * v + static_cast<std::size_t>(x)] = 24.3 + 0.6 * radius * U[3 * v + static_cast<std::size_t>(x)];
    }
  sf::Volume volume;
  volume.counts = counts;
  volume.voxel_to_length = m;
  volume.values.assign(static_cast<std::size_t>(counts[0] * counts[1] * counts[2]), 1.0);
  sf::Options o;
  o.iterations = 0;
  o.mask_from_pial = true;
  const sf::Pair pair{white, pial, F};
  const double pi = 3.14159265358979323846;
  for (const double margin : {0.0, 3.0}) {
    o.pial_mask_margin = margin;
    const auto r = sf::fit(volume, {pair}, {}, o);
    const double expected = 4.0 / 3.0 * pi * std::pow(radius + margin, 3);
    std::printf("  the pial's interior grown by %.1f mm: %lld voxels, the sphere of radius %.1f has %.0f\n", margin, static_cast<long long>(r.weighted_voxels), radius + margin, expected);
    CHECK(std::abs(static_cast<double>(r.weighted_voxels) - expected) < 0.04 * expected);   // the icosphere's faces cut a little off the sphere
  }
  // the given weights: a box of voxels 20..27 (every axis), grown by 2 mm; the voxels within 2 mm of the box, counted directly
  std::vector<double> box(volume.values.size(), 0.0);
  const std::int64_t lo = 20, hi = 27;
  for (std::int64_t i = lo; i <= hi; ++i)
    for (std::int64_t j = lo; j <= hi; ++j)
      for (std::int64_t k = lo; k <= hi; ++k) box[static_cast<std::size_t>((i * counts[1] + j) * counts[2] + k)] = 1.0;
  sf::Options g;
  g.iterations = 0;
  const auto plain = sf::fit(volume, {pair}, box, g);
  CHECK_EQ(plain.weighted_voxels, 8 * 8 * 8);
  g.weights_margin = 2.0;
  const auto grown = sf::fit(volume, {pair}, box, g);
  std::int64_t direct = 0;
  for (std::int64_t i = 0; i < counts[0]; ++i)
    for (std::int64_t j = 0; j < counts[1]; ++j)
      for (std::int64_t k = 0; k < counts[2]; ++k) {
        double d2 = 0;
        for (const std::int64_t c : {i, j, k}) {
          const double d = std::max({0.0, static_cast<double>(lo - c), static_cast<double>(c - hi)});
          d2 += d * d;
        }
        if (d2 <= 4.0 + 1e-9) ++direct;
      }
  CHECK_EQ(grown.weighted_voxels, direct);
  // the statistics inside the weights: an image of 1 inside the box and 10 elsewhere: the quantile of the box alone is 1, of the whole crop 10
  std::vector<double> two(volume.values.size(), 10.0);
  for (std::size_t j = 0; j < two.size(); ++j)
    if (box[j] > 0) two[j] = 1.0;
  volume.values = two;
  sf::Options t;
  t.iterations = 0;
  t.intensity_quantile = 0.5;
  const auto whole = sf::fit(volume, {pair}, box, t);
  t.statistics_in_weights = true;
  const auto inside = sf::fit(volume, {pair}, box, t);
  CHECK(whole.normalisation == 10.0 && inside.normalisation == 1.0);
}

int main() {
  the_fit_recovers_the_phantom();
  regrowth_and_refusals();
  the_mask_follows_the_pial_and_the_given_weights();
  return nxrtest::finish("test_surface_fit");
}
