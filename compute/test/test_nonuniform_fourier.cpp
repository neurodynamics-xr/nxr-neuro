// nxr::geometry::nonuniform_fourier: the spectrum of a closed surface's measure (type 1) and the band-limited read at scattered points (type 2), against the golden
// (golden/surface_fit_golden.txt, golden/gen_surface_fit.py: the same Gaussian gridding in numpy, and the closed-form transform of the polyhedron's interior).
//   the indicator spectrum chi(k) = sum_a riesz_a(k) |k|^-1 J_a(k) / (2 pi) (lattice_spectrum::applyGain, L-F02), chi(0) = the volume: the numpy values to 1e-9 of the
//   peak, the closed form to 1e-4 of the peak (oversampling 2 and 1.5); the model image through the heat gain (the point spread) and a Legendre bias; the adjoint read
//   at the vertices to 1e-9, and the shape derivative c1 a_v read against the golden's central difference of the energy to 2 %; refusals.
#include "check.h"
#include "nxr/geometry/lattice_spectrum.h"
#include "nxr/geometry/nonuniform_fourier.h"

#include <algorithm>
#include <cmath>
#include <fstream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace ls = nxr::geometry::lattice_spectrum;
namespace nu = nxr::geometry::nonuniform_fourier;
using cd = std::complex<double>;

namespace {
constexpr double kPi = 3.14159265358979323846;
constexpr std::int64_t kN = 24;
const ls::Counts kCounts{kN, kN, kN};
const ls::Spacing kStep{1, 1, 1};
const nu::Triple kOrigin{-11.5, -11.5, -11.5};
constexpr double kSigma = 0.5, kC0 = 0.20, kC1 = 0.42, kC2 = 0.38;
const double kBias[10] = {1.0, 0.05, -0.03, 0.02, 0, 0, 0, 0, 0, 0};

struct Golden {
  std::vector<double> white, pial;
  std::vector<int> faces;
  double volume = 0, kappa = 0;
  struct Chi { int i, j, k; cd exact, numpy; };
  struct PlanRows { double oversampling, width; int support; std::vector<Chi> chi; };
  std::vector<PlanRows> plans;
  struct Image { int i, j, k; double pial_image, model; };
  std::vector<Image> images;
  struct Adjoint { int vertex; double read, derivative, finite_difference; };
  std::vector<Adjoint> adjoints;
};

Golden load() {
  std::ifstream in(std::string(NXR_TEST_GOLDEN_DIR) + "/surface_fit_golden.txt");
  CHECK(in.good());
  Golden g;
  std::string line;
  while (std::getline(in, line)) {
    std::istringstream s(line);
    std::string tag;
    s >> tag;
    if (tag == "v") {
      double a[6];
      for (double& x : a) s >> x;
      g.white.insert(g.white.end(), a, a + 3);
      g.pial.insert(g.pial.end(), a + 3, a + 6);
    } else if (tag == "f") {
      int a, b, c;
      s >> a >> b >> c;
      g.faces.insert(g.faces.end(), {a, b, c});
    } else if (tag == "volume") {
      s >> g.volume;
    } else if (tag == "plan") {
      Golden::PlanRows p{};
      s >> p.oversampling >> p.width >> p.support;
      g.plans.push_back(p);
    } else if (tag == "chi") {
      Golden::Chi c{};
      double er, ei, nr, ni;
      s >> c.i >> c.j >> c.k >> er >> ei >> nr >> ni;
      c.exact = cd(er, ei);
      c.numpy = cd(nr, ni);
      g.plans.back().chi.push_back(c);
    } else if (tag == "image") {
      Golden::Image m{};
      s >> m.i >> m.j >> m.k >> m.pial_image >> m.model;
      g.images.push_back(m);
    } else if (tag == "adjoint") {
      Golden::Adjoint a{};
      s >> a.vertex >> a.read >> a.derivative >> a.finite_difference;
      g.adjoints.push_back(a);
    } else if (tag == "kappa") {
      s >> g.kappa;
    }
  }
  return g;
}

nu::Plan plan_of(double oversampling, double width, int support) {
  nu::Plan p;
  p.counts = kCounts;
  p.spacing = {1, 1, 1};
  p.origin = kOrigin;
  p.oversampling = oversampling;
  p.width = width;
  p.support = support;
  return p;
}

// the measure n dA at the three points of the degree-2 triangle rule: points [3F x 3], weights [3F x 3] (the face's area vector / 3)
void measure(const std::vector<double>& V, const std::vector<int>& F, std::vector<double>& points, std::vector<double>& weights) {
  const double bary[3][3] = {{2. / 3, 1. / 6, 1. / 6}, {1. / 6, 2. / 3, 1. / 6}, {1. / 6, 1. / 6, 2. / 3}};
  const std::size_t nf = F.size() / 3;
  points.assign(nf * 9, 0);
  weights.assign(nf * 9, 0);
  for (int r = 0; r < 3; ++r)
    for (std::size_t f = 0; f < nf; ++f) {
      const double* a = &V[3 * F[3 * f]];
      const double* b = &V[3 * F[3 * f + 1]];
      const double* c = &V[3 * F[3 * f + 2]];
      const double u[3] = {b[0] - a[0], b[1] - a[1], b[2] - a[2]}, w[3] = {c[0] - a[0], c[1] - a[1], c[2] - a[2]};
      const double an[3] = {0.5 * (u[1] * w[2] - u[2] * w[1]), 0.5 * (u[2] * w[0] - u[0] * w[2]), 0.5 * (u[0] * w[1] - u[1] * w[0])};
      const std::size_t row = static_cast<std::size_t>(r) * nf + f;
      for (int x = 0; x < 3; ++x) {
        points[3 * row + x] = bary[r][0] * a[x] + bary[r][1] * b[x] + bary[r][2] * c[x];
        weights[3 * row + x] = an[x] / 3.0;
      }
    }
}

double volume_of(const std::vector<double>& V, const std::vector<int>& F) {
  double s = 0;
  for (std::size_t f = 0; f < F.size() / 3; ++f) {
    const double* a = &V[3 * F[3 * f]];
    const double* b = &V[3 * F[3 * f + 1]];
    const double* c = &V[3 * F[3 * f + 2]];
    s += a[0] * (b[1] * c[2] - b[2] * c[1]) + a[1] * (b[2] * c[0] - b[0] * c[2]) + a[2] * (b[0] * c[1] - b[1] * c[0]);
  }
  return s / 6.0;
}

// the indicator's spectrum: the divergence theorem's gains on the measure's spectrum (L-F02 riesz and power), the volume at k = 0
std::vector<cd> indicator(const nu::Plan& plan, const std::vector<double>& V, const std::vector<int>& F) {
  std::vector<double> points, weights;
  measure(V, F, points, weights);
  const auto J = nu::spectrum(plan, points, weights, 3);
  std::vector<cd> chi(J[0].size(), cd(0, 0));
  for (int a = 0; a < 3; ++a) {
    ls::GainFactor riesz;
    riesz.kind = "riesz";
    riesz.axis = a;
    ls::GainFactor power;
    power.kind = "power";
    power.exponent = -1;
    const auto part = ls::applyGain(J[static_cast<std::size_t>(a)], kCounts, kStep, {riesz, power});
    for (std::size_t b = 0; b < chi.size(); ++b) chi[b] += part[b] / (2 * kPi);
  }
  chi[0] = volume_of(V, F);
  return chi;
}

std::vector<cd> point_spread(const std::vector<cd>& spectrum) {
  ls::GainFactor heat;
  heat.kind = "shape";
  heat.member.shape = "heat";
  heat.member.parameters = {{"t", kSigma * kSigma / 2}};
  return ls::applyGain(spectrum, kCounts, kStep, {heat});
}

std::vector<double> image_of(const std::vector<cd>& chi) {
  return ls::inverse(point_spread(chi), kCounts);   // spacing 1: no 1 / prod h
}

std::vector<double> bias_image() {
  std::vector<double> out(static_cast<std::size_t>(ls::voxels(kCounts)), 0);
  auto legendre = [](double u, int d) { return d == 0 ? 1.0 : d == 1 ? u : 1.5 * u * u - 0.5; };
  int t = 0;
  for (int i = 0; i <= 2; ++i)
    for (int j = 0; j <= 2 - i; ++j)
      for (int k = 0; k <= 2 - i - j; ++k, ++t)
        for (std::int64_t x = 0; x < kN; ++x)
          for (std::int64_t y = 0; y < kN; ++y)
            for (std::int64_t z = 0; z < kN; ++z) {
              const double ux = -1 + 2.0 * x / (kN - 1), uy = -1 + 2.0 * y / (kN - 1), uz = -1 + 2.0 * z / (kN - 1);
              out[static_cast<std::size_t>((x * kN + y) * kN + z)] += kBias[t] * legendre(ux, i) * legendre(uy, j) * legendre(uz, k);
            }
  return out;
}

void the_indicator_against_numpy_and_the_closed_form(const Golden& g) {
  CHECK(std::abs(volume_of(g.pial, g.faces) - g.volume) < 1e-9 * g.volume);
  CHECK(g.plans.size() == 2);
  for (const auto& rows : g.plans) {
    const auto chi = indicator(plan_of(rows.oversampling, rows.width, rows.support), g.pial, g.faces);
    const double peak = g.volume;
    double worst_numpy = 0, worst_exact = 0;
    for (const auto& c : rows.chi) {
      const cd got = chi[static_cast<std::size_t>((c.i * kN + c.j) * (kN / 2 + 1) + c.k)];
      worst_numpy = std::max(worst_numpy, std::abs(got - c.numpy) / peak);
      worst_exact = std::max(worst_exact, std::abs(got - c.exact) / peak);
    }
    std::printf("  oversampling %.1f: against numpy %.2e, against the closed form %.2e (of the peak)\n", rows.oversampling, worst_numpy, worst_exact);
    CHECK(worst_numpy < 1e-9);
    CHECK(worst_exact < 1e-4);
  }
}

void the_image_and_the_adjoint_read(const Golden& g) {
  const nu::Plan plan = plan_of(1.5, 0.7, 7);
  const auto XP = image_of(indicator(plan, g.pial, g.faces));
  const auto XW = image_of(indicator(plan, g.white, g.faces));
  const auto B = bias_image();
  const std::size_t nv = static_cast<std::size_t>(ls::voxels(kCounts));
  std::vector<double> I(nv);
  for (std::size_t j = 0; j < nv; ++j) I[j] = B[j] * (kC0 + kC1 * XP[j] + kC2 * XW[j]);
  double worst = 0;
  for (const auto& m : g.images) {
    const std::size_t j = static_cast<std::size_t>((m.i * kN + m.j) * kN + m.k);
    worst = std::max({worst, std::abs(XP[j] - m.pial_image), std::abs(I[j] - m.model)});
  }
  std::printf("  image: worst %.2e\n", worst);
  CHECK(worst < 1e-9);

  // the vertex normals and areas of the pial (area-weighted face normals; a third of each face's area)
  const std::size_t n = g.pial.size() / 3;
  std::vector<double> normal(3 * n, 0), area(n, 0);
  for (std::size_t f = 0; f < g.faces.size() / 3; ++f) {
    const double* a = &g.pial[3 * g.faces[3 * f]];
    const double* b = &g.pial[3 * g.faces[3 * f + 1]];
    const double* c = &g.pial[3 * g.faces[3 * f + 2]];
    const double u[3] = {b[0] - a[0], b[1] - a[1], b[2] - a[2]}, w[3] = {c[0] - a[0], c[1] - a[1], c[2] - a[2]};
    const double an[3] = {0.5 * (u[1] * w[2] - u[2] * w[1]), 0.5 * (u[2] * w[0] - u[0] * w[2]), 0.5 * (u[0] * w[1] - u[1] * w[0])};
    const double A = std::sqrt(an[0] * an[0] + an[1] * an[1] + an[2] * an[2]);
    for (int r = 0; r < 3; ++r) {
      const auto v = static_cast<std::size_t>(g.faces[3 * f + r]);
      for (int x = 0; x < 3; ++x) normal[3 * v + x] += an[x];
      area[v] += A / 3;
    }
  }
  std::vector<double> grown(g.pial);
  for (std::size_t v = 0; v < n; ++v) {
    const double L = std::sqrt(normal[3 * v] * normal[3 * v] + normal[3 * v + 1] * normal[3 * v + 1] + normal[3 * v + 2] * normal[3 * v + 2]);
    for (int x = 0; x < 3; ++x) grown[3 * v + x] += 0.3 * normal[3 * v + x] / L;
  }
  const auto XG = image_of(indicator(plan, grown, g.faces));
  std::vector<double> R(nv);
  for (std::size_t j = 0; j < nv; ++j) R[j] = B[j] * (I[j] - B[j] * (kC0 + kC1 * XG[j] + kC2 * XW[j]));
  const auto read = nu::read(plan, point_spread(ls::forward(R, kCounts)), g.pial);
  double worst_read = 0, worst_ratio = 0;
  for (const auto& a : g.adjoints) {
    worst_read = std::max(worst_read, std::abs(read[static_cast<std::size_t>(a.vertex)] - a.read) / std::max(1e-12, std::abs(a.read)));
    const double derivative = kC1 * area[static_cast<std::size_t>(a.vertex)] * read[static_cast<std::size_t>(a.vertex)];
    worst_ratio = std::max(worst_ratio, std::abs(derivative / a.finite_difference - 1));
  }
  std::printf("  adjoint read: worst relative %.2e; the shape derivative against the central difference: worst |ratio - 1| %.3f\n", worst_read, worst_ratio);
  CHECK(worst_read < 1e-8);
  CHECK(worst_ratio < 0.02);

  double kappa = 0;
  // kappa0 = sum over axis 0's frequencies of the point spread's gain squared / (N h0 prod h): the self-overlap across a plane
  for (std::int64_t i = 0; i < kN; ++i) {
    const double k = static_cast<double>(i < kN / 2 ? i : i - kN) / kN;
    const double gain = std::exp(-2 * kPi * kPi * kSigma * kSigma * k * k);
    kappa += gain * gain;
  }
  kappa /= static_cast<double>(kN);
  CHECK(std::abs(kappa - g.kappa) < 1e-12);
}

void refusals() {
  nu::Plan p = plan_of(1.5, 0.7, 6);
  bool refused = false;
  try { nu::fineCounts(p); } catch (const std::invalid_argument&) { refused = true; }
  CHECK(refused);
  p = plan_of(0.5, 0.7, 7);
  refused = false;
  try { nu::fineCounts(p); } catch (const std::invalid_argument&) { refused = true; }
  CHECK(refused);
  refused = false;
  try { nu::spectrum(plan_of(1.5, 0.7, 7), {0, 0, 0}, {1, 2}, 3); } catch (const std::invalid_argument&) { refused = true; }
  CHECK(refused);
  CHECK(nu::smoothCount(36) == 36);
  CHECK(nu::smoothCount(37) == 40);
  CHECK(nu::fineCounts(plan_of(1.5, 0.7, 7))[0] == 36);
}
}  // namespace

int main() {
  const Golden g = load();
  the_indicator_against_numpy_and_the_closed_form(g);
  the_image_and_the_adjoint_read(g);
  refusals();
  return nxrtest::finish("test_nonuniform_fourier");
}
