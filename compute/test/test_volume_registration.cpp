// nxr::geometry::registerAffine: a volume registered affinely to a template (phantoms of three soft ellipsoids).
#include "check.h"
#include "nxr/geometry/volume_registration.h"

#include <cmath>
#include <cstdio>
#include <random>
#include <stdexcept>
#include <string>

namespace g = nxr::geometry;
using Mat4 = std::array<double, 16>;

namespace {

const double CENTRES[3][3] = {{0, 0, 0}, {25, 10, -5}, {-20, -15, 15}};
const double RADII[3][3] = {{45, 35, 30}, {12, 8, 10}, {10, 14, 8}};
const double LEVELS[3] = {1.0, 2.0, 0.5};

double phantom(const double* p) {
  double out = 0;
  for (int e = 0; e < 3; ++e) {
    double d = 0;
    for (int a = 0; a < 3; ++a) d += std::pow((p[a] - CENTRES[e][a]) / RADII[e][a], 2);
    out += LEVELS[e] / (1 + std::exp((std::sqrt(d) - 1) * 12));
  }
  return out;
}

Mat4 mul(const Mat4& a, const Mat4& b) {
  Mat4 c{};
  for (int i = 0; i < 4; ++i)
    for (int j = 0; j < 4; ++j)
      for (int k = 0; k < 4; ++k) c[i * 4 + j] += a[i * 4 + k] * b[k * 4 + j];
  return c;
}

Mat4 eye() { return {1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1}; }

Mat4 rot(int axis, double deg) {
  const double t = deg * M_PI / 180, c = std::cos(t), s = std::sin(t);
  Mat4 r = eye();
  const int i = axis == 0 ? 1 : 0, j = axis == 2 ? 1 : 2;
  r[i * 4 + i] = c; r[i * 4 + j] = -s; r[j * 4 + i] = s; r[j * 4 + j] = c;
  return r;
}

// the inverse of an affine [L t; 0 1]
Mat4 inverse(const Mat4& m) {
  const double* a = m.data();
  const double det = a[0] * (a[5] * a[10] - a[6] * a[9]) - a[1] * (a[4] * a[10] - a[6] * a[8]) + a[2] * (a[4] * a[9] - a[5] * a[8]);
  Mat4 r = eye();
  r[0] = (a[5] * a[10] - a[6] * a[9]) / det;  r[1] = (a[2] * a[9] - a[1] * a[10]) / det; r[2] = (a[1] * a[6] - a[2] * a[5]) / det;
  r[4] = (a[6] * a[8] - a[4] * a[10]) / det;  r[5] = (a[0] * a[10] - a[2] * a[8]) / det; r[6] = (a[2] * a[4] - a[0] * a[6]) / det;
  r[8] = (a[4] * a[9] - a[5] * a[8]) / det;   r[9] = (a[1] * a[8] - a[0] * a[9]) / det;  r[10] = (a[0] * a[5] - a[1] * a[4]) / det;
  for (int i = 0; i < 3; ++i) r[i * 4 + 3] = -(r[i * 4] * a[3] + r[i * 4 + 1] * a[7] + r[i * 4 + 2] * a[11]);
  return r;
}

void apply(const Mat4& m, const double* p, double* q) {
  for (int r = 0; r < 3; ++r) q[r] = m[r * 4] * p[0] + m[r * 4 + 1] * p[1] + m[r * 4 + 2] * p[2] + m[r * 4 + 3];
}

// a volume of `shape` voxels of 2 mm from `origin`, its values f(world mm)
template <class F>
g::Volume volume(std::array<std::int64_t, 3> shape, std::array<double, 3> origin, F f) {
  g::Volume v;
  v.counts = shape;
  v.voxel_to_mm = {2, 0, 0, origin[0], 0, 2, 0, origin[1], 0, 0, 2, origin[2], 0, 0, 0, 1};
  v.values.resize(static_cast<std::size_t>(shape[0] * shape[1] * shape[2]));
  for (std::int64_t i = 0; i < shape[0]; ++i)
    for (std::int64_t j = 0; j < shape[1]; ++j)
      for (std::int64_t k = 0; k < shape[2]; ++k) {
        const double ijk[3] = {double(i), double(j), double(k)};
        double p[3];
        apply(v.voxel_to_mm, ijk, p);
        v.values[static_cast<std::size_t>((i * shape[1] + j) * shape[2] + k)] = f(p);
      }
  return v;
}

g::Volume template_volume() { return volume({48, 48, 48}, {-47, -47, -47}, phantom); }

// the template's whole foreground as its brain
std::vector<bool> brain(const g::Volume& t) {
  std::vector<bool> b(t.values.size());
  for (std::size_t a = 0; a < b.size(); ++a) b[a] = t.values[a] > 0.5;
  return b;
}

// the largest distance between the found and the true map at 2000 points of the outer ellipsoid
double error(const Mat4& found, const Mat4& truth) {
  std::mt19937 rng(0);
  std::normal_distribution<double> n(0, 1);
  double worst = 0;
  for (int k = 0; k < 2000; ++k) {
    double u[3] = {n(rng), n(rng), n(rng)};
    const double r = std::sqrt(u[0] * u[0] + u[1] * u[1] + u[2] * u[2]);
    for (int a = 0; a < 3; ++a) u[a] = u[a] / r * RADII[0][a];
    double p[3], q[3];
    apply(found, u, p);
    apply(truth, u, q);
    worst = std::max(worst, std::sqrt((p[0] - q[0]) * (p[0] - q[0]) + (p[1] - q[1]) * (p[1] - q[1]) + (p[2] - q[2]) * (p[2] - q[2])));
  }
  return worst;
}

Mat4 known_affine() {
  Mat4 a = mul(mul(mul(rot(0, 8), rot(1, 5)), rot(2, -6)), Mat4{1.05, 0, 0, 0, 0, 0.97, 0, 0, 0, 0, 1.02, 0, 0, 0, 0, 1});
  a[3] = 6; a[7] = -4; a[11] = 9;
  return a;
}

g::Volume moved(const Mat4& truth, std::array<std::int64_t, 3> shape = {52, 52, 52}, std::array<double, 3> origin = {-50, -52, -49}) {
  const Mat4 inv = inverse(truth);
  return volume(shape, origin, [&](const double* p) { double q[3]; apply(inv, p, q); return phantom(q); });
}

void recovers_known_affine() {
  const auto t = template_volume();
  const auto r = g::registerAffine(moved(known_affine()), t, brain(t), {});
  const double e = error(r.template_to_moving, known_affine());
  std::printf("  known affine: %.3f mm, loss %.4f\n", e, r.loss);
  CHECK(e < 0.5);
}

void identity() {
  const auto t = template_volume();
  const auto r = g::registerAffine(moved(eye()), t, brain(t), {});
  const double e = error(r.template_to_moving, eye());
  std::printf("  identity: %.3f mm\n", e);
  CHECK(e < 0.2);
  CHECK(r.cut_fraction < 0.01);
}

// a head pitched 30 degrees with a bright neck the template lacks (a T1 that takes in the neck): the neck pulls the centroid start down and back,
// and a single start from there settles in a pitched optimum
void pitched_head_on_a_long_neck() {
  Mat4 truth = rot(0, 30);
  truth[7] = -10; truth[11] = 15;
  const Mat4 inv = inverse(truth);
  const auto m = volume({64, 64, 80}, {-64, -64, -110}, [&](const double* p) {
    double q[3];
    apply(inv, p, q);
    const double d = std::sqrt(std::pow(p[0] / 22, 2) + std::pow((p[1] + 15) / 22, 2) + std::pow((p[2] + 85) / 40, 2));
    return phantom(q) + 1.5 / (1 + std::exp((d - 1) * 12));
  });
  const auto t = template_volume();
  const auto r = g::registerAffine(m, t, brain(t), {});
  const double e = error(r.template_to_moving, truth);
  std::printf("  pitched head on a neck: %.3f mm (start pitch %.0f, rise %.0f)\n", e, r.start_pitch, r.start_rise);
  CHECK(e < 1.0);
}

// the moving volume holds only the bottom of the head: most of the template's brain falls outside it, so the registration is refused with its share
void refuses_a_cut_brain() {
  const auto t = template_volume();
  const auto m = moved(eye(), {52, 52, 20}, {-50, -52, -49});
  bool refused = false;
  try {
    g::registerAffine(m, t, brain(t), {});
  } catch (const std::invalid_argument& e) {
    refused = std::string(e.what()).find("cut_fraction") != std::string::npos;
  }
  CHECK(refused);
}

// the analytic gradient of the loss at the 12 parameters against central differences
void gradient_matches_finite_differences() {
  const auto t = template_volume();
  const auto m = moved(known_affine());
  const std::array<double, 12> at{0.1, -0.2, 0.3, 0.05, -0.04, 0.03, 0.02, -0.01, 0.015, 0.01, -0.02, 0.005};
  const auto grad = g::affineLossGradient(m, t, at, 2, {});
  double worst = 0;
  for (int k = 0; k < 12; ++k) {
    auto up = at, down = at;
    const double h = 1e-7;   // the trilinear read is piecewise linear: a larger step crosses voxel boundaries
    up[k] += h; down[k] -= h;
    const double fd = (g::affineLossGradient(m, t, up, 2, {}).loss - g::affineLossGradient(m, t, down, 2, {}).loss) / (2 * h);
    worst = std::max(worst, std::abs(fd - grad.gradient[k]) / std::max(1e-3, std::abs(fd)));
  }
  std::printf("  gradient: worst relative difference %.2e\n", worst);
  CHECK(worst < 1e-4);
}

}  // namespace

int main() {
  gradient_matches_finite_differences();
  identity();
  recovers_known_affine();
  pitched_head_on_a_long_neck();
  refuses_a_cut_brain();
  return nxrtest::finish("test_volume_registration");
}
