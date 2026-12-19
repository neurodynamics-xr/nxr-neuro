// nxr::meeg::sphericalSplineMatrix (include/nxr/meeg/sensors/spherical_spline.h; L-M23 topography interpolation): the spherical spline of Perrin et al. (1989).
//   1. MNE-Python's interpolation matrix (golden/spherical_spline_golden.txt, made once by golden/gen_spherical_spline_golden.py) on synthetic sensors, for two regularisations;
//   2. the sphere's centre FITTED to the sensors (the default): the same points shifted by a vector give the same matrix as the given centre, to the fit's tolerance;
//   3. rows sum to 1 (a constant stays constant); with no regularisation the sensors themselves are reproduced (the identity);
//   4. refusals: fewer than four sensors, a stiffness of 0, a target at the centre, a non-finite point.
#include <cmath>
#include <fstream>
#include <iostream>
#include <map>
#include <sstream>

#include "nxr/meeg/sensors/spherical_spline.h"

#ifndef NXR_TEST_GOLDEN_DIR
#error "NXR_TEST_GOLDEN_DIR is not set"
#endif

using namespace nxr::meeg;

static int fails = 0;
#define CHECK(c, msg) do { if (!(c)) { ++fails; std::cout << "  [FAIL] " << msg << "\n"; } } while (0)

static double maxAbs(const std::vector<double>& a, const std::vector<double>& b) {
  if (a.size() != b.size()) return 1e30;
  double m = 0;
  for (std::size_t i = 0; i < a.size(); ++i) m = std::max(m, std::abs(a[i] - b[i]));
  return m;
}
template <class F>
static bool refuses(F f) { try { f(); } catch (const std::invalid_argument&) { return true; } return false; }

int main() {
  std::vector<double> sensors, targets;
  std::map<std::string, std::vector<double>> matrices;
  {
    std::ifstream f(std::string(NXR_TEST_GOLDEN_DIR) + "/spherical_spline_golden.txt");
    if (!f) { std::cout << "  [FAIL] spherical_spline_golden.txt is missing\n"; return 1; }
    std::string line;
    while (std::getline(f, line)) {
      std::istringstream s(line);
      std::string kind, key;
      s >> kind;
      if (kind == "matrix") s >> key;
      double x;
      std::vector<double> v;
      while (s >> x) v.push_back(x);
      if (kind == "sensors") sensors = v;
      else if (kind == "targets") targets = v;
      else if (kind == "matrix") matrices[key] = v;
    }
  }
  CHECK(sensors.size() == 72 && targets.size() == 120 && matrices.size() == 2, "the golden's sizes");

  // 1. MNE-Python, to rounding
  for (const auto& [alpha, expected] : matrices) {
    SphericalSplineOptions o;
    o.regularization = std::stod(alpha);
    o.centre = std::array<double, 3>{0, 0, 0};
    const double d = maxAbs(sphericalSplineMatrix(sensors, targets, o), expected);
    std::cout << "  alpha " << alpha << ": largest difference to MNE-Python " << d << "\n";
    CHECK(d < 1e-9, "the matrix equals MNE-Python's (alpha " << alpha << ")");
  }

  // 2. the fitted centre
  {
    const std::array<double, 3> shift{0.01, -0.02, 0.03};
    auto moved = [&](std::vector<double> p) { for (std::size_t i = 0; i < p.size(); ++i) p[i] += shift[i % 3]; return p; };
    const double d = maxAbs(sphericalSplineMatrix(moved(sensors), moved(targets)), matrices.at("1e-05"));
    std::cout << "  fitted centre: largest difference to the given centre " << d << "\n";
    CHECK(d < 1e-4, "the fitted centre gives the same matrix as the given one");
  }

  // 3. rows sum to 1; the sensors reproduced without regularisation
  {
    SphericalSplineOptions o;
    o.centre = std::array<double, 3>{0, 0, 0};
    const auto w = sphericalSplineMatrix(sensors, targets, o);
    double worst = 0;
    for (std::size_t t = 0; t < 40; ++t) { double s = 0; for (std::size_t k = 0; k < 24; ++k) s += w[t * 24 + k]; worst = std::max(worst, std::abs(s - 1)); }
    CHECK(worst < 1e-9, "every row sums to 1 (" << worst << ")");
    o.regularization = 0;
    const auto id = sphericalSplineMatrix(sensors, sensors, o);
    double off = 0;
    for (std::size_t t = 0; t < 24; ++t) for (std::size_t k = 0; k < 24; ++k) off = std::max(off, std::abs(id[t * 24 + k] - (t == k ? 1.0 : 0.0)));
    CHECK(off < 1e-6, "with no regularisation the sensors are reproduced (" << off << ")");
  }

  // 4. refusals
  CHECK(refuses([&] { sphericalSplineMatrix(std::vector<double>(sensors.begin(), sensors.begin() + 9), targets); }), "fewer than four sensors are refused");
  CHECK(refuses([&] { SphericalSplineOptions o; o.stiffness = 0; sphericalSplineMatrix(sensors, targets, o); }), "a stiffness of 0 is refused");
  CHECK(refuses([&] { SphericalSplineOptions o; o.centre = std::array<double, 3>{0, 0, 0}; sphericalSplineMatrix(sensors, std::vector<double>{0, 0, 0}, o); }), "a target at the centre is refused");
  CHECK(refuses([&] { auto p = sensors; p[3] = NAN; sphericalSplineMatrix(p, targets); }), "a non-finite point is refused");

  std::cout << (fails ? "FAILED\n" : "test_spherical_spline: ok\n");
  return fails ? 1 : 0;
}
