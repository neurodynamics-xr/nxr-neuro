// THE VOLUME CONDUCTOR ON A LATTICE AS SESSION OPERATIONS (session/src/lattice_operations.h: lattice_fill L-M35, lattice_conduction L-E09 form conduction_solve,
// lattice_biot_savart L-M33, lattice_read_points L-M25, lattice_streamlines L-DR04), against the closed forms of a sphere (synthetic only):
//   1. a homogeneous ball: the potential at electrodes on its surface against the multi-shell series with one shell (L-M32), and B at points outside
//      it against Sarvas (L-M31);
//   2. three concentric shells (brain, skull, scalp; relative radii 0.88, 0.93, 1; 0.33, 0.0042, 0.33 S/m): the same two comparisons;
//   3. the operations' ids are derived (the same inputs and options, the same ids); a streamline of the volume current leaves the source and stays in the ball.
// The agreement is printed (a 2 mm lattice; measured: the ball 0.14% EEG, 0.06% MEG; three shells, harmonic mixing, 31.8% EEG (correlation 0.998),
// 0.31% MEG; at 1 mm 14.5% and 0.18%): the relative difference over the sensors, ||lattice - closed form|| / ||closed form||, and the correlation.
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>

#include <Eigen/Dense>

#include "nxr/io/classes/classes.h"
#include "nxr/meeg/kernels/forward.h"
#include "nxr/session/session.h"

namespace cl = nxr::io::classes;
using nxr::io::Json;
using nxr::session::Operation;
using nxr::session::Session;

static int failures = 0;
#define CHECK(c) do { if (!(c)) { std::printf("  CHECK failed: %s @ %s:%d\n", #c, __FILE__, __LINE__); ++failures; } } while (0)

namespace {
std::vector<double> reals(const std::shared_ptr<cl::Instance>& object) {
  const auto f = std::dynamic_pointer_cast<cl::Field>(object);
  const auto b = f->array("values")->read();
  std::vector<double> v(b.size() / sizeof(double));
  std::memcpy(v.data(), b.data(), b.size());
  return v;
}
Operation must(Session& s, const std::string& name, const Json& a) {
  const Operation op = s.run(name, a);
  if (!op.applied()) std::printf("  %s refused: %s\n", name.c_str(), op.result.c_str());
  CHECK(op.applied());
  return op;
}
struct Agreement { double relative, correlation; };
Agreement agree(const Eigen::VectorXd& ours, const Eigen::VectorXd& want) {
  const Eigen::VectorXd a = ours.array() - ours.mean(), b = want.array() - want.mean();
  return {(ours - want).norm() / want.norm(), a.dot(b) / (a.norm() * b.norm())};
}
// points on a sphere of `radius` about the origin, spread by the golden angle over its upper part (z above -0.2 radius)
Eigen::MatrixXd cap(int n, double radius) {
  Eigen::MatrixXd p(n, 3);
  for (int k = 0; k < n; ++k) {
    const double z = 1 - 1.2 * (k + 0.5) / n, r = std::sqrt(1 - z * z), phi = k * 2.399963229728653;
    p.row(k) << radius * r * std::cos(phi), radius * r * std::sin(phi), radius * z;
  }
  return p;
}

// one case: nested spheres of `radii` (mm, innermost first) with `sigma` (S/m, one a region and the air last); a dipole; electrodes on the outer sphere and
// magnetometer points 15 mm outside it. Returns false when an operation is refused
bool run_case(const char* title, const std::vector<double>& radii, const std::vector<double>& sigma, const char* mixing, double spacing, double tolerance_eeg, double tolerance_meg, int cut_cell_supersampling = 2) {
  Session s;
  std::vector<std::string> surfaces;
  for (const double r : radii) {
    const std::string R = std::to_string(r);
    const Operation op = must(s, "parametric", {{"domain", {{"icosahedral", {{"subdivisions", 5}}}}}, {"positions", Json::array({R + "*x", R + "*y", R + "*z"})}});
    if (!op.applied()) return false;
    surfaces.push_back(op.arguments["made"]["surface"].get<std::string>());
  }
  const double outer = radii.back(), sensor_radius = outer + 15;
  const double half = sensor_radius + 4;   // the lattice holds the sensors
  const std::int64_t n = static_cast<std::int64_t>(std::ceil(2 * half / spacing)) + 1;
  const double origin = -half - 0.37 * spacing;   // the sphere's centre off the lattice's points
  const auto volume = cl::Manifold::volume({n, n, n}, {spacing, 0, 0, origin, 0, spacing, 0, origin, 0, 0, spacing, origin, 0, 0, 0, 1}, {"i", "j", "k"}, "lattice");
  s.put_made(volume);
  const Operation fill = must(s, "lattice_fill", {{"volume", volume->id()}, {"surfaces", surfaces}, {"supersampling", 2}});
  if (!fill.applied()) return false;
  std::vector<std::string> inside;
  for (std::size_t k = 0; k < radii.size(); ++k) inside.push_back(fill.arguments["made"]["inside_" + std::to_string(k)].get<std::string>());
  CHECK(must(s, "lattice_fill", {{"volume", volume->id()}, {"surfaces", surfaces}, {"supersampling", 2}}).arguments["made"] == fill.arguments["made"]);

  const Eigen::Vector3d position(18, -9, 41);   // mm, 0.55 of the way out
  const Eigen::Vector3d moment(12e-9, 5e-9, 4e-9);   // A.m: mostly tangential
  const auto t0 = std::chrono::steady_clock::now();
  Json solve_arguments = {{"volume", volume->id()}, {"inside", inside}, {"conductivity", sigma},
                          {"dipole_position", {position(0), position(1), position(2)}}, {"dipole_moment", {moment(0), moment(1), moment(2)}},
                          {"tolerance", 1e-9}, {"max_iterations", 20000}, {"mixing", mixing}};
  if (std::strcmp(mixing, "cut_cell") == 0) { solve_arguments["surfaces"] = surfaces; solve_arguments["supersampling"] = cut_cell_supersampling; }
  const Operation solve = must(s, "lattice_conduction", solve_arguments);
  if (!solve.applied()) return false;
  const auto t1 = std::chrono::steady_clock::now();
  const Json made = solve.arguments["made"];
  const Operation bs = must(s, "lattice_biot_savart", {{"current", made["current"]}, {"permeability", 1.2566370614359173e-6}});
  if (!bs.applied()) return false;
  const auto t2 = std::chrono::steady_clock::now();

  // electrodes on the outer sphere; magnetometer points outside it, radial
  const Eigen::MatrixXd electrodes = cap(60, outer), coils = cap(60, sensor_radius);
  std::vector<double> e_flat, c_flat;
  for (int k = 0; k < 60; ++k)
    for (int a = 0; a < 3; ++a) { e_flat.push_back(electrodes(k, a)); c_flat.push_back(coils(k, a)); }
  const auto e_points = cl::Manifold::points(cl::memory_source(e_flat, {60, 3}), "electrodes");
  const auto c_points = cl::Manifold::points(cl::memory_source(c_flat, {60, 3}), "magnetometers");
  s.put_made(e_points);
  s.put_made(c_points);
  const Operation phi = must(s, "lattice_read_points", {{"field", made["potential"]}, {"measure", "point"}, {"points", e_points->id()}});
  const Operation b = must(s, "lattice_read_points", {{"field", bs.arguments["made"]["magnetic"]}, {"measure", "face"}, {"points", c_points->id()}});
  if (!phi.applied() || !b.applied()) return false;
  const auto v = reals(s.object(phi.arguments["made"]["values"].get<std::string>()));
  const auto bvec = reals(s.object(b.arguments["made"]["values"].get<std::string>()));

  // the closed forms, in metres
  Eigen::MatrixXd source(1, 3);
  source.row(0) = position.transpose() * 1e-3;
  nxr::meeg::Coils el, mg;
  el.position = electrodes * 1e-3;
  el.orientation = Eigen::MatrixXd::Zero(60, 3);
  mg.position = coils * 1e-3;
  mg.orientation = coils.rowwise().normalized();
  el.weight = mg.weight = Eigen::VectorXd::Ones(60);
  for (int k = 0; k < 60; ++k) { el.channel.push_back(k); mg.channel.push_back(k); }
  el.channels = mg.channels = 60;
  nxr::meeg::EegSphereOptions eo;
  const std::size_t shells = radii.size();
  eo.radius.resize(static_cast<Eigen::Index>(shells));
  eo.conductivity.resize(static_cast<Eigen::Index>(shells));
  for (std::size_t k = 0; k < shells; ++k) { eo.radius(static_cast<Eigen::Index>(k)) = radii[k] / outer; eo.conductivity(static_cast<Eigen::Index>(k)) = sigma[k]; }
  eo.approximation = nxr::meeg::EegApproximation::Series;
  eo.seriesTerms = 400;
  const Eigen::VectorXd want_v = nxr::meeg::eegSphereGain(source, el, Eigen::Vector3d::Zero(), eo) * moment;
  const Eigen::VectorXd want_b = nxr::meeg::sarvasGain(source, mg, Eigen::Vector3d::Zero()) * moment;
  Eigen::VectorXd ours_v(60), ours_b(60);
  for (int k = 0; k < 60; ++k) {
    ours_v(k) = v[static_cast<std::size_t>(k)];
    ours_b(k) = Eigen::Vector3d(bvec[3 * k], bvec[3 * k + 1], bvec[3 * k + 2]).dot(mg.orientation.row(k).transpose());
  }
  // the potential's reference: the series is referred to infinity, the lattice's to its mean over the conductor; compare both with their mean over the electrodes removed
  std::printf("    EEG amplitude: lattice over series %.3f\n", (ours_v.array() - ours_v.mean()).matrix().norm() / (want_v.array() - want_v.mean()).matrix().norm());
  const Agreement eeg = agree(ours_v.array() - ours_v.mean(), want_v.array() - want_v.mean()), meg = agree(ours_b, want_b);
  std::printf("  %s, %s mixing, %.1f mm lattice of %lld^3 points: EEG against the series (L-M32) %.2f%% (correlation %.5f); MEG against Sarvas (L-M31) %.2f%% (correlation %.5f)\n",
              title, mixing, spacing, static_cast<long long>(n), 100 * eeg.relative, eeg.correlation, 100 * meg.relative, meg.correlation);
  std::printf("    %s; the solve %.2f s, Biot-Savart %.2f s\n", s.object(made["potential"].get<std::string>())->name().c_str(),
              std::chrono::duration<double>(t1 - t0).count(), std::chrono::duration<double>(t2 - t1).count());
  CHECK(eeg.relative < tolerance_eeg && eeg.correlation > 0.99);
  CHECK(meg.relative < tolerance_meg);

  // a line of the volume current from a point beside the source stays in the ball
  const auto seed = cl::Manifold::points(cl::memory_source(std::vector<double>{position(0) + 3, position(1), position(2) + 2}, {1, 3}), "seed");
  s.put_made(seed);
  const Operation lines = must(s, "lattice_streamlines", {{"field", made["volume_current"]}, {"measure", "dual_face"}, {"seeds", seed->id()}, {"step", 1.0}, {"max_steps", 400}, {"stop_fraction", 1e-4}});
  if (lines.applied()) {
    const auto paths = std::dynamic_pointer_cast<cl::Manifold>(s.object(lines.arguments["made"]["paths"].get<std::string>()));
    const auto bytes = paths->array("positions")->read();
    std::vector<double> p(bytes.size() / 8);
    std::memcpy(p.data(), bytes.data(), bytes.size());
    double farthest = 0;
    for (std::size_t k = 0; k < p.size(); k += 3) farthest = std::max(farthest, std::sqrt(p[k] * p[k] + p[k + 1] * p[k + 1] + p[k + 2] * p[k + 2]));
    CHECK(p.size() > 30 && farthest < outer + spacing);
  }
  return true;
}
}  // namespace

int main() {
  // NXR_LATTICE_SPACING (mm): a finer lattice for a convergence check, by hand (the test's own cases are at 2 mm)
  if (const char* given = std::getenv("NXR_LATTICE_SPACING")) {
    const double h = std::atof(given);
    for (const char* mixing : {"arithmetic", "harmonic", "cut_cell"}) run_case("three shells of 74.8, 79.05 and 85 mm", {74.8, 79.05, 85}, {0.33, 0.0042, 0.33, 0.0}, mixing, h, 1.0, 1.0);
    if (const char* given_s = std::getenv("NXR_CUT_CELL_SUPERSAMPLING"))
      run_case("three shells of 74.8, 79.05 and 85 mm", {74.8, 79.05, 85}, {0.33, 0.0042, 0.33, 0.0}, "cut_cell", h, 1.0, 1.0, std::atoi(given_s));
    return 0;
  }
  // the bounds are what a 2 mm lattice achieves: a skull of 4.25 mm is two cells, and the lattice's staircase lets current leak through it (the EEG
  // amplitude too large; 1 mm halves the error: NXR_LATTICE_SPACING=1); the MEG hardly depends on the skull, as the physics says
  CHECK(run_case("a homogeneous ball of 85 mm", {85}, {0.33, 0.0}, "arithmetic", 2.0, 0.01, 0.01));
  CHECK(run_case("three shells of 74.8, 79.05 and 85 mm", {74.8, 79.05, 85}, {0.33, 0.0042, 0.33, 0.0}, "harmonic", 2.0, 0.35, 0.01));
  CHECK(run_case("a homogeneous ball of 85 mm", {85}, {0.33, 0.0}, "cut_cell", 2.0, 0.02, 0.01));
  CHECK(run_case("three shells of 74.8, 79.05 and 85 mm", {74.8, 79.05, 85}, {0.33, 0.0042, 0.33, 0.0}, "cut_cell", 2.0, 0.35, 0.01));
  if (failures == 0) std::printf("PASS test_lattice_conduction_operations\n");
  else std::printf("FAIL test_lattice_conduction_operations (%d)\n", failures);
  return failures == 0 ? 0 : 1;
}
