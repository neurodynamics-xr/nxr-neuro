// THE EEG AND MEG FORWARD MODEL ON A CONFORMING TETRAHEDRAL MESH AS SESSION OPERATIONS, against the nested-sphere series and against the lattice's cut cells
// (synthetic only). The operations: lattice_tetrahedra (L-M45), expand_labelling (L-M15), volume_conduction (L-E09), volume_read_points (L-M25), volume_biot_savart
// (L-M33); the lattice's: lattice_fill (L-M35), lattice_conduction with mixing cut_cell (L-E09), lattice_biot_savart (L-M33), lattice_read_points (L-M25).
// The references: the multi-shell series (L-M32: meeg::eegSphereGain, 400 terms), first checked against its golden from MNE-Python's coefficients
// (meeg/test/golden/gen_multishell_series_golden.py), and Sarvas (L-M31) for radial magnetometers 15 mm outside the scalp.
// The heads: three shells (74.8, 79.05, 85 mm; 0.33, 0.0042, 0.33 S/m) and four (81, 82.8, 87.3, 90 mm; 0.33, 1.0, 0.004, 0.33 S/m: MNE-Python's default
// sphere model), icospheres of 10,242 vertices; a deep dipole (18, -9, 41) mm and a superficial one; 60 electrodes on the scalp, the mean removed on both sides.
// The test's own cases: the tetrahedra at 2 mm, both heads, both dipoles, the default source (saint_venant), and on three shells the other three sources
// (partial_integration, multipolar_venant, subtraction); the ids derived; refusals. NXR_DIPOLE_SOURCE (by hand): the source models a comparison runs, a list of
// names, each optionally name:key=value;key=value with its options. The comparison, by hand (one configuration a process, so
// that the peak memory is its own): NXR_CONDUCTION_CASE=<tetrahedra|lattice>,<3|4>,<spacing mm> runs both dipoles of it and prints the errors, times and peak memory.
#include <sys/resource.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <map>
#include <sstream>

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

using Clock = std::chrono::steady_clock;
double since(Clock::time_point t) { return std::chrono::duration<double>(Clock::now() - t).count(); }
double peak_gigabytes() {
  rusage u{};
  getrusage(RUSAGE_SELF, &u);
#ifdef __APPLE__
  return static_cast<double>(u.ru_maxrss) / 1e9;   // bytes
#else
  return static_cast<double>(u.ru_maxrss) / 1e6;   // kilobytes
#endif
}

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
Eigen::MatrixXd cap(int n, double radius) {
  Eigen::MatrixXd p(n, 3);
  for (int k = 0; k < n; ++k) {
    const double z = 1 - 1.2 * (k + 0.5) / n, r = std::sqrt(1 - z * z), phi = k * 2.399963229728653;
    p.row(k) << radius * r * std::cos(phi), radius * r * std::sin(phi), radius * z;
  }
  return p;
}
std::string points_of(Session& s, const Eigen::MatrixXd& p, const char* name) {
  std::vector<double> flat;
  for (Eigen::Index k = 0; k < p.rows(); ++k)
    for (int a = 0; a < 3; ++a) flat.push_back(p(k, a));
  const auto m = cl::Manifold::points(cl::memory_source(flat, {p.rows(), 3}), name);
  s.put_made(m);
  return m->id();
}

// the golden of the series: name -> 60 potentials
std::map<std::string, Eigen::VectorXd> golden() {
  std::map<std::string, Eigen::VectorXd> out;
  std::ifstream in(NXR_MULTISHELL_GOLDEN);
  std::string line;
  while (std::getline(in, line)) {
    if (line.empty() || line[0] == '#') continue;
    std::istringstream words(line);
    std::string name;
    words >> name;
    std::vector<double> v;
    double x;
    while (words >> x) v.push_back(x);
    out[name] = Eigen::Map<Eigen::VectorXd>(v.data(), static_cast<Eigen::Index>(v.size()));
  }
  return out;
}

struct Head {
  const char* name;
  std::vector<double> radii, sigma;   // mm, S/m (the regions inside the surfaces; the air is 0)
  std::vector<std::pair<const char*, Eigen::Vector3d>> dipoles;
};
// NXR_DIPOLE_SHIFT (mm, by hand): both dipoles moved by it along (1, 1, 1) / sqrt 3, to see how the error depends on where a dipole sits in its cell.
// NXR_DIPOLE_DEPTHS (mm, by hand, a list "10,5,2,1"): the dipoles replaced by one at each depth below the innermost surface, along (0.3, 0.4, 0.866)
// (the eccentricity sweep; the shift moves them too).
std::vector<std::string> words_of(const char* list) {
  std::vector<std::string> out;
  std::stringstream in(list);
  std::string w;
  while (std::getline(in, w, ',')) if (!w.empty()) out.push_back(w);
  return out;
}
Head head(int shells) {
  Head h = shells == 3 ? Head{"three_shells", {74.8, 79.05, 85}, {0.33, 0.0042, 0.33}, {{"deep", {18, -9, 41}}, {"superficial", {21, 30, 58}}}}
                       : Head{"four_shells", {81, 82.8, 87.3, 90}, {0.33, 1.0, 0.004, 0.33}, {{"deep", {18, -9, 41}}, {"superficial", {22, 31, 62}}}};
  if (const char* depths = std::getenv("NXR_DIPOLE_DEPTHS")) {
    static std::vector<std::string> names;   // the names outlive the head
    names.clear();
    for (const auto& w : words_of(depths)) names.push_back("depth_" + w + "_mm");
    h.dipoles.clear();
    const Eigen::Vector3d direction = Eigen::Vector3d(0.3, 0.4, 0.866).normalized();
    for (const auto& n : names) h.dipoles.push_back({n.c_str(), direction * (h.radii.front() - std::atof(n.c_str() + 6))});
  }
  if (const char* shift = std::getenv("NXR_DIPOLE_SHIFT"))
    for (auto& d : h.dipoles) d.second.array() += std::atof(shift) / std::sqrt(3.0);
  return h;
}
const Eigen::Vector3d kMoment(12e-9, 5e-9, 4e-9);

struct Result { double eeg, eeg_correlation, meg; };

// the references at the sensors: the series (checked against the golden) and Sarvas
void references(const Head& h, const Eigen::Vector3d& dipole, const char* dipole_name, const Eigen::MatrixXd& electrodes, const Eigen::MatrixXd& coils,
                Eigen::VectorXd& want_v, Eigen::VectorXd& want_b) {
  Eigen::MatrixXd source(1, 3);
  source.row(0) = dipole.transpose() * 1e-3;
  nxr::meeg::Coils el, mg;
  el.position = electrodes * 1e-3;
  el.orientation = Eigen::MatrixXd::Zero(electrodes.rows(), 3);
  mg.position = coils * 1e-3;
  mg.orientation = coils.rowwise().normalized();
  el.weight = mg.weight = Eigen::VectorXd::Ones(electrodes.rows());
  for (int k = 0; k < electrodes.rows(); ++k) { el.channel.push_back(k); mg.channel.push_back(k); }
  el.channels = mg.channels = static_cast<int>(electrodes.rows());
  nxr::meeg::EegSphereOptions eo;
  const auto S = static_cast<Eigen::Index>(h.radii.size());
  eo.radius.resize(S);
  eo.conductivity.resize(S);
  for (Eigen::Index k = 0; k < S; ++k) { eo.radius(k) = h.radii[static_cast<std::size_t>(k)] / h.radii.back(); eo.conductivity(k) = h.sigma[static_cast<std::size_t>(k)]; }
  eo.approximation = nxr::meeg::EegApproximation::Series;
  eo.seriesTerms = 400;
  want_v = nxr::meeg::eegSphereGain(source, el, Eigen::Vector3d::Zero(), eo) * kMoment;
  want_b = nxr::meeg::sarvasGain(source, mg, Eigen::Vector3d::Zero()) * kMoment;
  static const auto g = golden();
  const std::string key = std::string(h.name) + "_" + dipole_name;
  const auto found = g.find(key);
  const bool moved = std::getenv("NXR_DIPOLE_SHIFT") || std::getenv("NXR_DIPOLE_DEPTHS");
  CHECK(moved || found != g.end());
  if (found != g.end() && !moved) {
    const double parity = (want_v - found->second).norm() / found->second.norm();
    CHECK(parity < 1e-9);
    if (parity >= 1e-9) std::printf("  the series against its MNE golden (%s): %.2e\n", key.c_str(), parity);
  }
}

Result compare(const Eigen::VectorXd& v, const Eigen::VectorXd& want_v, const Eigen::VectorXd& b, const Eigen::VectorXd& want_b) {
  const Agreement eeg = agree(v.array() - v.mean(), want_v.array() - want_v.mean()), meg = agree(b, want_b);
  return {eeg.relative, eeg.correlation, meg.relative};
}

std::vector<std::string> spheres(Session& s, const Head& h) {
  std::vector<std::string> out;
  for (const double r : h.radii) {
    const std::string R = std::to_string(r);
    const Operation op = must(s, "parametric", {{"domain", {{"icosahedral", {{"subdivisions", 5}}}}}, {"positions", Json::array({R + "*x", R + "*y", R + "*z"})}});
    out.push_back(op.arguments["made"]["surface"].get<std::string>());
  }
  return out;
}
std::shared_ptr<cl::Manifold> lattice(Session& s, double half, double spacing) {
  const std::int64_t n = static_cast<std::int64_t>(std::ceil(2 * half / spacing)) + 1;
  const double origin = -half - 0.37 * spacing;   // the spheres' centre off the lattice's points
  const auto volume = cl::Manifold::volume({n, n, n}, {spacing, 0, 0, origin, 0, spacing, 0, origin, 0, 0, spacing, origin, 0, 0, 0, 1}, {"i", "j", "k"}, "lattice");
  s.put_made(volume);
  return volume;
}

// THE TETRAHEDRA: the mesh once, then each source model and each dipole. `sources`: the source models' arguments (by hand: NXR_DIPOLE_SOURCE, a list of
// names, each optionally with its options as name:key=value;key=value)
Json source_arguments(const std::string& given) {
  Json a{{"source", given.substr(0, given.find(':'))}};
  if (given.find(':') == std::string::npos) return a;
  std::stringstream in(given.substr(given.find(':') + 1));
  std::string pair;
  while (std::getline(in, pair, ';')) {
    const auto eq = pair.find('=');
    const std::string key = pair.substr(0, eq), value = pair.substr(eq + 1);
    if (value == "true" || value == "false") a[key] = value == "true";
    else a[key] = std::atof(value.c_str());
  }
  return a;
}
std::vector<Result> run_tetrahedra(const Head& h, double spacing, double snap, bool print, const std::vector<Json>& sources = {Json::object()}) {
  Session s;
  const auto surfaces = spheres(s, h);
  const double outer = h.radii.back();
  const auto volume = lattice(s, outer + 2 * spacing, spacing);
  const auto t0 = Clock::now();
  Json names = Json::array();
  for (std::size_t r = 0; r <= h.radii.size(); ++r) names.push_back("region " + std::to_string(r));
  const Operation cut = must(s, "lattice_tetrahedra", {{"volume", volume->id()}, {"surfaces", surfaces}, {"snap", snap}, {"outside", "drop"}, {"region_names", names}});
  if (!cut.applied()) return {};
  const double mesh_seconds = since(t0);
  const Json made = cut.arguments["made"];
  const auto mesh = std::dynamic_pointer_cast<cl::Manifold>(s.object(made["mesh"].get<std::string>()));
  const std::vector<double> quality = reals(s.object(made["quality"].get<std::string>()));
  double least = 180;
  std::vector<double> least_angles;
  for (std::size_t t = 0; t < quality.size(); t += 2) { least = std::min(least, quality[t]); least_angles.push_back(quality[t]); }
  std::sort(least_angles.begin(), least_angles.end());
  CHECK(least > 0);
  const Operation sigma = must(s, "expand_labelling", {{"labelling", made["tissue"]}, {"values", h.sigma}, {"unit", "S/m"}});
  if (!sigma.applied()) return {};
  if (print)
    std::printf("  tetrahedra, %s, %.2f mm: %lld vertices, %lld tetrahedra, mesh %.1f s; least dihedral angle %.2f (1st percentile %.2f); %s\n", h.name, spacing,
                static_cast<long long>(mesh->cells(0).value_or(-1)), static_cast<long long>(mesh->cells(3).value_or(-1)), mesh_seconds, least,
                least_angles[least_angles.size() / 100], mesh->name().c_str());
  const Eigen::MatrixXd electrodes = cap(60, outer), coils = cap(60, outer + 15);
  const std::string e_points = points_of(s, electrodes, "electrodes"), c_points = points_of(s, coils, "magnetometers");
  std::vector<Result> out;
  for (const Json& source : sources)
  for (const auto& [dipole_name, dipole] : h.dipoles) {
    const auto t1 = Clock::now();
    Json arguments = {{"manifold", made["mesh"]}, {"conductivity", sigma.arguments["made"]["values"]}, {"dipole_position", {dipole(0), dipole(1), dipole(2)}},
                      {"dipole_moment", {kMoment(0), kMoment(1), kMoment(2)}}, {"tolerance", 1e-10}, {"max_iterations", 20000}};
    arguments.update(source);
    const Operation solve = must(s, "volume_conduction", arguments);
    if (!solve.applied()) return out;
    const double solve_seconds = since(t1);
    const Json m = solve.arguments["made"];
    const auto t2 = Clock::now();
    const Operation read = must(s, "volume_read_points", {{"field", m["potential"]}, {"points", e_points}, {"outside_distance", 1.0}});   // electrodes on a faceted scalp: read at the nearest point
    Json bs = {{"current", m["volume_current"]}, {"points", c_points}, {"permeability", 1.2566370614359173e-6},
               {"dipole_position", {dipole(0), dipole(1), dipole(2)}}, {"dipole_moment", {kMoment(0), kMoment(1), kMoment(2)}}};
    if (m.contains("correction_current")) {   // the subtraction: the correction's currents and the unbounded dipole's through the interfaces
      bs["current"] = m["correction_current"];
      bs["conductivity"] = sigma.arguments["made"]["values"];
    }
    const Operation field = must(s, "volume_biot_savart", bs);
    if (!read.applied() || !field.applied()) return out;
    const double field_seconds = since(t2);
    const std::vector<double> v = reals(s.object(read.arguments["made"]["values"].get<std::string>()));
    const std::vector<double> B = reals(s.object(field.arguments["made"]["magnetic"].get<std::string>()));
    Eigen::VectorXd ours_v(60), ours_b(60), want_v, want_b;
    for (int k = 0; k < 60; ++k) {
      ours_v(k) = v[static_cast<std::size_t>(k)];
      ours_b(k) = Eigen::Vector3d(B[3 * k], B[3 * k + 1], B[3 * k + 2]).dot(coils.row(k).normalized());
    }
    references(h, dipole, dipole_name, electrodes, coils, want_v, want_b);
    const Result r = compare(ours_v, want_v, ours_b, want_b);
    out.push_back(r);
    if (print)
      std::printf("    %s dipole: EEG %.2f%% (correlation %.5f), MEG %.2f%%; assembly and solve %.1f s (%s); reads and Biot-Savart %.1f s; peak memory %.2f GB\n", dipole_name,
                  100 * r.eeg, r.eeg_correlation, 100 * r.meg, solve_seconds, s.object(m["potential"].get<std::string>())->name().c_str(), field_seconds, peak_gigabytes());
    std::fflush(stdout);
  }
  return out;
}

// THE LATTICE'S CUT CELLS (lattice_conduction, mixing cut_cell)
std::vector<Result> run_lattice(const Head& h, double spacing, int supersampling) {
  Session s;
  const auto surfaces = spheres(s, h);
  const double outer = h.radii.back();
  const auto volume = lattice(s, outer + 15 + 4, spacing);   // the lattice holds the magnetometers (its Biot-Savart is read on it)
  const auto t0 = Clock::now();
  const Operation fill = must(s, "lattice_fill", {{"volume", volume->id()}, {"surfaces", surfaces}, {"supersampling", 2}});
  if (!fill.applied()) return {};
  std::vector<std::string> inside;
  for (std::size_t k = 0; k < h.radii.size(); ++k) inside.push_back(fill.arguments["made"]["inside_" + std::to_string(k)].get<std::string>());
  std::vector<double> sigma = h.sigma;
  sigma.push_back(0.0);
  std::printf("  lattice cut cells, %s, %.2f mm (%lld points, supersampling %d): fill %.1f s\n", h.name, spacing, static_cast<long long>(volume->cells(0).value_or(-1)), supersampling,
              since(t0));
  const Eigen::MatrixXd electrodes = cap(60, outer), coils = cap(60, outer + 15);
  const std::string e_points = points_of(s, electrodes, "electrodes"), c_points = points_of(s, coils, "magnetometers");
  std::vector<Result> out;
  for (const auto& [dipole_name, dipole] : h.dipoles) {
    const auto t1 = Clock::now();
    const Operation solve = must(s, "lattice_conduction", {{"volume", volume->id()}, {"inside", inside}, {"conductivity", sigma}, {"mixing", "cut_cell"}, {"surfaces", surfaces},
                                                           {"supersampling", supersampling}, {"dipole_position", {dipole(0), dipole(1), dipole(2)}},
                                                           {"dipole_moment", {kMoment(0), kMoment(1), kMoment(2)}}, {"tolerance", 1e-9}, {"max_iterations", 20000}});
    if (!solve.applied()) return out;
    const double solve_seconds = since(t1);
    const Json m = solve.arguments["made"];
    const auto t2 = Clock::now();
    const Operation bs = must(s, "lattice_biot_savart", {{"current", m["current"]}, {"permeability", 1.2566370614359173e-6}});
    const Operation phi = must(s, "lattice_read_points", {{"field", m["potential"]}, {"measure", "point"}, {"points", e_points}});
    const Operation b = must(s, "lattice_read_points", {{"field", bs.arguments["made"]["magnetic"]}, {"measure", "face"}, {"points", c_points}});
    if (!bs.applied() || !phi.applied() || !b.applied()) return out;
    const double field_seconds = since(t2);
    const auto v = reals(s.object(phi.arguments["made"]["values"].get<std::string>()));
    const auto bvec = reals(s.object(b.arguments["made"]["values"].get<std::string>()));
    Eigen::VectorXd ours_v(60), ours_b(60), want_v, want_b;
    for (int k = 0; k < 60; ++k) {
      ours_v(k) = v[static_cast<std::size_t>(k)];
      ours_b(k) = Eigen::Vector3d(bvec[3 * k], bvec[3 * k + 1], bvec[3 * k + 2]).dot(coils.row(k).normalized());
    }
    references(h, dipole, dipole_name, electrodes, coils, want_v, want_b);
    const Result r = compare(ours_v, want_v, ours_b, want_b);
    out.push_back(r);
    std::printf("    %s dipole: EEG %.2f%% (correlation %.5f), MEG %.2f%%; star and solve %.1f s (%s); Biot-Savart and reads %.1f s; peak memory %.2f GB\n", dipole_name, 100 * r.eeg,
                r.eeg_correlation, 100 * r.meg, solve_seconds, s.object(m["potential"].get<std::string>())->name().c_str(), field_seconds, peak_gigabytes());
  }
  return out;
}

}  // namespace

int main() {
  if (const char* given = std::getenv("NXR_CONDUCTION_CASE")) {   // one configuration, by hand: method,shells,spacing[,snap or supersampling]
    char method[32] = {0};
    int shells = 0;
    double spacing = 0, extra = 0;
    const int read = std::sscanf(given, "%31[^,],%d,%lf,%lf", method, &shells, &spacing, &extra);
    if (read < 3) { std::printf("NXR_CONDUCTION_CASE is method,shells,spacing[,snap|supersampling]\n"); return 1; }
    std::vector<Json> sources{Json::object()};
    if (const char* given_sources = std::getenv("NXR_DIPOLE_SOURCE")) {
      sources.clear();
      for (const auto& w : words_of(given_sources)) sources.push_back(source_arguments(w));
    }
    if (std::strcmp(method, "tetrahedra") == 0) run_tetrahedra(head(shells), spacing, read == 4 ? extra : 0.2, true, sources);
    else run_lattice(head(shells), spacing, read == 4 ? static_cast<int>(extra) : 2);
    return failures == 0 ? 0 : 1;
  }
  // the test's own cases: the tetrahedra at 2 mm, both heads, the deep dipole and the superficial, with the default source (saint_venant); on three shells
  // also partial_integration, multipolar_venant and subtraction (#442: the comparison's numbers are each case's, these bounds a margin above them)
  for (const int shells : {3, 4}) {
    std::vector<Json> sources{Json::object()};
    if (shells == 3) for (const char* name : {"partial_integration", "multipolar_venant", "subtraction"}) sources.push_back(Json{{"source", name}});
    const std::vector<Result> r = run_tetrahedra(head(shells), 2.0, 0.2, true, sources);
    CHECK(r.size() == 2 * sources.size());
    for (std::size_t k = 0; k < r.size(); ++k) {
      const std::string source = sources[k / 2].value("source", "saint_venant");
      const double eeg_bound = source == "partial_integration" ? 0.03 : source == "subtraction" ? 0.01 : 0.005;
      CHECK(r[k].eeg < eeg_bound && r[k].eeg_correlation > 0.999 && r[k].meg < 0.001);
      if (!(r[k].eeg < eeg_bound && r[k].meg < 0.001)) std::printf("  over the bounds: %s, case %zu\n", source.c_str(), k);
    }
  }
  // ids derived; refusals
  {
    Session s;
    const Head h = head(3);
    const auto surfaces = spheres(s, h);
    const auto volume = lattice(s, 90, 6.0);
    const Json a = {{"volume", volume->id()}, {"surfaces", surfaces}, {"snap", 0.2}, {"outside", "drop"}};
    const Operation first = must(s, "lattice_tetrahedra", a);
    CHECK(must(s, "lattice_tetrahedra", a).arguments["made"] == first.arguments["made"]);
    Json no_snap = a;
    no_snap.erase("snap");
    CHECK(!s.run("lattice_tetrahedra", no_snap).applied());
    Json big_snap = a;
    big_snap["snap"] = 0.6;
    CHECK(!s.run("lattice_tetrahedra", big_snap).applied());
    Json no_outside = a;
    no_outside.erase("outside");
    CHECK(!s.run("lattice_tetrahedra", no_outside).applied());
    const Json made = first.arguments["made"];
    CHECK(!s.run("expand_labelling", {{"labelling", made["tissue"]}, {"values", {0.33}}, {"unit", "S/m"}}).applied());   // fewer values than codes
    const Operation sigma = must(s, "expand_labelling", {{"labelling", made["tissue"]}, {"values", h.sigma}, {"unit", "S/m"}});
    CHECK(!s.run("volume_conduction", {{"manifold", made["mesh"]}, {"conductivity", sigma.arguments["made"]["values"]}, {"dipole_position", {500, 0, 0}},
                                       {"dipole_moment", {1e-8, 0, 0}}, {"tolerance", 1e-8}, {"max_iterations", 100}}).applied());   // the dipole outside the mesh
    CHECK(!s.run("volume_conduction", {{"manifold", made["mesh"]}, {"conductivity", sigma.arguments["made"]["values"]}}).applied());
    CHECK(!s.run("volume_conduction", {{"manifold", made["mesh"]}, {"conductivity", sigma.arguments["made"]["values"]}, {"dipole_position", {18, -9, 41}},
                                       {"dipole_moment", {1e-8, 0, 0}}, {"tolerance", 1e-8}, {"max_iterations", 100}, {"source", "monopole"}}).applied());   // no such source model
    CHECK(!s.run("volume_conduction", {{"manifold", made["mesh"]}, {"conductivity", sigma.arguments["made"]["values"]}, {"dipole_position", {18, -9, 41}},
                                       {"dipole_moment", {1e-8, 0, 0}}, {"tolerance", 1e-8}, {"max_iterations", 100}, {"source", "saint_venant"},
                                       {"reference_length", -1}}).applied());   // a reference length not above 0
  }
  if (failures == 0) std::printf("PASS test_volume_conduction_operations\n");
  else std::printf("FAIL test_volume_conduction_operations (%d)\n", failures);
  return failures == 0 ? 0 : 1;
}
