// THE FORWARD MODEL'S NAMED FORMULAS AS STORED OPERATORS OF DECLARED FORM (the operations library's L-M30 dipole_unbounded, L-M31 sarvas, L-M32
// multishell_sphere, L-M33 biot_savart, L-M34 geselowitz, L-E09 conduction_solve): each is made as a FUNCTION operator (its form, its parameters, its arrays
// by role; no gain matrix), stored by the session and read back from a fresh open with the same form, library row, parameters and arrays. The closed forms
// are then realised from what was read back (nxr/meeg/kernels/forward.h) and give the gains the original parameters give, value for value. Synthetic only.
#include <unistd.h>

#include <cmath>
#include <cstring>
#include <filesystem>

#include <Eigen/Dense>

#include "check.h"
#include "nxr/io/classes/classes.h"
#include "nxr/io/task/commands.h"
#include "nxr/meeg/kernels/forward.h"
#include "nxr/session/session.h"

namespace cl = nxr::io::classes;
namespace fs = std::filesystem;
using nxr::io::Json;

namespace {
std::vector<double> doubles_of(const std::shared_ptr<const cl::ArraySource>& a) {
  const auto bytes = a->read();
  std::vector<double> out(bytes.size() / sizeof(double));
  std::memcpy(out.data(), bytes.data(), bytes.size());
  return out;
}
Eigen::MatrixXd rows3(const std::vector<double>& v) {
  Eigen::MatrixXd m(static_cast<Eigen::Index>(v.size() / 3), 3);
  for (Eigen::Index r = 0; r < m.rows(); ++r)
    for (int c = 0; c < 3; ++c) m(r, c) = v[static_cast<std::size_t>(3 * r + c)];
  return m;
}
// a gain from the parameters and arrays of a stored function operator of form sarvas, multishell_sphere or dipole_unbounded (the realisation on demand)
Eigen::MatrixXd realise(const std::shared_ptr<cl::Operator>& op, const Eigen::MatrixXd& sources, const Eigen::MatrixXd& points) {
  const Json p = op->row().value("params_json", Json());
  const std::string form = op->form();
  if (form == "dipole_unbounded") return nxr::meeg::unboundedPotentialGain(sources, points, p["conductivity"].get<double>());
  nxr::meeg::Coils coils;
  coils.position = points;
  coils.orientation = rows3(doubles_of(op->array("orientation")));
  const auto weight = doubles_of(op->array("weight"));
  coils.weight = Eigen::Map<const Eigen::VectorXd>(weight.data(), static_cast<Eigen::Index>(weight.size()));
  for (std::size_t k = 0; k < weight.size(); ++k) coils.channel.push_back(static_cast<int>(k));
  coils.channels = static_cast<int>(weight.size());
  const Eigen::Vector3d centre(p["centre"][0].get<double>(), p["centre"][1].get<double>(), p["centre"][2].get<double>());
  if (form == "sarvas") {
    nxr::meeg::SarvasOptions o;
    o.permeability = p["permeability"].get<double>();
    return nxr::meeg::sarvasGain(sources, coils, centre, o);
  }
  nxr::meeg::EegSphereOptions o;
  const auto radius = p["radius"].get<std::vector<double>>(), sigma = p["conductivity"].get<std::vector<double>>();
  o.radius = Eigen::Map<const Eigen::VectorXd>(radius.data(), static_cast<Eigen::Index>(radius.size()));
  o.conductivity = Eigen::Map<const Eigen::VectorXd>(sigma.data(), static_cast<Eigen::Index>(sigma.size()));
  o.approximation = nxr::meeg::EegApproximation::Series;
  o.seriesTerms = p["terms"].get<int>();
  return nxr::meeg::eegSphereGain(sources, coils, centre, o);
}
}  // namespace

int main() {
  const char* tmp = std::getenv("TMPDIR");
  const fs::path root = fs::path(tmp ? tmp : fs::temp_directory_path().string()) / ("nxr_test_stored_forward_forms_" + std::to_string(::getpid()));
  fs::remove_all(root);
  struct Cleanup { fs::path p; ~Cleanup() { fs::remove_all(p); } } cleanup{root};
  const std::string ds = (root / "scratch").string();
  nxr::io::task::create_dataset({.dataset = ds, .created_by = "test_stored_forward_forms"});
  nxr::io::task::create_subject({.dataset = ds, .name = "S1", .created_by = "test_stored_forward_forms"});

  // two sources inside a sphere of radius 0.09 m about the centre, four sensor points outside it (on it, for the electrodes)
  const Eigen::Vector3d centre(0.001, -0.002, 0.04);
  const std::vector<double> source_positions = {0.01, 0.02, 0.07, -0.03, 0.01, 0.05};
  std::vector<double> sensor_positions, orientations;
  const double directions[4][3] = {{0.3, 0.2, 0.93}, {-0.6, 0.1, 0.79}, {0.1, -0.7, 0.71}, {0.8, 0.5, 0.33}};
  for (const auto& d : directions) {
    const Eigen::Vector3d u = Eigen::Vector3d(d[0], d[1], d[2]).normalized();
    for (int a = 0; a < 3; ++a) sensor_positions.push_back(centre(a) + 0.09 * u(a));
    for (int a = 0; a < 3; ++a) orientations.push_back(u(a));
  }
  const auto sources = cl::Manifold::points(cl::memory_source(source_positions, {2, 3}), "sources", Json{{"name", "scs"}, {"unit", "m"}});
  const auto sensors = cl::Manifold::points(cl::memory_source(sensor_positions, {4, 3}), "sensors", Json{{"name", "scs"}, {"unit", "m"}});
  const Eigen::MatrixXd S = rows3(source_positions), P = rows3(sensor_positions);
  const Json c3 = Json::array({centre(0), centre(1), centre(2)});
  const auto weights = [] { return cl::memory_source(std::vector<double>{1, 1, 1, 1}, {4}); };
  const auto volume = cl::Manifold::volume({6, 5, 4}, {2, 0, 0, -6, 0, 2, 0, -5, 0, 0, 2, -4, 0, 0, 0, 1}, {"i", "j", "k"}, "lattice");

  const std::vector<std::shared_ptr<cl::Operator>> made = {
      cl::Operator::function("dipole_unbounded", sources, sensors, Json{{"conductivity", 0.33}}, {}, "dipole unbounded", "0", "0"),
      cl::Operator::function("sarvas", sources, sensors, Json{{"centre", c3}, {"permeability", 1.2566370614359173e-6}},
                             {{"orientation", cl::memory_source(orientations, {4, 3})}, {"weight", weights()}}, "sarvas", "0", "0"),
      cl::Operator::function("multishell_sphere", sources, sensors,
                             Json{{"centre", c3}, {"radius", {0.88, 0.93, 1.0}}, {"conductivity", {0.33, 0.0042, 0.33}}, {"terms", 120}},
                             {{"orientation", cl::memory_source(orientations, {4, 3})}, {"weight", weights()}}, "multishell sphere", "0", "0"),
      cl::Operator::function("biot_savart", volume, volume, Json{{"permeability", 1.2566370614359173e-6}}, {}, "biot savart", "1", "2"),
      cl::Operator::function("geselowitz", sources, sensors, Json{{"conductivity", {0.33, 0.0042, 0.33, 0.0}}}, {}, "geselowitz", "0", "0"),
      cl::Operator::function("conduction_solve", volume, volume, Json{{"conductivity", {0.33, 0.0042, 0.33, 0.0}}, {"tolerance", 1e-8}}, {}, "conduction solve", "0", "0"),
  };
  const std::vector<std::string> rows = {"L-M30", "L-M31", "L-M32", "L-M33", "L-M34", "L-E09"};
  std::vector<Eigen::MatrixXd> before;
  for (std::size_t k = 0; k < 3; ++k) before.push_back(realise(made[k], S, P));

  nxr::session::Session session;
  CHECK(session.run("open_subject", {{"dataset", ds}, {"subject", "S1"}}).applied());
  for (std::size_t k = 0; k < made.size(); ++k) {
    CHECK(made[k]->property("library") == rows[k]);
    session.put_made(made[k]);
    const auto stored = session.run("store", {{"id", made[k]->id()}, {"name", made[k]->name()}});
    CHECK(stored.applied());
    if (!stored.applied()) std::printf("  %s: %s\n", made[k]->name().c_str(), stored.result.c_str());
  }

  auto again = cl::Dataset::open(ds)->subject("S1");
  for (std::size_t k = 0; k < made.size(); ++k) {
    const auto back = again->operator_(made[k]->name());
    CHECK(back && back->id() == made[k]->id() && back->form() == made[k]->form() && back->property("library") == rows[k]);
    CHECK(back->row().value("params_json", Json()) == made[k]->row().value("params_json", Json()));
    if (k < 3) {   // the closed forms realised from what was read back: the same gains
      const Eigen::MatrixXd after = realise(back, S, P);
      CHECK(after.rows() == before[k].rows() && (after - before[k]).cwiseAbs().maxCoeff() == 0.0);
    }
  }
  return nxrtest::finish("test_stored_forward_forms");
}
