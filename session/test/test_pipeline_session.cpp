// A PIPELINE RUN BY THE SESSION (nxr/session/pipeline.h). Synthetic: an ellipsoid (an icosphere of three axes) stored as a subject's surface, its intrinsic triangulation made by the
// runner on a second subject to compare with, then:
//   1. `eigensolve` run by the session: its outputs kept in the subject's store under the definition's names, made by their derivations; the same
//      eigenvalues and eigenvectors (each up to its sign) as the runner's solve of the same surface on another subject;
//   2. run again: every step found by its derivation, nothing computed, the same objects;
//   3. other parameters: a new derivation, computed again;
//   4. refused before anything runs: a pipeline with a chunk loop, a step the session does not realise, a parameter the pipeline lacks, an input missing.
#include <unistd.h>

#include <cmath>
#include <cstring>
#include <filesystem>

#include "check.h"
#include "mesh_helpers.h"
#include "nxr/io.h"
#include "nxr/io/classes/classes.h"
#include "nxr/io/task/commands.h"
#include "nxr/io/task/handle.h"
#include "nxr/session/pipeline.h"
#include "run_definition.h"

namespace fs = std::filesystem;
namespace cl = nxr::io::classes;
using nxr::io::Json;

namespace {
std::vector<double> doubles(const cl::ArraySource& a) {
  const auto bytes = a.read();
  std::vector<double> out(static_cast<std::size_t>(a.size()));
  for (std::size_t k = 0; k < out.size(); ++k) {
    if (a.dtype() == "float64") std::memcpy(&out[k], bytes.data() + 8 * k, 8);
    else { float f; std::memcpy(&f, bytes.data() + 4 * k, 4); out[k] = f; }
  }
  return out;
}
std::vector<std::int32_t> ints_of(const cl::ArraySource& a) {
  const auto bytes = a.read();
  std::vector<std::int32_t> out(static_cast<std::size_t>(a.size()));
  for (std::size_t k = 0; k < out.size(); ++k) {
    if (a.dtype() == "int64") { std::int64_t v; std::memcpy(&v, bytes.data() + 8 * k, 8); out[k] = static_cast<std::int32_t>(v); }
    else std::memcpy(&out[k], bytes.data() + 4 * k, 4);
  }
  return out;
}
template <class F>
bool refused(F f) {
  try { f(); } catch (const std::exception& e) { std::printf("  refused: %s\n", e.what()); return true; }
  return false;
}
}  // namespace

int main() {
  const char* tmp = std::getenv("TMPDIR");
  const fs::path root = fs::path(tmp ? tmp : fs::temp_directory_path().string()) / ("nxr_test_pipeline_session_" + std::to_string(::getpid()));
  fs::remove_all(root);
  struct Cleanup { fs::path p; ~Cleanup() { fs::remove_all(p); } } cleanup{root};

  std::vector<double> V;
  std::vector<std::int32_t> F;
  icosphere(2, V, F);
  for (std::size_t k = 0; k < V.size(); k += 3) { V[k] *= 1.4; V[k + 1] *= 0.8; }   // an ellipsoid of three axes: no repeated eigenvalue (a sphere's modes are any basis of each eigenspace)
  const fs::path folder = root / "demo";
  nxr::io::task::create_dataset({.dataset = folder.string(), .created_by = "test_pipeline_session"});
  for (const char* name : {"S1", "S2"}) {
    nxr::io::task::create_subject({.dataset = folder.string(), .name = name, .created_by = "test_pipeline_session"});
    nxr::io::task::Lease lease = nxr::io::task::open_writing(folder.string(), std::string(name));
    nxr::io::DatasetWriter& ds = *lease;
    {
      nxr::io::SubjectWriter s = nxr::io::SubjectWriter::open(ds, name);
      s.compose([&] { nxr::io::add_surface(s, nxr::io::SurfaceOptions{.name = "sphere"}, V, F); });
    }
    if (std::string(name) == "S2") {   // the runner's triangulation and solve, to compare with; S1's are the session's (eigensolve makes its intrinsic input first)
      nxr::io::SubjectWriter s = nxr::io::SubjectWriter::open(ds, name);
      nxrtest::run_definition(ds, s, "intrinsic", Json{{"surface", "sphere"}});
      nxrtest::run_definition(ds, s, "eigensolve", Json{{"surface", "sphere"}, {"modes", 10}});
    }
  }

  const auto dataset = cl::Dataset::open(folder);
  const auto s1 = dataset->subject("S1");

  // 1. run by the session
  const nxr::session::PipelineRun first = nxr::session::run_pipeline(s1, "eigensolve", Json{{"surface", "sphere"}, {"modes", 10}});
  CHECK(first.computed == std::vector<std::string>{"geometry.hodge_dirac_eigensolve"} && first.found.empty());
  {   // its intrinsic input was made first by the session (`made_by`): the same cells and edge lengths as the runner's, made by L-M05 with its options
    const auto s2 = cl::Dataset::open(folder)->subject("S2");
    const auto again = cl::Dataset::open(folder)->subject("S1");
    const auto mine = again->manifold("sphere_intrinsic"), theirs = s2->manifold("sphere_intrinsic");
    CHECK(ints_of(*mine->array("faces")) == ints_of(*theirs->array("faces")));
    const auto ml = doubles(*again->field("sphere_intrinsic_length")->array("values")), tl = doubles(*s2->field("sphere_intrinsic_length")->array("values"));
    double worst = 0;
    for (std::size_t k = 0; k < std::min(ml.size(), tl.size()); ++k) worst = std::max(worst, std::abs(ml[k] - tl[k]));
    // the runner rounds a surface's positions to float32 before triangulating; the session reads them as stored (precision follows the input)
    CHECK(ml.size() == tl.size() && worst < 1e-6);
    const Json made = mine->derivation();
    CHECK(made.value("operation", std::string()) == "L-M05" && made["parameters"].value("mollify", 0.0) == 1e-6);
    CHECK(again->operator_("sphere_intrinsic_d0")->property("layout") == "csr" || again->operator_("sphere_intrinsic_d0")->form() == "sparse");
    std::printf("  the session's intrinsic triangulation: the runner's faces, edge lengths within %.3g\n", worst);
  }
  CHECK(first.outputs.size() == 4);
  for (const auto& [output, name] : first.names) std::printf("  kept %s as %s\n", output.c_str(), name.c_str());
  {
    const auto again = cl::Dataset::open(folder)->subject("S1");
    const auto eigenvectors = again->operator_(first.names.at("eigenvectors"));
    const auto eigenvalues = again->field(first.names.at("eigenvalues"));
    CHECK(eigenvectors->id() == first.outputs.at("eigenvectors")->id());
    const auto s2 = cl::Dataset::open(folder)->subject("S2");
    const auto by_runner = doubles(*s2->field("hodgeDirac_eigenvalues")->array("values"));
    const auto by_session = doubles(*eigenvalues->array("values"));
    CHECK(by_runner.size() == by_session.size());
    double worst = 0;
    for (std::size_t k = 0; k < std::min(by_runner.size(), by_session.size()); ++k) worst = std::max(worst, std::abs(by_runner[k] - by_session[k]));
    std::printf("  eigenvalues: %zu, the runner's and the session's differ by at most %.3g\n", by_session.size(), worst);
    CHECK(worst < 1e-6 * std::max(1.0, by_runner.back()));   // the runner keeps eigenvalues in float32, the session's make in float64
    const auto rv = doubles(*s2->operator_("hodgeDirac_eigenvectors")->array("values")), sv = doubles(*eigenvectors->array("values"));
    CHECK(rv.size() == sv.size());
    double worst_vector = 0;
    const std::size_t modes = by_session.size();
    for (std::size_t m = 0; m < modes && rv.size() == sv.size(); ++m) {   // each mode up to its sign (row-major [rows x modes])
      double same = 0, flipped = 0;
      for (std::size_t r = m; r < rv.size(); r += modes) { same = std::max(same, std::abs(rv[r] - sv[r])); flipped = std::max(flipped, std::abs(rv[r] + sv[r])); }
      worst_vector = std::max(worst_vector, std::min(same, flipped));
    }
    std::printf("  eigenvectors: %zu values, %s and %s, differ by at most %.3g\n", sv.size(), s2->operator_("hodgeDirac_eigenvectors")->array("values")->dtype().c_str(),
                eigenvectors->array("values")->dtype().c_str(), worst_vector);
    CHECK(worst_vector < 1e-5);
  }

  // 2. run again: found by derivation, nothing computed, the same objects
  const nxr::session::PipelineRun second = nxr::session::run_pipeline(cl::Dataset::open(folder)->subject("S1"), "eigensolve", Json{{"surface", "sphere"}, {"modes", 10}});
  CHECK(second.computed.empty() && second.found == std::vector<std::string>{"geometry.hodge_dirac_eigensolve"});
  for (const auto& [output, object] : first.outputs) CHECK(second.outputs.at(output)->id() == object->id());

  // 3. other parameters: another derivation, computed
  const nxr::session::PipelineRun third = nxr::session::run_pipeline(cl::Dataset::open(folder)->subject("S1"), "eigensolve", Json{{"surface", "sphere"}, {"modes", 8}});
  CHECK(third.computed.size() == 1 && third.outputs.at("eigenvectors")->id() != first.outputs.at("eigenvectors")->id());

  // 4. refusals
  CHECK(refused([&] { nxr::session::run_pipeline(s1, "eigensolve", Json{{"surface", "sphere"}, {"colour", 1}}); }));
  CHECK(refused([&] { nxr::session::run_pipeline(s1, "eigensolve", Json{{"surface", "no such surface"}}); }));
  CHECK(refused([&] { nxr::session::run_pipeline(s1, "psd", Json::object()); }));
  CHECK(refused([&] { nxr::session::run_pipeline(s1, "glue", Json::object()); }));
  CHECK(nxr::session::realised_nodes().count("geometry.hodge_dirac_eigensolve") == 1);

  return nxrtest::finish("test_pipeline_session");
}
