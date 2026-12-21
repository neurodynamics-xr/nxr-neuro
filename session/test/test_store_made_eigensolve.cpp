// STORING WHAT THE SESSION'S EIGENSOLVE MAKES (#400), synthetic only: the made line, eigenvalues, kinds, triangulation and the eigenvectors operator (on the cells 0+1+2 of the
// triangulation) are each stored in the order of their roles, and each is applied. The stored triangulation states its edges and faces (the f-vector the operator's rows are checked
// against). A surface stored from arrays states its edge count too.
#include <unistd.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>

#include "check.h"
#include "mesh_helpers.h"
#include "nxr/io/classes/classes.h"
#include "nxr/io/task/commands.h"
#include "nxr/session/session.h"

namespace cl = nxr::io::classes;
namespace fs = std::filesystem;
using nxr::io::Json;
using nxr::session::Session;

int main() {
  const char* tmp = std::getenv("TMPDIR");
  const fs::path root = fs::path(tmp ? tmp : fs::temp_directory_path().string()) / ("nxr_test_store_made_eigensolve_" + std::to_string(::getpid()));
  fs::remove_all(root);
  struct Cleanup { fs::path p; ~Cleanup() { fs::remove_all(p); } } cleanup{root};
  const std::string ds = (root / "scratch").string();
  nxr::io::task::create_dataset({.dataset = ds, .created_by = "test_store_made_eigensolve"});
  nxr::io::task::create_subject({.dataset = ds, .name = "S1", .created_by = "test_store_made_eigensolve"});
  Session session;
  CHECK(session.run("open_subject", {{"dataset", ds}, {"subject", "S1"}}).applied());

  std::vector<double> V;
  std::vector<std::int32_t> F;
  icosphere(1, V, F, 10.0);
  const auto n = static_cast<std::int64_t>(V.size() / 3), m = static_cast<std::int64_t>(F.size() / 3), edges = n + m - 2;   // Euler: a sphere
  const auto surface = cl::Manifold::surface(cl::memory_source(std::vector<double>(V), {n, 3}), cl::memory_source(std::vector<std::int32_t>(F), {m, 3}), "ball", nullptr, Json(),
                                             Json{{"name", "scs"}, {"unit", "mm"}});
  session.put_made(surface);
  const auto solve = session.run("eigensolve", {{"surface", surface->id()}, {"modes", 6}});
  CHECK(solve.applied());
  if (!solve.applied()) std::printf("  %s\n", solve.result.c_str());
  {   // the made eigenvectors operator carries the producer record the eigensolve fills (#402): the solved spectrum's ends, lambda = mu^2, so the made modes read their largest eigenvalue from it
    const auto op = std::dynamic_pointer_cast<cl::Operator>(session.object(solve.arguments["made"]["eigenvectors"].get<std::string>()));
    const auto line = std::dynamic_pointer_cast<cl::Manifold>(session.object(solve.arguments["made"]["line"].get<std::string>()));
    CHECK(op && line);
    if (op && line) {
      const Json record = op->property("producer");
      CHECK(record.is_object() && record["eigenvalue_range"]["largest"].is_number() && record["eigenvalue_range"]["smallest"].is_number());
      const auto bytes = line->array("positions")->read();
      std::vector<double> mu(bytes.size() / sizeof(double));
      std::memcpy(mu.data(), bytes.data(), bytes.size());
      const auto ends = std::minmax_element(mu.begin(), mu.end(), [](double x, double y) { return std::abs(x) < std::abs(y); });
      std::printf("  made modes: %zu, lambda from %g to %g, record %s\n", mu.size(), *ends.first * *ends.first, *ends.second * *ends.second, record.dump().c_str());
      CHECK(mu.size() >= 2 && record["eigenvalue_range"]["largest"].get<double>() == *ends.second * *ends.second && record["eigenvalue_range"]["smallest"].get<double>() == *ends.first * *ends.first);
      const cl::Eigenmodes modes("hodgeDirac__ball", op, surface);
      CHECK(modes.largest_eigenvalue() == *ends.second * *ends.second);   // from the record: no array read
    }
  }
  for (const char* role : {"line", "eigenvalues", "kinds", "triangulation", "eigenvectors"}) {
    const auto stored = session.run("store", {{"id", solve.arguments["made"][role].get<std::string>()}});
    if (!stored.applied()) std::printf("  %s: %s\n", role, stored.result.c_str());
    CHECK(stored.applied());
  }
  const auto subject = cl::Dataset::open(ds)->subject("S1");
  const auto triangulation = subject->manifold("ball_intrinsic");
  CHECK(triangulation != nullptr);
  if (triangulation) CHECK(triangulation->property("n_edges") == edges && triangulation->property("n_faces") == m);
  return nxrtest::finish("test_store_made_eigensolve");
}
