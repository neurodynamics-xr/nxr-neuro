// A COMPONENT OF A STORED SURFACE (a hemisphere of a cortex) READ THROUGH THE OBJECT INTERFACE, synthetic only: two icospheres, the second moved along x, stored
// as one surface with its two hemispheres as components (`store` with `left_vertices`). The component is a manifold whose properties say what it is
// (`n_vertices`, `n_faces`, `from_index`, `component_of`), and its arrays are its own: `positions` its vertices (the rows [from_index, from_index + n_vertices) of
// the union's), `faces` the faces lying wholly in them, numbered from 0. The union reads back whole. A manifold made ON a component (a made surface keeping the
// component's arrays) stores and reads back the same way. A component's faces are read only when their values are asked for (its shape is its rows').
#include <unistd.h>

#include <cmath>
#include <cstring>
#include <filesystem>

#include "check.h"
#include "mesh_helpers.h"
#include "nxr/io/classes/classes.h"
#include "nxr/io/task/commands.h"
#include "nxr/session/session.h"

namespace cl = nxr::io::classes;
namespace ss = nxr::session;
namespace fs = std::filesystem;
using nxr::io::Json;

namespace {
template <class T>
std::vector<T> read_all(const std::shared_ptr<const cl::ArraySource>& source) {
  const auto bytes = source->read();
  std::vector<T> out(bytes.size() / sizeof(T));
  std::memcpy(out.data(), bytes.data(), bytes.size());
  return out;
}
}  // namespace

int main() {
  const char* tmp = std::getenv("TMPDIR");
  const fs::path root = fs::path(tmp ? tmp : fs::temp_directory_path().string()) / ("nxr_test_component_arrays_" + std::to_string(::getpid()));
  fs::remove_all(root);
  struct Cleanup { fs::path p; ~Cleanup() { fs::remove_all(p); } } cleanup{root};
  const std::string ds = (root / "scratch").string();
  nxr::io::task::create_dataset({.dataset = ds, .created_by = "test_component_arrays"});
  nxr::io::task::create_subject({.dataset = ds, .name = "S1", .created_by = "test_component_arrays"});

  std::vector<double> W;
  std::vector<std::int32_t> G;
  icosphere(2, W, G);
  const std::vector<double> left = W;
  const std::vector<std::int32_t> left_faces = G;
  const auto half = static_cast<std::int32_t>(W.size() / 3);
  for (std::size_t k = 0, end = W.size(); k < end; k += 3) W.insert(W.end(), {W[k] + 3.0, W[k + 1] * 1.5, W[k + 2]});   // the right: moved and stretched
  for (std::size_t k = 0, end = G.size(); k < end; ++k) G.push_back(G[k] + half);
  const auto n = static_cast<std::int64_t>(W.size() / 3), m = static_cast<std::int64_t>(G.size() / 3), nh = n / 2, mh = m / 2;

  ss::Session session;
  CHECK(session.run("open_subject", {{"dataset", ds}, {"subject", "S1"}}).applied());
  auto cortex = cl::Manifold::surface(cl::memory_source(W, {n, 3}), cl::memory_source(G, {m, 3}), "cortex", nullptr, Json(), Json{{"name", "scs"}, {"unit", "mm"}});
  session.put_made(cortex);
  const auto done = session.run("store", {{"id", cortex->id()}, {"primary", true}, {"left_vertices", nh}});
  CHECK(done.applied());
  if (!done.applied()) std::printf("  %s\n", done.result.c_str());
  auto fresh = cl::Dataset::open(ds)->subject("S1");
  const auto union_back = fresh->manifold("cortex");
  CHECK(union_back && union_back->array("positions")->shape() == (std::vector<std::int64_t>{n, 3}) && union_back->array("faces")->shape() == (std::vector<std::int64_t>{m, 3}));

  for (int k = 0; k < 2; ++k) {
    const auto part = fresh->manifold(std::string("cortex_") + std::to_string(k + 1));
    CHECK(part != nullptr);
    if (!part) continue;
    // what the component says it is
    CHECK(part->property("n_vertices") == nh && part->property("n_faces") == mh && part->property("from_index") == k * nh);
    CHECK(std::get<std::shared_ptr<cl::Manifold>>(part->relation("component_of"))->id() == union_back->id());
    // and its arrays say the same: its own rows, its faces from 0
    const auto positions = part->array("positions"), faces = part->array("faces");
    CHECK(positions->shape() == (std::vector<std::int64_t>{nh, 3}));
    CHECK(faces->shape() == (std::vector<std::int64_t>{mh, 3}));
    CHECK(!faces->in_memory());   // its shape from the component's rows: nothing read until its values are asked for (listing a subject reads no array)
    if (positions->shape() != std::vector<std::int64_t>{nh, 3} || faces->shape() != std::vector<std::int64_t>{mh, 3}) continue;
    const auto p = read_all<double>(positions);
    const auto f = read_all<std::int32_t>(faces);
    CHECK(std::vector<double>(W.begin() + 3 * k * nh, W.begin() + 3 * (k + 1) * nh) == p);
    CHECK(f == left_faces);   // each hemisphere's faces are the icosphere's own, from 0
    // a region read of the component's rows is the same rows
    const auto region = positions->read({2, 0}, {5, 3});
    CHECK(region.size() == 3 * 3 * sizeof(double) && std::memcmp(region.data(), p.data() + 6, region.size()) == 0);
  }
  (void)left;
  return nxrtest::finish("test_component_arrays");
}
