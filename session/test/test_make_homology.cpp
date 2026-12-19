// THE MAKE `homology` (L-ME19, session/src/makes.h): a manifold's Betti numbers asked for, kept as its rows, and a mask's numbers made as a record. Synthetic only.
//   stored      a sphere stored without rows gains them on request, in its package (a fresh open reads them as properties); asked again nothing is computed
//   held        a made surface asked twice: the first request reads its faces, the second reads no array (its rows answer)
//   product     a surface and a line: the factors' numbers multiplied, from their rows or found; kept on the product
//   named edges a triangulation made by exterior_calculus, whose edges the operator d1 names: found with `boundary`, refused without it, with the reason
//   mask        a field on a volume and a threshold: a solid torus (1, 1, 0), a ball (1, 0, 0), a hollow ball (1, 0, 1), as the record's fields; the same make is held
//   refusals    a threshold not stated, a field on no volume, a boundary on a plain surface, a manifold nobody holds
#include <unistd.h>

#include <atomic>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>

#include "nxr/geometry/cell_domains.h"
#include "nxr/io/classes/classes.h"
#include "nxr/io/object_store.h"
#include "nxr/io/task/commands.h"
#include "nxr/session/session.h"

namespace cl = nxr::io::classes;
namespace fs = std::filesystem;
using Json = nxr::io::Json;
using namespace nxr::session;

static int failures = 0;
#define CHECK(c) do { if (!(c)) { std::printf("  CHECK failed: %s @ %s:%d\n", #c, __FILE__, __LINE__); ++failures; } } while (0)

namespace {
// a memory source that counts the reads made of it
class Counting : public cl::ArraySource {
 public:
  Counting(std::shared_ptr<const cl::ArraySource> inner, std::atomic<int>& reads) : inner_(std::move(inner)), reads_(reads) {}
  std::vector<std::int64_t> shape() const override { return inner_->shape(); }
  std::string dtype() const override { return inner_->dtype(); }
  std::vector<std::uint8_t> read(const std::vector<std::int64_t>& start, const std::vector<std::int64_t>& stop) const override {
    ++reads_;
    return inner_->read(start, stop);
  }
  bool in_memory() const override { return true; }
 private:
  std::shared_ptr<const cl::ArraySource> inner_;
  std::atomic<int>& reads_;
};

std::shared_ptr<cl::Manifold> sphere(const std::string& name, std::atomic<int>* reads = nullptr) {
  auto cells = nxr::geometry::domain::icosahedral_subdivision(2);
  const auto V = static_cast<std::int64_t>(cells.points.size() / 3), F = static_cast<std::int64_t>(cells.faces.size() / 3);
  std::shared_ptr<const cl::ArraySource> faces = cl::memory_source(std::vector<std::int32_t>(cells.faces), {F, 3});
  if (reads) faces = std::make_shared<Counting>(faces, *reads);
  return cl::Manifold::surface(cl::memory_source(std::vector<double>(cells.points), {V, 3}), faces, name, nullptr, Json(), Json{{"name", "scs"}, {"unit", "m"}});
}

Json betti_of(const Operation& op) { return Json::parse(op.note)["betti"]; }

// a field of ones on a 9 x 9 x 5 volume where `in(i, j, k)`
std::shared_ptr<cl::Field> mask_field(const std::string& name, const std::function<bool(int, int, int)>& in) {
  auto volume = cl::Manifold::volume({9, 9, 5}, {}, {"i", "j", "k"}, name + " volume");
  std::vector<double> values(9 * 9 * 5, 0.0);
  for (int i = 0; i < 9; ++i)
    for (int j = 0; j < 9; ++j)
      for (int k = 0; k < 5; ++k) values[static_cast<std::size_t>((i * 9 + j) * 5 + k)] = in(i, j, k) ? 1.0 : 0.0;
  return cl::Field::made(volume, cl::memory_source(std::move(values), {9 * 9 * 5}), name, "scalar", "1");
}
double value_of(Session& s, const std::string& id) {
  const auto f = std::dynamic_pointer_cast<cl::Field>(s.object(id));
  const auto bytes = f->array("values")->read();
  double v;
  std::memcpy(&v, bytes.data(), sizeof v);
  return v;
}
}  // namespace

int main() {
  const char* tmp = std::getenv("TMPDIR");
  const fs::path root = fs::path(tmp ? tmp : fs::temp_directory_path().string()) / ("nxr_test_make_homology_" + std::to_string(::getpid()));
  fs::remove_all(root);
  struct Cleanup { fs::path p; ~Cleanup() { fs::remove_all(p); } } cleanup{root};
  const std::string ds = (root / "scratch").string();
  nxr::io::task::create_dataset({.dataset = ds, .created_by = "test_make_homology"});
  nxr::io::task::create_subject({.dataset = ds, .name = "S1", .created_by = "test_make_homology"});

  Session session;
  CHECK(session.run("open_subject", {{"dataset", ds}, {"subject", "S1"}}).applied());

  // ── stored: a sphere stored without rows gains them on request, kept in its package ──
  {
    const auto stored = sphere("stored sphere");
    session.put_made(stored);
    CHECK(session.run("store", {{"id", stored->id()}}).applied() && stored->stored());
    CHECK(stored->property("betti").is_null());
    const Operation first = session.run("homology", {{"manifold", stored->id()}});
    CHECK(first.applied());
    if (!first.applied()) std::printf("  %s\n", first.result.c_str());
    CHECK(first.applied() && betti_of(first) == Json::array({1, 0, 1}) && Json::parse(first.note)["euler_characteristic"] == 2);
    CHECK(stored->property("betti") == Json::array({1, 0, 1}));
    const auto fresh = nxr::io::classes::Dataset::open(ds)->subject("S1")->manifold(stored->id());
    CHECK(fresh->property("betti") == Json::array({1, 0, 1}) && fresh->property("euler_characteristic") == 2);   // a fresh open reads the rows
    {   // the package's own store, read directly: the rows were written there
      std::int64_t found = 0;
      for (const auto& entry : fs::recursive_directory_iterator(root))
        if (entry.path().filename() == "store.sqlite") {
          const auto kept = nxr::io::ObjectStore::open(entry.path(), true).homology(stored->id());
          if (!kept.empty()) { CHECK(kept == (std::vector<std::int64_t>{1, 0, 1})); ++found; }
        }
      CHECK(found == 1);
    }
    const Operation again = session.run("homology", {{"manifold", stored->id()}});
    CHECK(again.applied() && betti_of(again) == Json::array({1, 0, 1}));
    std::printf("  stored sphere: (1, 0, 1) kept in the package, a fresh open reads it, asked again answered from the rows\n");
  }

  // ── held: the second request on a made surface reads no array ──
  {
    std::atomic<int> reads{0};
    const auto made = sphere("counted sphere", &reads);
    session.put_made(made);
    CHECK(made->property("betti").is_null());
    CHECK(session.run("homology", {{"manifold", made->id()}}).applied());
    const int after_first = reads;
    CHECK(after_first > 0 && made->property("betti") == Json::array({1, 0, 1}));
    const Operation again = session.run("homology", {{"manifold", made->id()}});
    CHECK(again.applied() && betti_of(again) == Json::array({1, 0, 1}) && reads == after_first);
    std::printf("  made sphere: %d reads for the first request, %d more for the second\n", after_first, static_cast<int>(reads) - after_first);
  }

  // ── a product: the factors' numbers multiplied, from their rows or found ──
  {
    const auto factor = sphere("product sphere");   // no rows: found
    const auto line = cl::Manifold::line(6, 1.0);    // rows: a path
    session.put_made(factor);
    const auto by = cl::product({factor, line});
    session.put_made(by);
    const Operation op = session.run("homology", {{"manifold", by->id()}});
    CHECK(op.applied() && betti_of(op) == Json::array({1, 0, 1, 0}));
    if (!op.applied()) std::printf("  %s\n", op.result.c_str());
    CHECK(by->property("betti") == Json::array({1, 0, 1, 0}) && by->property("euler_characteristic") == 2);
    std::printf("  sphere x line: (1, 0, 1, 0)\n");
  }

  // ── a triangulation whose edges an operator names ──
  {
    const auto surface = sphere("sphere for the triangulation");
    session.put_made(surface);
    const Operation dec = session.run("exterior_calculus", {{"surface", surface->id()}});
    CHECK(dec.applied());
    if (dec.applied()) {
      const auto mesh = std::dynamic_pointer_cast<cl::Manifold>(session.object(dec.arguments["made"]["triangulation"]));
      const Operation without = session.run("homology", {{"manifold", mesh->id()}});
      CHECK(!without.applied() && without.result.find("boundary") != std::string::npos);
      const Operation wrong = session.run("homology", {{"manifold", mesh->id()}, {"boundary", dec.arguments["made"]["d0"]}});   // d0 is of cells 0 to 1
      CHECK(!wrong.applied() && wrong.result.find("cells 1") != std::string::npos);
      const Operation with = session.run("homology", {{"manifold", mesh->id()}, {"boundary", dec.arguments["made"]["d1"]}});
      CHECK(with.applied() && betti_of(with) == Json::array({1, 0, 1}));
      if (!with.applied()) std::printf("  %s\n", with.result.c_str());
      CHECK(mesh->property("betti") == Json::array({1, 0, 1}));
      std::printf("  intrinsic triangulation: (1, 0, 1) with its d1, refused without: %s\n", without.result.c_str());
    }
  }

  // ── the attribute `intrinsic` (boolean, false unless the maker states it): homology keys on it, never on whether the edges differ from the faces' pairs ──
  {
    const auto surface = sphere("sphere for the attribute");
    session.put_made(surface);
    CHECK(surface->property("intrinsic") == Json(false));
    const Operation dec = session.run("exterior_calculus", {{"surface", surface->id()}});
    CHECK(dec.applied());
    if (dec.applied()) {
      const auto mesh = std::dynamic_pointer_cast<cl::Manifold>(session.object(dec.arguments["made"]["triangulation"]));
      CHECK(mesh->property("intrinsic") == Json(true) && mesh->properties()["intrinsic"] == Json(true));
      // the same faces with named edges in another order: stated intrinsic it asks for a boundary; not stated, it is refused (never guessed intrinsic)
      const auto faces = mesh->array("faces"), edges = mesh->array("edges");
      CHECK(edges->dtype() == "int32");
      const auto bytes = edges->read();
      std::vector<std::int32_t> reversed(bytes.size() / sizeof(std::int32_t));
      std::memcpy(reversed.data(), bytes.data(), bytes.size());
      std::reverse(reversed.begin(), reversed.end());
      const auto positions = mesh->array("positions");
      const auto named = [&](bool intrinsic) {
        return cl::Manifold::surface(positions, faces, intrinsic ? "named intrinsic" : "named plain", nullptr, Json(), Json{{"name", "scs"}, {"unit", "m"}}, "",
                                     cl::memory_source(std::vector<std::int32_t>(reversed), {static_cast<std::int64_t>(reversed.size() / 2), 2}), Json(), intrinsic);
      };
      const auto plain = named(false), stated = named(true);
      CHECK(plain->property("intrinsic") == Json(false) && stated->property("intrinsic") == Json(true));
      session.put_made(plain);
      session.put_made(stated);
      const Operation refused_plain = session.run("homology", {{"manifold", plain->id()}});
      CHECK(!refused_plain.applied() && refused_plain.result.find("intrinsic") != std::string::npos);
      const Operation asks = session.run("homology", {{"manifold", stated->id()}});
      CHECK(!asks.applied() && asks.result.find("boundary") != std::string::npos);
      std::printf("  intrinsic attribute: plain with other edges refused (%s)\n", refused_plain.result.c_str());
    }
  }

  // ── a mask: the voxels of a field above a threshold ──
  {
    const auto torus = mask_field("solid torus", [](int i, int j, int k) {
      const int r = std::max(std::abs(i - 4), std::abs(j - 4));
      return (r == 2 || r == 3) && k >= 1 && k <= 3;
    });
    session.put_made(torus);
    const Operation op = session.run("homology", {{"field", torus->id()}, {"threshold", 0.5}});
    CHECK(op.applied());
    if (!op.applied()) std::printf("  %s\n", op.result.c_str());
    CHECK(op.applied() && betti_of(op) == Json::array({1, 1, 0}));
    if (op.applied()) {
      const Json& made = op.arguments["made"];
      CHECK(value_of(session, made["b0"]) == 1 && value_of(session, made["b1"]) == 1 && value_of(session, made["b2"]) == 0);
      const auto record = std::dynamic_pointer_cast<cl::Manifold>(session.object(made["record"]));
      CHECK(record && record->property("n_vertices") == 1);
      const Operation again = session.run("homology", {{"field", torus->id()}, {"threshold", 0.5}});   // the same make: held, the same ids
      CHECK(again.applied() && again.arguments["made"] == made && betti_of(again) == Json::array({1, 1, 0}));
      const Operation other = session.run("homology", {{"field", torus->id()}, {"threshold", 1.5}});   // nothing above: another id, all zero
      CHECK(other.applied() && other.arguments["made"]["b0"] != made["b0"] && betti_of(other) == Json::array({0, 0, 0}));
    }
    std::printf("  solid torus mask: (1, 1, 0)\n");
    const auto ball = mask_field("ball", [](int i, int j, int k) { return i >= 2 && i <= 6 && j >= 2 && j <= 6 && k >= 1 && k <= 3; });
    session.put_made(ball);
    const Operation ball_op = session.run("homology", {{"field", ball->id()}, {"threshold", 0.0}});
    CHECK(ball_op.applied() && betti_of(ball_op) == Json::array({1, 0, 0}));
    const auto hollow = mask_field("hollow ball", [](int i, int j, int k) { return i >= 2 && i <= 6 && j >= 2 && j <= 6 && k >= 1 && k <= 3 && !(i == 4 && j == 4 && k == 2); });
    session.put_made(hollow);
    const Operation hollow_op = session.run("homology", {{"field", hollow->id()}, {"threshold", 0.5}});
    CHECK(hollow_op.applied() && betti_of(hollow_op) == Json::array({1, 0, 1}));

    // refusals, each with its reason
    const Operation no_threshold = session.run("homology", {{"field", ball->id()}});
    CHECK(!no_threshold.applied() && no_threshold.result.find("threshold") != std::string::npos);
    const auto flat = sphere("surface to carry a field");
    session.put_made(flat);
    const auto on_surface = cl::Field::made(flat, cl::memory_source(std::vector<double>(static_cast<std::size_t>(flat->property("n_vertices").get<std::int64_t>()), 1.0),
                                                                     {flat->property("n_vertices").get<std::int64_t>()}), "on a surface", "scalar", "1");
    session.put_made(on_surface);
    const Operation not_volume = session.run("homology", {{"field", on_surface->id()}, {"threshold", 0.5}});
    CHECK(!not_volume.applied() && not_volume.result.find("no volume") != std::string::npos);
    const Operation plain_boundary = session.run("homology", {{"manifold", flat->id()}, {"boundary", ball->id()}});
    CHECK(!plain_boundary.applied());
    const Operation nobody = session.run("homology", {{"manifold", "no-such-manifold"}});
    CHECK(!nobody.applied() && nobody.result.find("no manifold") != std::string::npos);
    std::printf("  refusals: %s | %s | %s\n", no_threshold.result.c_str(), not_volume.result.c_str(), nobody.result.c_str());
  }

  if (failures) std::printf("test_make_homology: %d failures\n", failures);
  else std::printf("test_make_homology: ok\n");
  return failures ? 1 : 0;
}
