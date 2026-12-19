// `delete object` (nxr/io/task/commands.h, DeleteObjectRequest; #423), synthetic only: a made surface and a field on it kept straight in a subject's object store (as a pipeline's
// outputs are), with the surface's placement; and a surface stored as rows of the subject's tables.
//   refused   the surface while the field lies on it: the field is named, nothing is removed, the arrays still read
//   field     deleted by name: its rows and its array files go together, the surface stays
//   surface   deleted once nothing uses it: with its placement (made only from it), its array files gone, a fresh open lists neither
//   by id     an object is deleted by its id as by its name
//   rows      an object held as a row of the subject's tables is deleted by the same verb, and an unknown name is refused
#include <unistd.h>

#include <cstdio>
#include <filesystem>

#include "check.h"
#include "mesh_helpers.h"
#include "nxr/io/catalogue.h"
#include "nxr/io/classes/classes.h"
#include "nxr/io/classes/made_objects.h"
#include "nxr/io/task/commands.h"
#include "nxr/session/session.h"

namespace cl = nxr::io::classes;
namespace fs = std::filesystem;
namespace task = nxr::io::task;
using nxr::io::Json;

namespace {
task::ArrayInput bytes_of(const cl::ArraySource& src, const std::string& part) { return task::ArrayInput::memory(part + ".npy", src.dtype(), src.shape(), src.read()); }

// keep a made object (its record and the records it names) straight in the store, as the pipeline's outputs are
void keep(const std::string& folder, const std::string& name, const std::shared_ptr<cl::Node>& object, const std::shared_ptr<cl::Manifold>& placed_by = nullptr) {
  task::KeepObjectRequest rq;
  rq.dataset = folder; rq.subject = "S1"; rq.name = name; rq.id = object->id(); rq.created_by = "test_delete_object";
  rq.records = cl::records_for(object->id());
  for (const auto& a : rq.records.back().arrays) {
    if (a.value("layout", std::string()) == "analytic") continue;
    const std::string part = a.value("part", std::string());
    rq.arrays[part] = bytes_of(*(part == "cells_2" ? object->array("faces") : object->array(part)), part);
  }
  task::keep_object(rq);
  if (!placed_by) return;
  std::vector<nxr::io::ObjectRecord> placed = cl::placement_records(object->id());
  task::KeepObjectRequest pq;
  pq.dataset = folder; pq.subject = "S1"; pq.name = name + " placement"; pq.id = placed.back().id(); pq.created_by = "test_delete_object";
  pq.records = std::move(placed);
  for (const auto& a : pq.records.back().arrays)
    if (a.value("layout", std::string()) != "analytic") pq.arrays[a.value("part", std::string())] = bytes_of(*placed_by->array("positions"), "positions");
  task::keep_object(pq);
}
std::string refusal(const std::function<void()>& f) {
  try { f(); } catch (const std::exception& e) { return e.what(); }
  return "";
}
bool has(const std::string& s, const std::string& part) { return s.find(part) != std::string::npos; }
}  // namespace

int main() {
  const char* tmp = std::getenv("TMPDIR");
  const fs::path root = fs::path(tmp ? tmp : fs::temp_directory_path().string()) / ("nxr_test_delete_object_" + std::to_string(::getpid()));
  fs::remove_all(root);
  struct Cleanup { fs::path p; ~Cleanup() { fs::remove_all(p); } } cleanup{root};
  const std::string folder = (root / "demo").string();
  task::create_dataset({.dataset = folder, .created_by = "test_delete_object"});
  task::create_subject({.dataset = folder, .name = "S1", .created_by = "test_delete_object"});

  std::vector<double> V;
  std::vector<std::int32_t> F;
  icosphere(1, V, F, 10.0);
  const auto n = static_cast<std::int64_t>(V.size() / 3), m = static_cast<std::int64_t>(F.size() / 3);
  const auto sheet = cl::Manifold::surface(cl::memory_source(std::vector<double>(V), {n, 3}), cl::memory_source(std::vector<std::int32_t>(F), {m, 3}), "sheet", nullptr, Json(),
                                           Json{{"name", "scs"}, {"unit", "mm"}});
  const auto height = cl::Field::made(sheet, cl::memory_source(std::vector<float>(static_cast<std::size_t>(n), 2.5f), {n}), "height", "scalar", "mm");
  keep(folder, "sheet", sheet, sheet);
  keep(folder, "height", height);

  const auto names = [&](bool fields) {
    std::vector<std::string> out;
    const auto subject = cl::Dataset::open(folder)->subject("S1");
    if (fields) for (const auto& f : subject->fields()) out.push_back(f->name());
    else for (const auto& s : subject->manifolds()) out.push_back(s->name());
    return out;
  };
  const auto package = [&] {
    const nxr::io::Catalogue catalogue = nxr::io::Catalogue::open(folder);
    return catalogue.package_path(*catalogue.find("S1"));
  }();
  const auto folders = [&] {
    std::size_t k = 0;
    if (fs::exists(package / "objects"))
      for (const auto& e : fs::directory_iterator(package / "objects")) k += e.is_directory() ? 1 : 0;
    return k;
  };
  CHECK(names(true).size() == 2 && names(false).size() == 1);   // the field and the placement; the surface
  CHECK(folders() == 3);                                        // the surface, its placement, the field

  // refused while the field lies on the surface: named, nothing removed
  const std::string used = refusal([&] { task::delete_object({.dataset = folder, .subject = "S1", .object = "sheet", .created_by = "test_delete_object"}); });
  std::printf("  refused: %s\n", used.c_str());
  CHECK(has(used, "height") && has(used, "nothing was deleted"));
  CHECK(names(true).size() == 2 && names(false).size() == 1 && folders() == 3);

  // the field by name: rows and files together; the surface stays
  const auto gone = task::delete_object({.dataset = folder, .subject = "S1", .object = "height", .created_by = "test_delete_object"});
  CHECK(gone.result.value("class", std::string()) == "field");
  CHECK(names(true) == std::vector<std::string>{"sheet placement"} && names(false).size() == 1 && folders() == 2);

  // the surface: its placement goes with it (made only from it), its files too
  const auto surface = task::delete_object({.dataset = folder, .subject = "S1", .object = sheet->id(), .created_by = "test_delete_object"});   // by id
  std::printf("  deleted: %s\n", surface.result.dump().c_str());
  CHECK(names(true).empty() && names(false).empty() && folders() == 0);

  // an unknown name is refused
  CHECK(has(refusal([&] { task::delete_object({.dataset = folder, .subject = "S1", .object = "no such", .created_by = "test_delete_object"}); }), "no such"));

  // an object held as a row of the subject's tables: the same verb
  {
    nxr::session::Session session;
    CHECK(session.run("open_subject", {{"dataset", folder}, {"subject", "S1"}}).applied());
    const auto ball = cl::Manifold::surface(cl::memory_source(std::vector<double>(V), {n, 3}), cl::memory_source(std::vector<std::int32_t>(F), {m, 3}), "ball", nullptr, Json(),
                                            Json{{"name", "scs"}, {"unit", "mm"}});
    session.put_made(ball);
    CHECK(session.run("store", {{"id", ball->id()}, {"name", "ball"}}).applied());
  }
  CHECK(names(false) == std::vector<std::string>{"ball"});
  task::delete_object({.dataset = folder, .subject = "S1", .object = "ball", .created_by = "test_delete_object"});
  CHECK(names(false).empty());
  return nxrtest::finish("test_delete_object");
}
