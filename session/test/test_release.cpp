// A RUNTIME VOLUME and RELEASE THROUGH THE SESSION (nxr/io/classes/classes.h Manifold::volume, release_device; nxr/session/session.h `release`,
// admit_run). Synthetic only.
//   1. a volume made from its shape, voxel-to-mm transform and axes carries a stored volume's properties; a field of channels is made on its voxels;
//   2. a made field whose values are on a device (a device source with its engine's free step) is put in the session and counted by the device plan;
//      while a display layer draws it, `release` is refused and nothing is freed; once the layer is removed, `release` runs the free step once, the
//      plan no longer counts it, a read is refused; its manifold is released after it (refused before);
//   3. a description states its bytes, and admit_run refuses a run over the device's budget before anything is uploaded;
//   4. and a sparse operator on any device but the CPU.
#include <stdexcept>
#include <string>

#include "check.h"
#include "nxr/io/classes/classes.h"
#include "nxr/session/describe.h"
#include "nxr/session/session.h"

namespace cl = nxr::io::classes;
using nxr::io::Json;

namespace {
bool refused(const nxr::session::Operation& op, const std::string& part) {
  const bool ok = op.result.rfind("refused", 0) == 0 && op.result.find(part) != std::string::npos;
  if (!ok) std::printf("  %s: %s\n", op.name.c_str(), op.result.c_str());
  return ok;
}
}  // namespace

int main() {
  // 1. the volume
  const auto vol = cl::Manifold::volume({4, 3, 2}, {2, 0, 0, -10, 0, 2, 0, -20, 0, 0, 3, 5, 0, 0, 0, 1}, {"i", "j", "k"}, "tissue grid");
  CHECK(vol->kind() == "volume" && vol->row()["n_vertices"] == 24 && vol->row()["n_volumes"] == 6);
  CHECK(vol->row()["n_edges"] == 3 * 3 * 2 + 4 * 2 * 2 + 4 * 3 * 1);
  CHECK(vol->property("dimensions")[2]["spacing"] == 3.0 && vol->property("shape") == Json::array({4, 3, 2}));
  CHECK(vol->property("voxel_to_mm")[0][3] == -10.0 && vol->property("axes")[1] == "j");
  CHECK(cl::Manifold::line(4, 1.0, "s")->property("shape").is_null());
  const auto tissue = cl::Field::made(vol, cl::memory_source(std::vector<float>(24 * 3, 0.0f), {24, 3}), "tissue classes");
  CHECK(tissue->row()["n_components"] == 3);
  bool wrong = false;
  try { cl::Field::made(vol, cl::memory_source(std::vector<float>(10, 0.0f), {10}), "too few"); } catch (const std::exception&) { wrong = true; }
  CHECK(wrong);
  bool flat = false;
  try { cl::Manifold::volume({4, 3}); } catch (const std::exception&) { flat = true; }
  CHECK(flat);

  // 2. release through the session
  nxr::session::Session s;
  int freed = 0;
  cl::DeviceBuffer b;
  b.owner = std::make_shared<int>(0);
  b.device = "webgpu";
  b.executor = "test";
  b.read = [](const std::vector<std::int64_t>& start, const std::vector<std::int64_t>& stop) {
    return std::vector<std::uint8_t>(static_cast<std::size_t>(4 * (stop[0] - start[0]) * (stop[1] - start[1])), 0);
  };
  b.free = [&freed] { ++freed; };
  const auto on_device = cl::device_source(std::move(b), "float32", {24, 3});
  const auto map = cl::Field::made(vol, on_device, "map on the device");
  s.put_made(vol);
  s.put_made(map);
  CHECK(s.device_plan()["webgpu"]["resident"] == 24 * 3 * 4);
  const auto layer = s.run("add_display_layer", {{"shows", {{"kind", "field"}, {"object", map->id()}}}});
  CHECK(layer.applied());
  CHECK(refused(s.run("release", {{"id", map->id()}}), "drawn by a display layer"));
  CHECK(freed == 0);
  CHECK(refused(s.run("release", {{"id", vol->id()}}), "lies on"));
  CHECK(s.run("remove_display_layer", {{"id", layer.arguments["id"]}}).applied());
  CHECK(s.run("release", {{"id", map->id()}}).applied());
  CHECK(freed == 1);
  CHECK(!s.device_plan().contains("webgpu") || s.device_plan()["webgpu"]["resident"] == 0);
  bool unreadable = false;
  try { on_device->read(); } catch (const std::exception&) { unreadable = true; }
  CHECK(unreadable && cl::released(*on_device));
  cl::release_device(*on_device);   // once only
  CHECK(freed == 1);
  CHECK(s.run("release", {{"id", vol->id()}}).applied());
  CHECK(refused(s.run("release", {{"id", map->id()}}), "not a made object"));

  // 3. a run admitted on its bytes: a dense product [2, 3] over the channels of a field [4 points, 3 channels], then a rectifier (8 + 6 floats in, 8 out, held)
  const auto points = cl::Manifold::points(cl::memory_source(std::vector<double>(12, 0.0), {4, 3}), "points");
  const auto x = cl::Field::made(points, cl::memory_source(std::vector<float>(12, 0.0f), {4, 3}), "x");
  const auto mix = cl::Operator::function("dense", points, points, {{"over", "channels"}}, {{"values", cl::memory_source(std::vector<float>(6, 0.0f), {2, 3})}}, "mix");
  const auto relu = cl::Operator::function("maximum", points, points, {{"c", 0.0}}, {}, "relu");
  nxr::session::Composition composition{{x}, {{mix, {{"x", x->id()}}, "y", ""}, {relu, {{"x", "y"}}, "z", ""}}, {"z"}};
  const Json d = nxr::session::describe(composition).document;
  CHECK(d["bytes"]["arrays"] == 24 && d["bytes"]["inputs"] == 48 && d["bytes"]["held"] == 32 && d["bytes"]["workspace"] == 32 && d["bytes"]["peak"] == 136);
  {   // the same run in float64 (the made fields follow the input's precision): 8 bytes a value, twice every count (#463)
    const auto x64 = cl::Field::made(points, cl::memory_source(std::vector<double>(12, 0.0), {4, 3}), "x64");
    const auto mix64 = cl::Operator::function("dense", points, points, {{"over", "channels"}}, {{"values", cl::memory_source(std::vector<double>(6, 0.0), {2, 3})}}, "mix64");
    nxr::session::Composition double_run{{x64}, {{mix64, {{"x", x64->id()}}, "y", ""}, {relu, {{"x", "y"}}, "z", ""}}, {"z"}};
    const Json d64 = nxr::session::describe(double_run).document;
    CHECK(d64["bytes"]["arrays"] == 48 && d64["bytes"]["inputs"] == 96 && d64["bytes"]["held"] == 64 && d64["bytes"]["workspace"] == 64 && d64["bytes"]["peak"] == 272);
  }
  s.set_device_budget("webgpu", 100);
  bool over = false;
  try { s.admit_run("webgpu", d); } catch (const std::invalid_argument& e) { over = std::string(e.what()).find("over budget") != std::string::npos; }
  CHECK(over);
  s.set_device_budget("webgpu", 200);
  CHECK(s.admit_run("webgpu", d)["peak"] == 136);

  // 4. a sparse operator runs on the CPU only: refused on a GPU device before anything is uploaded, admitted on the CPU
  std::vector<std::int32_t> indptr{0, 1, 2, 3, 4}, indices{1, 0, 3, 2};
  const auto swap = cl::Operator::csr(points, points, cl::memory_source(std::vector<float>(4, 1.0f), {4}), cl::memory_source(indices, {4}), cl::memory_source(indptr, {5}), "swap");
  const Json sparse = nxr::session::describe(nxr::session::Composition{{x}, {{swap, {{"x", x->id()}}, "w", ""}}, {"w"}}).document;
  bool on_gpu = false;
  try { s.admit_run("webgpu", sparse); } catch (const std::invalid_argument& e) { on_gpu = std::string(e.what()).find("runs on the CPU") != std::string::npos; }
  CHECK(on_gpu);
  CHECK(s.admit_run("cpu", sparse).contains("peak"));
  return nxrtest::finish("test_release");
}
