// THE GPU SOURCE (the third array source kind, nxr/io/classes/classes.h `device_source`), synthetic only. A fake executor holds the "device" buffer and
// counts what crosses to RAM:
//   1. a field made over a device source: its properties without a read; a region read copies only that region (one call, the region's bytes);
//   2. the session's device memory plan counts the device bytes of the made objects put in it, refuses one over budget and a budget below what is held;
//   3. storing it copies down ONCE (one whole read), writes those bytes under the same id, adopts it (a store source now) and it leaves the plan;
//   4. read back from a fresh open: the same values under the same id.
#include <unistd.h>

#include <cstring>
#include <filesystem>
#include <numeric>

#include "check.h"
#include "nxr/io/classes/classes.h"
#include "nxr/io/task/commands.h"
#include "nxr/session/session.h"

namespace cl = nxr::io::classes;
namespace ss = nxr::session;
namespace fs = std::filesystem;
using nxr::io::Json;

namespace {
// a fake executor's buffer: float32 values [rows x columns] held "on the device" first-axis-fastest (layout F); every read counted
struct FakeDevice {
  std::int64_t rows = 0, columns = 0;
  std::vector<float> held;   // column-major
  int reads = 0;
  std::int64_t bytes_read = 0;
};
cl::DeviceBuffer buffer_of(const std::shared_ptr<FakeDevice>& d) {
  cl::DeviceBuffer b;
  b.owner = d;
  b.device = "fake-gpu";
  b.executor = "c++";
  b.layout = "F";
  std::weak_ptr<FakeDevice> w = d;
  b.read = [w](const std::vector<std::int64_t>& start, const std::vector<std::int64_t>& stop) {
    const auto dev = w.lock();
    std::vector<std::uint8_t> out;
    for (std::int64_t i = start[0]; i < stop[0]; ++i)   // C order on the host, from the device's F order
      for (std::int64_t j = start[1]; j < stop[1]; ++j) {
        const float v = dev->held[static_cast<std::size_t>(i + j * dev->rows)];
        const auto* p = reinterpret_cast<const std::uint8_t*>(&v);
        out.insert(out.end(), p, p + 4);
      }
    dev->reads += 1;
    dev->bytes_read += static_cast<std::int64_t>(out.size());
    return out;
  };
  return b;
}
float value_at(std::int64_t i, std::int64_t j) { return static_cast<float>(i) + 0.25f * static_cast<float>(j); }
}  // namespace

int main() {
  const char* tmp = std::getenv("TMPDIR");
  const fs::path root = fs::path(tmp ? tmp : fs::temp_directory_path().string()) / ("nxr_test_device_source_" + std::to_string(::getpid()));
  fs::remove_all(root);
  struct Cleanup { fs::path p; ~Cleanup() { fs::remove_all(p); } } cleanup{root};
  const std::string ds = (root / "scratch").string();
  nxr::io::task::create_dataset({.dataset = ds, .created_by = "test_device_source"});
  nxr::io::task::create_subject({.dataset = ds, .name = "S1", .created_by = "test_device_source"});

  // 1. a field on a made line, its values on the fake device: [8 samples x 3 components]
  auto line = cl::Manifold::line(8, 0.5, "s", 0.0, "line");
  auto dev = std::make_shared<FakeDevice>();
  dev->rows = 8; dev->columns = 3;
  for (std::int64_t j = 0; j < 3; ++j)
    for (std::int64_t i = 0; i < 8; ++i) dev->held.push_back(value_at(i, j));
  auto field = cl::Field::made(line, cl::device_source(buffer_of(dev), "float32", {8, 3}), "on the device", "vector3");
  dev.reset();   // the source keeps the buffer alive (its owner)
  const auto src = field->array("values");
  const auto* buffer = cl::device_buffer(*src);
  CHECK(buffer && src->device() == "fake-gpu" && !src->in_memory() && src->bytes() == 8 * 3 * 4 && buffer->layout == "F");
  const auto fake = std::static_pointer_cast<const FakeDevice>(buffer->owner);
  CHECK(fake->reads == 0 && field->property("value_type") == "vector3");   // made, its properties known: nothing read
  const auto region = src->read({2, 1}, {4, 3});                          // rows 2..3, components 1..2: four values, C order
  CHECK(fake->reads == 1 && region.size() == 16);
  float got[4];
  std::memcpy(got, region.data(), 16);
  CHECK(got[0] == value_at(2, 1) && got[1] == value_at(2, 2) && got[2] == value_at(3, 1) && got[3] == value_at(3, 2));
  bool refused = false;
  try { src->read({0, 0}, {9, 3}); } catch (const nxr::io::Error&) { refused = true; }
  CHECK(refused && fake->reads == 1);   // a region outside the array never reaches the executor
  refused = false;
  try { cl::device_source(cl::DeviceBuffer{fake, "webgpu", "c++", "C", {}}, "float32", {8}); } catch (const nxr::io::Error&) { refused = true; }
  CHECK(refused);                       // no read: refused

  // 2. the device memory plan
  ss::Session session;
  CHECK(session.run("open_subject", {{"dataset", ds}, {"subject", "S1"}}).applied());
  session.set_device_budget("fake-gpu", 100);
  session.put_made(field);
  Json plan = session.device_plan();
  CHECK(plan["fake-gpu"]["resident"] == 96 && plan["fake-gpu"]["budget"] == 100 && plan["fake-gpu"]["objects"][field->id()] == 96);
  auto other_dev = std::make_shared<FakeDevice>();
  other_dev->rows = 8; other_dev->columns = 1; other_dev->held.assign(8, 1.0f);
  auto second = cl::Field::made(line, cl::device_source(buffer_of(other_dev), "float32", {8}), "second");
  refused = false;
  try { session.put_made(second); } catch (const std::invalid_argument& e) { refused = std::string(e.what()).find("over budget") != std::string::npos; }
  CHECK(refused && session.device_plan()["fake-gpu"]["resident"] == 96);   // 96 + 32 > 100: refused, nothing moved
  refused = false;
  try { session.set_device_budget("fake-gpu", 50); } catch (const std::invalid_argument&) { refused = true; }
  CHECK(refused && session.device_plan()["fake-gpu"]["budget"] == 100);
  auto host = cl::Field::made(line, cl::memory_source(std::vector<double>(8, 2.0), {8}), "on the host");
  session.put_made(host);   // host arrays are not in the plan
  CHECK(session.device_plan()["fake-gpu"]["resident"] == 96 && session.device_plan().size() == 1);

  // 3. stored: one copy down, the same id, a store source, out of the plan
  const auto id = field->id();
  const auto stored = session.run("store", {{"id", id}, {"name", "device field"}});
  if (!stored.applied()) std::printf("store: %s\n", stored.result.c_str());
  CHECK(stored.applied());
  CHECK(fake->reads == 2 && fake->bytes_read == 16 + 96);   // the region before, then ONE whole read
  CHECK(field->stored() && field->id() == id && field->array("values")->device().empty() && !field->array("values")->in_memory());
  CHECK(session.device_plan()["fake-gpu"]["resident"] == 0);
  session.put_made(second);   // room now
  CHECK(session.device_plan()["fake-gpu"]["resident"] == 32);

  // 4. read back from a fresh open
  {
    auto subject = cl::Dataset::open(ds)->subject("S1");
    const auto again = subject->field(id);
    CHECK(again && again->id() == id);
    const auto bytes = again->array("values")->read();
    std::vector<float> back(bytes.size() / 4);
    std::memcpy(back.data(), bytes.data(), bytes.size());
    bool same = back.size() == 24;
    for (std::int64_t i = 0; same && i < 8; ++i)
      for (std::int64_t j = 0; j < 3; ++j) same = same && back[static_cast<std::size_t>(i * 3 + j)] == value_at(i, j);
    CHECK(same);
  }
  return nxrtest::finish("test_device_source");
}
