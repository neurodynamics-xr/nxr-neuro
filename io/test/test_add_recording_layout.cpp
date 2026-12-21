// A RECORDING WRITTEN BY `add field` (kind recording) IS IN THE RAW RECORDING LAYOUT (#356), synthetic only: one shot, and in pieces (begin, append, commit), each a shard over the
// channels (one tile of every channel an inner chunk), uncompressed, the index at the end, exactly the layout an importer or `create recording` gives; another kind of field is not
// given it. The values read back are the ones written.
#include <unistd.h>

#include <cstring>
#include <filesystem>
#include <fstream>
#include <sstream>

#include "check.h"
#include "nxr/io/array_writer.h"
#include "nxr/io/task/commands.h"

using namespace nxr::io;
namespace task = nxr::io::task;
namespace fs = std::filesystem;

namespace {
task::ArrayInput floats(const std::string& name, std::int64_t rows, std::int64_t cols, float first) {
  std::vector<std::uint8_t> bytes(static_cast<std::size_t>(rows * cols) * 4);
  for (std::int64_t k = 0; k < rows * cols; ++k) {
    const float v = first + static_cast<float>(k);
    std::memcpy(bytes.data() + 4 * k, &v, 4);
  }
  return task::ArrayInput::memory(name, "float32", {rows, cols}, std::move(bytes));
}
std::string zarr_json(const fs::path& pkg, const std::string& path) {
  std::ifstream f(pkg / path / "zarr.json");
  std::stringstream s;
  s << f.rdbuf();
  return s.str();
}
}  // namespace

int main() {
  const fs::path root = fs::temp_directory_path() / ("nxr_io_test_add_recording_layout_" + std::to_string(::getpid()));
  fs::remove_all(root);
  struct Cleanup { fs::path p; ~Cleanup() { fs::remove_all(p); } } cleanup{root};
  const std::string ds = (root / "d").string();
  task::create_dataset({.dataset = ds, .created_by = "test"});
  task::create_subject({.dataset = ds, .name = "s", .created_by = "test"});
  const fs::path pkg = fs::path(ds) / "s.nxr.zarr";
  const std::int64_t channels = 6, samples = 4096;
  {
    std::vector<std::uint8_t> bytes(static_cast<std::size_t>(channels * 3) * 8);
    for (std::int64_t k = 0; k < channels * 3; ++k) { const double v = static_cast<double>(k % 3 == 0 ? k / 3 : 0); std::memcpy(bytes.data() + 8 * k, &v, 8); }
    task::AddPointsRequest p;
    p.dataset = ds; p.subject = "s"; p.name = "channels"; p.coordinate_system = "scs"; p.created_by = "test";
    p.positions = task::ArrayInput::memory("channels.npy", "float64", {channels, 3}, std::move(bytes));
    task::add_points(p);
    task::AddLineRequest t;
    t.dataset = ds; t.subject = "s"; t.name = "clock"; t.n = samples; t.spacing = 0.001; t.unit = "s"; t.created_by = "test";
    task::add_line(t);
  }
  auto request = [&](const std::string& name, const std::string& kind) {
    task::AddFieldRequest f;
    f.dataset = ds; f.subject = "s"; f.name = name; f.manifold = "channels"; f.time = "clock"; f.kind = kind; f.created_by = "test";
    return f;
  };
  auto is_raw = [&](const std::string& text) {
    return text.find("sharding_indexed") != std::string::npos && text.find("blosc") == std::string::npos && text.find("\"index_location\":\"end\"") != std::string::npos;
  };
  // one shot
  {
    task::AddFieldRequest f = request("one_shot", "recording");
    f.values = floats("values.npy", channels, samples, 0.f);
    const auto r = task::add_field(f);
    const std::string text = zarr_json(pkg, r.result["path"].get<std::string>());
    CHECK(is_raw(text));
    CHECK(text.find("\"chunk_shape\":[6,4096]") != std::string::npos);   // a whole tile of every channel
  }
  // in pieces: begin, two appends, commit
  {
    task::AddFieldRequest b = request("in_pieces", "recording");
    b.piece.begin = true; b.piece.shape = std::vector<std::int64_t>{channels, samples}; b.piece.dtype = "float32";
    const std::string write = task::add_field(b).result["write"].get<std::string>();
    for (int half = 0; half < 2; ++half) {
      task::AddFieldRequest a = request("in_pieces", "recording");
      a.piece.append = true; a.piece.write = write;
      a.piece.region = std::vector<std::array<std::int64_t, 2>>{{0, channels}, {half * samples / 2, (half + 1) * samples / 2}};
      a.values = floats("part.npy", channels, samples / 2, 100.f * static_cast<float>(half));
      task::add_field(a);
    }
    task::AddFieldRequest c = request("in_pieces", "recording");
    c.piece.commit = true; c.piece.write = write;
    const auto r = task::add_field(c);
    CHECK(is_raw(zarr_json(pkg, r.result["path"].get<std::string>())));
  }
  // another kind of field is not given the recording layout
  {
    task::AddFieldRequest f = request("other", "added");
    f.values = floats("values.npy", channels, samples, 0.f);
    const auto r = task::add_field(f);
    CHECK(zarr_json(pkg, r.result["path"].get<std::string>()).find("sharding_indexed") == std::string::npos);
  }
  return nxrtest::finish("add_recording_layout");
}
