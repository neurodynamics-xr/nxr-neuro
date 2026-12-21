// `add volume`: a lattice of voxels with its voxel-to-mm transform stored as a volume manifold (the form the MRI importer stores), read back through the classes with its
// kind, shape, axes, transform and counts; the refusals (a shape that is not three positive counts, a transform that is not 4 x 4 with last row 0 0 0 1, a name used, an id used).
// Synthetic only.
#include <unistd.h>

#include <cstring>
#include <filesystem>

#include "check.h"
#include "nxr/io/classes/classes.h"
#include "nxr/io/task/commands.h"

using namespace nxr::io;
using namespace nxr::io::classes;
namespace fs = std::filesystem;

namespace {
bool refused(const task::AddVolumeRequest& rq) {
  try { task::add_volume(rq); } catch (const std::exception&) { return true; }
  return false;
}
}  // namespace

int main() {
  const fs::path root = fs::temp_directory_path() / ("nxr_io_add_volume_" + std::to_string(::getpid()));
  fs::remove_all(root);
  fs::create_directories(root);
  struct Cleanup { fs::path p; ~Cleanup() { fs::remove_all(p); } } cleanup{root};
  const std::string ds = (root / "demo").string(), by = "test_add_volume";
  task::create_dataset({.dataset = ds, .created_by = by});
  task::create_subject({.dataset = ds, .name = "S1", .created_by = by});
  const std::vector<double> to_mm = {2, 0, 0, -10, 0, 3, 0, -20, 0, 0, 4, 5, 0, 0, 0, 1};

  task::AddVolumeRequest rq;
  rq.dataset = ds; rq.subject = "S1"; rq.name = "grid"; rq.created_by = by;
  rq.shape = {4, 3, 2};
  rq.voxel_to_mm_values = to_mm;
  rq.coordinate_system = "scs";
  const auto done = task::add_volume(rq);
  CHECK(done.result.value("type", std::string()) == "volume");

  auto subject = Dataset::open(ds)->subject("S1");
  auto grid = subject->manifold("grid");
  CHECK(grid && grid->kind() == std::optional<std::string>("volume"));
  CHECK(grid->property("n_vertices") == 24 && grid->property("shape") == Json::array({4, 3, 2}) && grid->property("axes") == Json::array({"i", "j", "k"}));
  CHECK(grid->property("n_edges") == 3 * 3 * 2 + 4 * 2 * 2 + 4 * 3 * 1);
  CHECK(grid->property("n_faces") == 3 * 2 * 2 + 3 * 3 * 1 + 4 * 2 * 1 && grid->property("n_volumes") == 3 * 2 * 1);
  const Json transform = grid->property("voxel_to_mm");
  CHECK(transform.is_array() && transform.size() == 4 && transform[0][3] == -10 && transform[1][1] == 3 && transform[2][3] == 5 && transform[3][3] == 1);
  const Json dimensions = grid->property("dimensions");
  CHECK(dimensions.size() == 3 && dimensions[0]["spacing"] == 2 && dimensions[1]["spacing"] == 3 && dimensions[2]["spacing"] == 4 && dimensions[2]["unit"] == "mm");

  {   // the default: the identity and the axes i, j, k; a transform from an array, [4 x 4]; custom axes
    task::AddVolumeRequest q;
    q.dataset = ds; q.subject = "S1"; q.name = "unit grid"; q.created_by = by; q.shape = {2, 2, 2};
    task::add_volume(q);
    CHECK(Dataset::open(ds)->subject("S1")->manifold("unit grid")->property("voxel_to_mm")[0][0] == 1);
    task::AddVolumeRequest r;
    r.dataset = ds; r.subject = "S1"; r.name = "scaled"; r.created_by = by; r.shape = {2, 2, 2}; r.axes = {"x", "y", "z"};
    std::vector<std::uint8_t> bytes(16 * sizeof(double));
    std::memcpy(bytes.data(), to_mm.data(), bytes.size());
    r.voxel_to_mm = task::ArrayInput::memory("transform.npy", "float64", {4, 4}, std::move(bytes));
    task::add_volume(r);
    auto scaled = Dataset::open(ds)->subject("S1")->manifold("scaled");
    CHECK(scaled->property("axes") == Json::array({"x", "y", "z"}) && scaled->property("voxel_to_mm")[1][1] == 3);
  }
  {   // a field on it: the values of its voxels
    task::AddFieldRequest f;
    f.dataset = ds; f.subject = "S1"; f.name = "intensity"; f.manifold = "grid"; f.unit = "1"; f.created_by = by;
    std::vector<double> v(24, 1.0);
    std::vector<std::uint8_t> bytes(v.size() * sizeof(double));
    std::memcpy(bytes.data(), v.data(), bytes.size());
    f.values = task::ArrayInput::memory("intensity.npy", "float64", {24}, std::move(bytes));
    task::add_field(f);
    CHECK(Dataset::open(ds)->subject("S1")->field("intensity")->array("values")->shape() == (std::vector<std::int64_t>{24}));
  }

  auto bad = [&](auto edit) { task::AddVolumeRequest q = rq; q.name = "bad"; edit(q); return refused(q); };
  CHECK(bad([](auto& q) { q.shape = {4, 3}; }));
  CHECK(bad([](auto& q) { q.shape = {4, 0, 2}; }));
  CHECK(bad([](auto& q) { q.shape = {4, -3, 2}; }));
  CHECK(bad([](auto& q) { q.voxel_to_mm_values.pop_back(); }));
  CHECK(bad([](auto& q) { q.voxel_to_mm_values[15] = 2; }));
  CHECK(bad([](auto& q) { q.voxel_to_mm_values[12] = 1; }));
  CHECK(bad([](auto& q) { q.voxel_to_mm_values[0] = 0; }));   // a zero column
  CHECK(bad([](auto& q) { q.axes = {"i", "i", "k"}; }));
  CHECK(refused(rq));                                          // the name is used
  CHECK(bad([&](auto& q) { q.id = Dataset::open(ds)->subject("S1")->manifold("grid")->id(); }));   // the id is used
  {   // nothing written by a refusal
    bool found = true;
    try { Dataset::open(ds)->subject("S1")->manifold("bad"); } catch (const Error&) { found = false; }
    CHECK(!found);
  }
  return nxrtest::finish("test_add_volume");
}
