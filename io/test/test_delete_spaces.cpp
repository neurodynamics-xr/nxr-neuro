// A product made for what lies on it goes with the last thing on it: deleting a field on a product of two manifolds removes the product's row when
// nothing else lies on it, and keeps its factors; while another field lies on it, the product stays.
#include <unistd.h>

#include <cstring>
#include <filesystem>

#include "check.h"
#include "nxr/io/catalogue.h"
#include "nxr/io/subject_package.h"
#include "nxr/io/task/commands.h"
#include "nxr/io/writer.h"

using namespace nxr::io;
namespace fs = std::filesystem;

namespace {
task::ArrayInput f64(const std::string& name, std::vector<std::int64_t> shape, const std::vector<double>& v) {
  std::vector<std::uint8_t> bytes(v.size() * sizeof(double));
  std::memcpy(bytes.data(), v.data(), bytes.size());
  return task::ArrayInput::memory(name, "float64", std::move(shape), std::move(bytes));
}
std::int64_t rows(const std::string& ds, const std::string& sql) {
  DatasetWriter w = open_subject_package(ds, "S1");
  SubjectWriter sub = SubjectWriter::open(w, "S1");
  return integer(*sub.db().one("SELECT count(*) AS n FROM " + sql), "n");
}
}  // namespace

int main() {
  const char* tmp = std::getenv("TMPDIR");
  const fs::path root = fs::path(tmp ? tmp : fs::temp_directory_path().string()) / ("nxr_test_delete_spaces_" + std::to_string(::getpid()));
  fs::remove_all(root);
  struct Cleanup { fs::path p; ~Cleanup() { fs::remove_all(p); } } cleanup{root};
  const std::string ds = (root / "demo").string(), by = "test_delete_spaces";

  task::create_dataset({.dataset = ds, .created_by = by});
  task::create_subject({.dataset = ds, .name = "S1", .created_by = by});
  { task::AddPointsRequest r; r.dataset = ds; r.subject = "S1"; r.name = "sensors"; r.created_by = by;
    r.positions = f64("positions.npy", {2, 3}, {0, 0, 0, 1, 0, 0}); task::add_points(r); }
  { task::AddLineRequest r; r.dataset = ds; r.subject = "S1"; r.name = "clock"; r.n = 3; r.spacing = 0.01; r.unit = "s"; r.created_by = by; task::add_line(r); }
  { task::AddProductRequest r; r.dataset = ds; r.subject = "S1"; r.name = "sensors x clock"; r.factors = {"sensors", "clock"}; r.created_by = by; task::add_product(r); }
  for (const char* name : {"first", "second"}) {
    task::AddFieldRequest r; r.dataset = ds; r.subject = "S1"; r.name = name; r.manifold = "sensors x clock"; r.created_by = by;
    r.values = f64(std::string(name) + ".npy", {6}, {1, 2, 3, 4, 5, 6}); task::add_field(r);
  }
  CHECK_EQ(rows(ds, "manifold WHERE type = 'product'"), std::int64_t(1));

  // the first field goes: another still lies on the product, which stays
  { DatasetWriter w = open_subject_package(ds, "S1"); task::delete_node(w, "S1", "field:first", by); }
  CHECK_EQ(rows(ds, "manifold WHERE type = 'product'"), std::int64_t(1));
  // the last one goes: the product made for them goes too; its factors stay
  { DatasetWriter w = open_subject_package(ds, "S1"); task::delete_node(w, "S1", "field:second", by); }
  CHECK_EQ(rows(ds, "manifold WHERE type = 'product'"), std::int64_t(0));
  CHECK_EQ(rows(ds, "manifold WHERE name IN ('sensors', 'clock')"), std::int64_t(2));
  CHECK_EQ(rows(ds, "field"), std::int64_t(0));
  return nxrtest::finish("test_delete_spaces");
}
