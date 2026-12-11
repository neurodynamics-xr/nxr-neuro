// Only a superseded copy whose new node reads is dropped (nxr/io/replaced.h): a removed node's copy and a copy beside an unreadable node stay.
#include <filesystem>
#include <fstream>
#include <string>

#include "check.h"
#include "nxr/io/array_reader.h"
#include "nxr/io/array_writer.h"
#include "nxr/io/subject_package.h"
#include "nxr/io/replaced.h"

namespace fs = std::filesystem;
using namespace nxr::io;

int main() {
  const fs::path root = fs::temp_directory_path() / "nxr_test_replaced";
  fs::remove_all(root);
  const auto put = [&](const std::string& node, const std::string& meta) {
    fs::create_directories(root / node);
    std::ofstream(root / node / "zarr.json") << meta;
  };
  const std::string group = R"({"zarr_format":3,"node_type":"group"})";
  put("sensor/a", group);                                   // live, readable
  put("sensor/bad", R"({"zarr_format":3,"node_type":"array"})");   // live, an array that does not open
  put("_replaced-2026-01-01/sensor/a", group);
  put("_replaced-2026-01-01-2/sensor/a", group);
  put("_replaced-2026-01-01/sensor/bad", group);
  put("_replaced-2026-01-01/sensor/removed", group);        // no live node of the name

  const auto all = list_replaced(root);
  CHECK_EQ(all.size(), std::size_t{4});
  CHECK_EQ(list_replaced(root, "other").size(), std::size_t{0});
  CHECK_EQ(drop_replaced(root, all, nullptr).size(), std::size_t{2});
  CHECK(!fs::exists(root / "_replaced-2026-01-01/sensor/a"));
  CHECK(!fs::exists(root / "_replaced-2026-01-01-2"));      // left empty, gone with it
  CHECK(fs::exists(root / "_replaced-2026-01-01/sensor/bad"));
  CHECK(fs::exists(root / "_replaced-2026-01-01/sensor/removed"));
  CHECK(fs::exists(root / "sensor/a/zarr.json"));
  fs::remove_all(root);

  // a missing chunk in a package: never written reads as zeros, written and gone is an error
  {
    CreatePackageOptions opt;
    opt.home_dataset = "d";
    DatasetWriter w = create_package(root / "s.nxr.zarr", "s", opt);
    SubjectWriter sub = SubjectWriter::open(w, "s");
    Store& st = sub.datastore();
    const std::string at = join_key(sub.prefix(), "x/a");
    std::vector<double> v{1, 2, 0, 0};   // chunks of 2: the second is all fill, so not written
    ArrayOptions ao;
    ao.chunks = Shape{2};
    ao.compress = false;
    layout_array(st, at, array_meta(DType::Float64, {4}, ao));
    populate_array(st, at, ArrayView{v.data(), DType::Float64, {4}});
    const auto warned = unrecorded_fill_count();
    CHECK_EQ(ArrayReader::open(st, at).read().size(), std::size_t{32});
    CHECK_EQ(unrecorded_fill_count(), warned);
    std::size_t removed = 0;
    for (const auto& e : fs::directory_iterator(root / "s.nxr.zarr/x/a"))
      if (e.path().filename() != "zarr.json") removed += fs::remove_all(e.path());
    CHECK(removed > 0);
    bool threw = false;
    try { ArrayReader::open(st, at).read(); } catch (const std::exception&) { threw = true; }
    CHECK(threw);
  }
  // no record: filled, and counted
  {
    FolderStore st(root / "plain");
    layout_array(st, "a", array_meta(DType::Float64, {4}));
    const auto warned = unrecorded_fill_count();
    ArrayReader::open(st, "a").read();
    CHECK_EQ(unrecorded_fill_count(), warned + 1);
  }
  fs::remove_all(root);
  return nxrtest::finish("test_replaced");
}
