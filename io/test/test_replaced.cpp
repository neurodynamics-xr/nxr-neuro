// Only a superseded copy whose new node reads is dropped (nxr/io/replaced.h): a removed node's copy and a copy beside an unreadable node stay.
#include <filesystem>
#include <fstream>
#include <string>

#include "check.h"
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
  return nxrtest::finish("test_replaced");
}
