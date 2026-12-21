// A dataset whose catalogue lists a subject with no package on disk (#415), synthetic: two subjects are created, the second one's package folder removed; `subjects()` lists
// the present one (it never fails for the absent one), `absent_subjects()` names the absent one, and the absent one asked for by name is refused as not found.
#include <unistd.h>

#include <filesystem>

#include "check.h"
#include "nxr/io/catalogue.h"
#include "nxr/io/classes/classes.h"
#include "nxr/io/task/commands.h"

using namespace nxr::io;
using namespace nxr::io::classes;
namespace fs = std::filesystem;

int main() {
  const char* tmp = std::getenv("TMPDIR");
  const fs::path root = fs::path(tmp ? tmp : fs::temp_directory_path().string()) / ("nxr_test_dataset_absent_subject_" + std::to_string(::getpid()));
  fs::remove_all(root);
  struct Cleanup { fs::path p; ~Cleanup() { fs::remove_all(p); } } cleanup{root};
  const std::string ds = (root / "demo").string(), by = "test_dataset_absent_subject";
  task::create_dataset({.dataset = ds, .created_by = by});
  task::create_subject({.dataset = ds, .name = "S1", .created_by = by});
  task::create_subject({.dataset = ds, .name = "S2", .created_by = by});
  CHECK_EQ(Dataset::open(ds)->subjects().size(), std::size_t(2));
  CHECK(Dataset::open(ds)->absent_subjects().empty());

  {
    const Catalogue catalogue = Catalogue::open(ds);
    const auto entry = catalogue.find("S2");
    CHECK(entry.has_value());
    if (entry) fs::remove_all(catalogue.package_path(*entry));   // the package is gone, the catalogue still lists it
  }
  const auto dataset = Dataset::open(ds);
  const auto present = dataset->subjects();   // does not fail
  CHECK_EQ(present.size(), std::size_t(1));
  if (!present.empty()) CHECK_EQ(present[0]->property("name").get<std::string>(), std::string("S1"));
  const auto absent = dataset->absent_subjects();
  CHECK_EQ(absent.size(), std::size_t(1));
  if (!absent.empty()) CHECK_EQ(absent[0], std::string("S2"));
  bool refused = false;
  try { dataset->subject("S2"); } catch (const Error& e) { refused = std::string(e.code()) == code::not_found; }
  CHECK(refused);
  CHECK(dataset->subject("S1") != nullptr);
  return nxrtest::finish("test_dataset_absent_subject");
}
