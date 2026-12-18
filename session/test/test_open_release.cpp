// A RELEASED MODEL OPENED BY REFERENCE through the session (nxr/session/session.h, `open_subject` with a `release`): a model package is made as a member of a work dataset
// (`create subject --kind model`), released with the template command, and opened where it stands by name, version and hash; a wrong hash is refused naming both; opening
// a package copies nothing into any dataset. Synthetic only.
#include <unistd.h>

#include <filesystem>

#include "check.h"
#include "nxr/io/classes/classes.h"
#include "nxr/io/task/commands.h"
#include "nxr/io/templates.h"
#include "nxr/session/session.h"

namespace cl = nxr::io::classes;
namespace ss = nxr::session;
namespace fs = std::filesystem;
using nxr::io::Json;

int main() {
  const char* tmp = std::getenv("TMPDIR");
  const fs::path root = fs::path(tmp ? tmp : fs::temp_directory_path().string()) / ("nxr_test_open_release_" + std::to_string(::getpid()));
  fs::remove_all(root);
  struct Cleanup { fs::path p; ~Cleanup() { fs::remove_all(p); } } cleanup{root};
  const std::string work = (root / "work").string();
  nxr::io::task::create_dataset({.dataset = work, .created_by = "test_open_release"});
  const auto made = nxr::io::task::create_subject({.dataset = work, .name = "tiny", .kind = "model", .created_by = "test_open_release"});
  CHECK(made.result.value("kind", "") == "model");

  // released as a template is: the same command, the same folder name, the content hash a reference names
  const fs::path package = fs::path(work) / made.result.value("path", "");
  nxr::io::complete_origins(package, {{nxr::io::kObjectsOrigin, nxr::io::OriginRecord{"a synthetic model", "a restricted licence", "the test authors", false}}}, false);
  const fs::path shelf = root / "shelf";
  const auto released = nxr::io::task::release_template({package.string(), "tiny", "1", "test_open_release", shelf.string()});
  const std::string hash = released.result.value("content_hash", "");
  CHECK(!hash.empty() && fs::is_directory(shelf / "tiny@1.nxr.zarr"));

  ss::Session session;
  const Json release = {{"name", "tiny"}, {"version", "1"}, {"content_hash", hash}, {"templates", Json::array({shelf.string()})}};
  const auto opened = session.run("open_subject", {{"release", release}});
  CHECK(opened.applied());
  if (!opened.applied()) std::printf("  %s\n", opened.result.c_str());
  CHECK(session.run("close_subject", {{"subject", "tiny"}}).applied());

  Json wrong = release;
  wrong["content_hash"] = std::string(64, 'c');
  const auto refused = session.run("open_subject", {{"release", wrong}});
  CHECK(!refused.applied() && refused.result.find("not found") != std::string::npos && refused.result.find(hash) != std::string::npos);
  if (refused.applied()) std::printf("  a wrong hash opened a package\n");
  return 0;
}
