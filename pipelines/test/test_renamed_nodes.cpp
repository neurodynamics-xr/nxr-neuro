// THE MAP OF OLD NODE NAMES is a document (pipelines/renamed_nodes.tsv). Old names are read only for stored records and for definitions written before a rename;
// new code and definitions use the new names. Checks: (1) `step` refuses an old name and names the new one; (2) a stored record (producer) and a definition that name
// an old node still read (`recorded_step`, `load`); (3) no shipped definition and no source file names an old node (the TSV and this test excepted). Synthetic only.
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <regex>
#include <set>
#include <sstream>
#include <string>

#include "check.h"
#include "nxr/pipelines/definition.h"
#include "nxr/pipelines/registry.h"

namespace fs = std::filesystem;
namespace g = nxr::pipelines::expression;

namespace {
std::string slurp(const fs::path& p) { std::ifstream f(p); std::stringstream s; s << f.rdbuf(); return s.str(); }
bool refuses_naming(const std::string& old_name, const std::string& new_name) {
  try { (void)g::step(old_name); } catch (const std::exception& e) { return std::string(e.what()).find(new_name) != std::string::npos; }
  return false;
}
}  // namespace

int main() {
  const fs::path root = NXR_REPO_ROOT;
  const auto& renamed = g::renamed_steps();
  CHECK(renamed.size() > 100);                                            // the document was loaded

  // 0: a retired prefix may be live again (meeg.* was retired on 2026-12-11 and is the MEG and EEG toolbox's again from 2026-12-15), but no OLD NAME is a live node
  // (its row would hide the node), and every old name resolves in one step (a row's new name is never itself an old name)
  {
    std::set<std::string> live;
    for (const auto& s : g::registry()) live.insert(s.name);
    for (const auto& [old_name, new_name] : renamed) {
      if (live.count(old_name)) { std::printf("  old name '%s' is a live node\n", old_name.c_str()); CHECK(false); }
      if (renamed.count(new_name)) { std::printf("  '%s' -> '%s' is renamed again: point the row at the final name\n", old_name.c_str(), new_name.c_str()); CHECK(false); }
    }
  }

  // 1 + 2: new code is refused an old name; a stored record naming it still reads
  for (const auto& [old_name, new_name] : renamed) {
    CHECK(refuses_naming(old_name, new_name));
    CHECK(g::recorded_step(old_name).name == new_name);                  // a stored record's producer names the old node
    CHECK(g::current_step_name(old_name) == new_name);
    CHECK(g::step(new_name).name == new_name);
  }
  // a definition written before the rename (spectral.rfft under its old name) still loads
  {
    std::string text = slurp(root / "pipelines/definitions/rfft.yaml");
    const std::regex use("(node|step): spectral\\.rfft");
    CHECK(std::regex_search(text, use));
    text = std::regex_replace(text, use, "$1: signal.rfft");
    const fs::path old_def = fs::temp_directory_path() / "nxr_renamed_nodes_old_rfft.yaml";
    { std::ofstream(old_def) << text; }
    bool loaded = true;
    try { (void)g::load(old_def.string()); } catch (const std::exception& e) { std::printf("  old definition: %s\n", e.what()); loaded = false; }
    fs::remove(old_def);
    CHECK(loaded);
  }

  // 3: no old name in a shipped definition or in the sources
  std::vector<std::pair<std::string, std::regex>> olds;
  for (const auto& [old_name, new_name] : renamed) {
    (void)new_name;
    std::string e;
    for (char c : old_name) { if (c == '.') e += "\\."; else e += c; }
    olds.emplace_back(old_name, std::regex("(^|[^A-Za-z0-9_.:])" + e + "($|[^A-Za-z0-9_.])"));
  }
  const std::set<std::string> ext = {".cpp", ".h", ".yaml", ".py", ".m"};
  const std::set<std::string> skip_dirs = {"build", ".git", "third_party", "test-results", "node_modules", "_deps", "bench"};
  int scanned = 0, hits = 0;
  for (auto it = fs::recursive_directory_iterator(root); it != fs::recursive_directory_iterator(); ++it) {
    if (it->is_directory() && (skip_dirs.count(it->path().filename().string()) || it->path().filename().string().rfind("build", 0) == 0)) { it.disable_recursion_pending(); continue; }
    if (!it->is_regular_file() || !ext.count(it->path().extension().string())) continue;
    if (it->path().filename() == "test_renamed_nodes.cpp") continue;
    const std::string text = slurp(it->path());
    ++scanned;
    for (const auto& [old_name, re] : olds)
      // the plain search first: std::regex over every file takes minutes
      if (text.find(old_name) != std::string::npos && std::regex_search(text, re)) { std::printf("  old node name '%s' in %s\n", old_name.c_str(), fs::relative(it->path(), root).c_str()); ++hits; }
  }
  std::printf("  renamed %zu; scanned %d files; old names found %d\n", renamed.size(), scanned, hits);
  CHECK(scanned > 100);
  CHECK(hits == 0);
  return nxrtest::finish("test_renamed_nodes");
}
