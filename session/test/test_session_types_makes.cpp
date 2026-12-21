// The type schema lists every operation the session applies: each make's name is in the shipped schema's operation names (#410), and no description of the
// schema's operations carries a word joined to the next one mid-name. Synthetic: no dataset; the one file read is the shipped schema.
#include <algorithm>
#include <cstdio>
#include <fstream>
#include <sstream>
#include <string>

#include "makes.h"
#include "nxr/io/json_text.h"

namespace {
int failures = 0;
#define CHECK(cond) do { if (!(cond)) { std::printf("  CHECK failed: %s @ %s:%d\n", #cond, __FILE__, __LINE__); ++failures; } } while (0)
}  // namespace

int main() {
  std::ifstream f(NXR_TYPES_SCHEMA_FILE);
  std::stringstream text;
  text << f.rdbuf();
  const auto schema = nxr::io::Json::parse(text.str());
  const auto& listed = schema["$defs"]["session_operation"]["properties"]["name"]["enum"];
  for (const auto& name : nxr::session::makes::make_names()) {
    if (std::find(listed.begin(), listed.end(), nxr::io::Json(name)) == listed.end()) std::printf("  the type schema does not list the make %s\n", name.c_str());
    CHECK(std::find(listed.begin(), listed.end(), nxr::io::Json(name)) != listed.end());
  }
  // the description text: a fragment of one make's description joined to another's mid-word ("made.widthsheet_width")
  const std::string description = schema.dump();
  CHECK(description.find("made.widthsheet_width") == std::string::npos);
  std::printf(failures ? "FAILED\n" : "ok\n");
  return failures ? 1 : 0;
}
