// The steps' signatures (step_signature.h): the shipped table (pipelines/step_signatures.jsonl, compiled in) is every registered step's name, kind, ports and
// parameters, exactly; the lookups by name answer as `step` does (an old name refused, read under its new name for a record). With NXR_WRITE_STEP_SIGNATURES=1 the
// test writes the table from the registry (then reconfigure, so the build compiles it in, and run it again).
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <sstream>
#include <string>

#include "nxr/pipelines/registry.h"
#include "nxr/pipelines/step_signature.h"

namespace g = nxr::pipelines::expression;
static int failures = 0;
#define CHECK(c) do { if (!(c)) { std::printf("FAIL %s:%d: %s\n", __FILE__, __LINE__, #c); ++failures; } } while (0)

int main() {
  std::map<std::string, std::string> expected;   // by name: the registry's line
  for (const auto& s : g::registry()) expected[s.name] = g::signature_line(g::StepSignature{s.name, s.kind, s.inputs, s.optional, s.outputs, s.many, s.parameters, s.outputs_by});
  if (std::getenv("NXR_WRITE_STEP_SIGNATURES")) {
    std::ofstream out(NXR_STEP_SIGNATURES_FILE);
    for (const auto& [name, line] : expected) out << line << "\n";
    std::printf("wrote %zu signatures to %s: reconfigure and build, then run this test again\n", expected.size(), NXR_STEP_SIGNATURES_FILE);
    return 0;
  }
  // the file, the compiled-in table and the registry agree
  std::ifstream in(NXR_STEP_SIGNATURES_FILE);
  std::stringstream file;
  file << in.rdbuf();
  std::string wanted;
  for (const auto& [name, line] : expected) wanted += line + "\n";
  CHECK(file.str() == wanted);
  const auto& table = g::step_signatures();
  CHECK(table.size() == expected.size());
  std::size_t differ = 0;
  for (const auto& [name, line] : expected) {
    const auto it = table.find(name);
    if (it == table.end() || g::signature_line(it->second) != line) {
      if (++differ <= 5) std::printf("  the step %s: the table says %s, the registry %s\n", name.c_str(), it == table.end() ? "nothing" : g::signature_line(it->second).c_str(), line.c_str());
    }
  }
  CHECK(differ == 0);
  if (failures) std::printf("  pipelines/step_signatures.jsonl differs from the registry: regenerate it with NXR_WRITE_STEP_SIGNATURES=1 test_step_signatures, then reconfigure and build\n");
  // the lookups answer as `step` does
  const std::string some = expected.begin()->first;
  CHECK(g::step_signature(some).name == some);
  for (const auto& [old_name, new_name] : g::renamed_steps()) {
    if (!table.count(new_name)) continue;
    CHECK(g::recorded_step_signature(old_name).name == new_name);
    bool refused = false;
    try { (void)g::step_signature(old_name); } catch (const std::exception& e) { refused = std::string(e.what()).find("was renamed") != std::string::npos; }
    CHECK(refused);
    break;
  }
  bool unknown = false;
  try { (void)g::step_signature("no.such_step"); } catch (const std::exception& e) { unknown = std::string(e.what()).find("no pipeline step") != std::string::npos; }
  CHECK(unknown);
  std::printf("%zu step signatures; %s\n", expected.size(), failures ? "FAILED" : "all agree");
  return failures ? 1 : 0;
}
