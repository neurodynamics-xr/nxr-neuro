// THE COMPUTE GRAPH (nxr/session/describe.h): a composition of declared operations, linear or not, checked on attributes and described. Synthetic only.
//   The fixture is a small two-level network as the prototype's compute-graph writer emits it (version 0): a convolution on the 8^3 lattice, a strided one to
//   the 4^3 level, a transposed one back with the first map added, a 1x1 head; on six points: the map read at the points, dense products of the channels,
//   their sum, the neighbour sum, a bias, the inverse degree, the rectifier, an Euler step. Every form of the network: convolution (L-F02), dense (L-O01),
//   add / multiply / maximum (L-P02), neighbour_sum (L-E12), sample_at_points (L-M25).
//   1. its composition (the input fields and the nodes, nothing the session makes) is described as the fixture: the same arrays, fields, nodes and held
//      fields, each node with its declared library id (the writer's placeholders for the two rows it could not name stand for L-E12 and L-M25);
//   2. the fixture itself (its output fields given) checks, and check_fits returns the same fields;
//   3. refused, naming the node: weights of a wrong shape, a given output lattice the form does not make, a dense product whose channels do not match, a
//      library id that is not the form's, a form no operation declares;
//   4. the document's keys are the schema's ($defs.compute_graph).
#include <fstream>
#include <map>
#include <sstream>
#include <stdexcept>
#include <string>

#include "check.h"
#include "nxr/session/describe.h"

using nxr::io::Json;

namespace {

Json read_json(const char* path) {
  std::ifstream f(path);
  std::stringstream s;
  s << f.rdbuf();
  return Json::parse(s.str());
}

// key order aside (the writer lists its input fields from a set): fields by id, everything else as plain JSON
nlohmann::json plain(const Json& j) { return nlohmann::json::parse(j.dump()); }
std::map<std::string, nlohmann::json> by_id(const Json& fields) {
  std::map<std::string, nlohmann::json> out;
  for (const auto& f : fields) out[f.at("id").get<std::string>()] = plain(f);
  return out;
}

// the refusal's message, or "" when it was not refused
std::string refusal(const Json& composition) {
  try {
    nxr::session::describe(composition);
  } catch (const std::invalid_argument& e) {
    return e.what();
  }
  return "";
}

bool names(const std::string& message, const std::string& part) {
  const bool found = message.find(part) != std::string::npos;
  if (!found) std::printf("  refusal '%s' does not name '%s'\n", message.c_str(), part.c_str());
  return found;
}

}  // namespace

int main() {
  const Json written = read_json(NXR_GRAPH_FIXTURE);
  // what the session declares for the forms the writer could not name yet
  Json expected = written;
  const std::map<std::string, std::string> proposed{{"neighbour_sum", "L-E12"}, {"sample_at_points", "L-M25"}};
  for (auto& n : expected["nodes"])
    if (proposed.count(n["form"].get<std::string>())) n["library"] = proposed.at(n["form"].get<std::string>());

  // 1. the composition: the input fields and the nodes without their library ids
  Json composition = written;
  composition["fields"] = Json::array();
  std::map<std::string, bool> outputs;
  for (const auto& n : written["nodes"]) outputs[n["output"].get<std::string>()] = true;
  for (const auto& f : written["fields"])
    if (!outputs.count(f["id"].get<std::string>())) composition["fields"].push_back(f);
  for (auto& n : composition["nodes"]) n.erase("library");
  CHECK(composition["fields"].size() == 2);   // the image and the points

  const Json described = nxr::session::describe(composition);
  CHECK(described["kind"] == "compute_graph" && described["version"] == 0);
  CHECK(plain(described["arrays"]) == plain(expected["arrays"]));
  CHECK(plain(described["nodes"]) == plain(expected["nodes"]));
  CHECK(plain(described["held"]) == plain(expected["held"]));
  CHECK(by_id(described["fields"]) == by_id(expected["fields"]));
  CHECK(described["fields"].size() == expected["fields"].size());
  for (const auto& [id, f] : by_id(described["fields"]))
    if (by_id(expected["fields"]).count(id) && by_id(expected["fields"]).at(id) != f) std::printf("  field %s differs: %s\n", id.c_str(), f.dump().c_str());

  // 2. the whole document checks (its outputs given); check_fits returns its fields
  CHECK(by_id(nxr::session::check_fits(expected)) == by_id(expected["fields"]));
  CHECK(refusal(expected).empty());

  // 3. refusals name the node
  {
    Json wrong = composition;
    for (auto& a : wrong["arrays"])
      if (a["id"] == "w5") a["shape"] = Json::array({4, 3, 3, 3, 3});
    const std::string m = refusal(wrong);
    CHECK(names(m, "node 'conv7' (convolution, L-F02)") && names(m, "weights [4, 3, 3, 3, 3]"));
  }
  {
    Json wrong = expected;
    for (auto& f : wrong["fields"])
      if (f["id"] == "conv7") f["manifold"]["shape"] = Json::array({8, 8, 8});
    const std::string m = refusal(wrong);
    CHECK(names(m, "node 'conv7'") && names(m, "given as"));
  }
  {
    Json wrong = composition;
    for (auto& a : wrong["arrays"])
      if (a["id"] == "lin17") a["shape"] = Json::array({4, 3});
    CHECK(names(refusal(wrong), "node 'lin18' (dense, L-O01)"));
  }
  {
    Json wrong = composition;
    wrong["nodes"][4]["library"] = "L-M23";
    CHECK(names(refusal(wrong), "node 'read16' (sample_at_points, L-M25): names library \"L-M23\""));
  }
  {
    Json wrong = composition;
    wrong["nodes"][0]["form"] = "softmax";
    CHECK(names(refusal(wrong), "node 'conv4': no declared operation has the form 'softmax'"));
  }
  {
    Json wrong = composition;
    wrong["nodes"][8]["inputs"]["table"] = "lin17";   // a float array as the neighbour table
    CHECK(names(refusal(wrong), "node 'neighbours22' (neighbour_sum, L-E12): the table [4, 2] float32 is not int32 [6, K]"));
  }

  // 4. the schema's keys
  const Json defs = read_json(NXR_TYPES_SCHEMA_FILE)["$defs"];
  CHECK(defs.contains("compute_graph"));
  if (defs.contains("compute_graph")) {
    const Json& d = defs["compute_graph"];
    for (const auto& k : d["required"]) CHECK(described.contains(k.get<std::string>()));
    for (auto it = described.begin(); it != described.end(); ++it) CHECK(d["properties"].contains(it.key()));
    for (const auto& n : described["nodes"])
      for (auto it = n.begin(); it != n.end(); ++it) CHECK(d["properties"]["nodes"]["items"]["properties"].contains(it.key()));
  }
  return nxrtest::finish("test_describe_graph");
}
