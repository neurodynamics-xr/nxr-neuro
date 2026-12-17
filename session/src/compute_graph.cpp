// The compute graph (nxr/session/describe.h): a composition of declared operations checked on attributes and written as the document an engine runs.
#include <algorithm>
#include <cmath>
#include <map>
#include <stdexcept>
#include <string>
#include <vector>

#include "nxr/core/operation.h"
#include "nxr/session/describe.h"

namespace nxr::session {

namespace op = nxr::operators;
using io::Json;

namespace {

std::string shape_text(const Json& shape) {
  std::string out;
  for (const auto& d : shape) out += (out.empty() ? "" : ", ") + d.dump();
  return "[" + out + "]";
}

std::int64_t product(const Json& shape) {
  std::int64_t n = 1;
  for (const auto& d : shape) n *= d.get<std::int64_t>();
  return n;
}

std::int64_t cells_of(const Json& field) {
  const Json& m = field.at("manifold");
  return m.at("kind") == "lattice" ? product(m.at("shape")) : m.at("count").get<std::int64_t>();
}

std::int64_t size_of(const Json& field) { return field.at("channels").get<std::int64_t>() * cells_of(field); }

// the document's manifold kinds as the declarations name them: a lattice is a voxel grid (volume); points are points, or a graph's vertices
bool kind_fits(const std::string& document_kind, const std::string& declared) {
  if (declared == "any") return true;
  if (document_kind == "lattice") return declared == "volume";
  if (document_kind == "points") return declared == "points" || declared == "graph";
  return false;
}

Json made_field(const std::string& id, Json manifold, std::int64_t channels, const Json& value_type) {
  return Json{{"id", id}, {"name", id}, {"manifold", std::move(manifold)}, {"channels", channels}, {"value_type", value_type}};
}

struct Checked {
  Json fields = Json::array();
  std::vector<std::pair<const Json*, const op::OperationDeclaration*>> nodes;
};

Checked check(const Json& c) {
  std::map<std::string, Json> arrays, given, fields;   // fields: the inputs given and those made so far
  for (const auto& a : c.value("arrays", Json::array())) {
    const std::string id = a.at("id");
    if (!arrays.emplace(id, a).second) throw std::invalid_argument("the array '" + id + "' is given twice");
  }
  std::vector<std::string> order;
  for (const auto& f : c.value("fields", Json::array())) {
    const std::string id = f.at("id");
    if (arrays.count(id)) throw std::invalid_argument("'" + id + "' names both a field and an array");
    if (!given.emplace(id, f).second) throw std::invalid_argument("the field '" + id + "' is given twice");
    order.push_back(id);
  }
  std::map<std::string, bool> made_by_node;
  for (const auto& n : c.at("nodes")) made_by_node[n.at("output").get<std::string>()] = true;
  for (const auto& id : order)
    if (!made_by_node.count(id)) fields[id] = given[id];

  Checked out;
  for (const auto& id : order)
    if (!made_by_node.count(id)) out.fields.push_back(given[id]);
  std::map<std::string, bool> made;
  for (const auto& n : c.at("nodes")) {
    const std::string id = n.at("id"), form = n.at("form");
    const op::OperationDeclaration* d = op::findOperationOfForm(form);
    if (!d) throw std::invalid_argument("node '" + id + "': no declared operation has the form '" + form + "'");
    const std::string where = "node '" + id + "' (" + form + ", " + d->id + "): ";
    auto fail = [&](const std::string& why) { throw std::invalid_argument(where + why); };
    if (n.contains("library") && n["library"] != d->id) fail("names library " + n["library"].dump() + ", its form is declared under " + d->id);
    const Json inputs = n.value("inputs", Json::object()), p = n.value("params", Json::object());
    auto field = [&](const std::string& role) -> const Json& {
      if (!inputs.contains(role)) fail("it has no '" + role + "'");
      const std::string ref = inputs[role];
      if (!fields.count(ref)) fail("its '" + role + "' (" + ref + ") is not a field made before it or given");
      return fields.at(ref);
    };
    auto array = [&](const std::string& role) -> const Json& {
      if (!inputs.contains(role)) fail("it has no '" + role + "'");
      const std::string ref = inputs[role];
      if (!arrays.count(ref)) fail("its '" + role + "' (" + ref + ") is not an array of the composition");
      return arrays.at(ref);
    };
    const std::string output = n.at("output");
    if (made.count(output)) fail("'" + output + "' is written twice");
    if (arrays.count(output)) fail("its output '" + output + "' names an array");
    const Json& main = field(form == "dense" ? "b" : "x");
    if (!kind_fits(main.at("manifold").at("kind"), d->from.manifold))
      fail("reads a " + main.at("manifold").at("kind").get<std::string>() + ", the operation is declared from a " + d->from.manifold);

    Json result;
    if (form == "convolution") {
      const Json& x = main;
      const Json& w = array("weights");
      if (x["manifold"]["kind"] != "lattice") fail("reads and writes lattices");
      const std::int64_t k = p.at("kernel"), s = p.value("stride", 1), pad = p.value("pad", 0);
      const bool t = p.value("transpose", false);
      const Json& ws = w.at("shape");
      const std::int64_t in = x["channels"], out_c = ws.size() == 5 ? ws[t ? 1 : 0].get<std::int64_t>() : -1;
      if (ws.size() != 5 || ws[t ? 0 : 1] != in || ws[2] != k || ws[3] != k || ws[4] != k)
        fail("weights " + shape_text(ws) + " are not [" + (t ? std::to_string(in) + ", out" : "out, " + std::to_string(in)) + ", " + std::to_string(k) + ", " +
             std::to_string(k) + ", " + std::to_string(k) + "]");
      Json grid = Json::array();
      for (const auto& dj : x["manifold"]["shape"]) {
        const std::int64_t dd = dj;
        const std::int64_t o = t ? (dd - 1) * s - 2 * pad + k : (dd + 2 * pad - k) / s + 1;
        if (o < 1) fail("the input lattice " + shape_text(x["manifold"]["shape"]) + " is smaller than its kernel");
        grid.push_back(o);
      }
      Json manifold = x["manifold"];
      manifold["shape"] = grid;
      result = made_field(output, manifold, out_c, x["value_type"]);
      if (inputs.contains("bias") && product(array("bias").at("shape")) != out_c) fail("the bias is not one a channel (" + std::to_string(out_c) + ")");
      const Json add = inputs.contains("add") ? inputs["add"] : p.value("add", Json());
      if (!add.is_null()) {
        if (!fields.count(add.get<std::string>())) fail("its 'add' (" + add.get<std::string>() + ") is not a field made before it or given");
        if (size_of(fields.at(add.get<std::string>())) != size_of(result)) fail("the added field is not the output's shape");
      }
    } else if (form == "sample_at_points") {
      const Json& x = main;
      const Json& q = field("points");
      if (x["manifold"]["kind"] != "lattice") fail("reads a lattice");
      if (q["channels"] != 3) fail("the points field is not [3, V]");
      result = made_field(output, q["manifold"], x["channels"], x["value_type"]);
    } else if (form == "neighbour_sum") {
      const Json& t = array("table");
      if (t.at("dtype") != "int32" || t.at("shape").size() != 2 || t["shape"][0] != cells_of(main))
        fail("the table " + shape_text(t.at("shape")) + " " + t.at("dtype").get<std::string>() + " is not int32 [" + std::to_string(cells_of(main)) + ", K]");
      result = made_field(output, main["manifold"], main["channels"], main["value_type"]);
    } else if (form == "dense") {
      const Json& a = array("a");
      const Json& as = a.at("shape");
      if (as.size() != 2 || as[1] != main["channels"])
        fail(shape_text(as) + " times the field [" + main["channels"].dump() + ", cells] is not a product");
      result = made_field(output, main["manifold"], as[0], main["value_type"]);
    } else {   // add, multiply, maximum: with a field of x's shape, an array broadcast over channels, cells or every value, or a constant
      const Json& x = main;
      if (inputs.contains("y")) {
        const std::string y = inputs["y"];
        if (fields.count(y)) {
          if (size_of(fields.at(y)) != size_of(x)) fail("y is not x's shape");
        } else {
          const std::int64_t length = product(array("y").at("shape")), ch = x["channels"], n = cells_of(x);
          const std::map<std::string, std::int64_t> ways{{"channels", ch}, {"cells", n}, {"elements", ch * n}};
          int hits = 0;
          for (const auto& way : ways) hits += way.second == length;
          if (p.contains("over")) {
            const std::string over = p["over"];
            if (!ways.count(over) || ways.at(over) != length) fail("the array y (" + std::to_string(length) + ") is not one a " + over);
          } else if (hits == 0) {
            fail("the array y (" + std::to_string(length) + ") is neither one a channel, one a cell nor one an element");
          } else if (hits > 1) {
            fail("an array of " + std::to_string(length) + " values broadcasts over x more than one way: say params.over");
          }
        }
      } else if (!p.contains("c") || !p["c"].is_number()) {
        fail("neither y nor a constant c");
      }
      result = made_field(output, x["manifold"], x["channels"], x["value_type"]);
    }
    if (given.count(output)) {   // given: it must be what the form makes
      const Json& g = given[output];
      if (g.at("manifold") != result["manifold"] || g.at("channels") != result["channels"])
        fail("its output '" + output + "' is given as " + g["channels"].dump() + " x " + g["manifold"].dump() + ", the form makes " + result["channels"].dump() +
             " x " + result["manifold"].dump());
      result = g;
    }
    fields[output] = result;
    made[output] = true;
    out.fields.push_back(result);
    out.nodes.emplace_back(&n, d);
  }
  for (const auto& h : c.value("held", Json::array()))
    if (!fields.count(h.get<std::string>())) throw std::invalid_argument("the held field '" + h.get<std::string>() + "' is not a field of the composition");
  return out;
}

}  // namespace

Json check_fits(const Json& composition) { return check(composition).fields; }

Json describe(const Json& composition) {
  const Checked c = check(composition);
  Json nodes = Json::array();
  for (const auto& [n, d] : c.nodes)
    nodes.push_back(Json{{"id", n->at("id")}, {"form", n->at("form")}, {"library", d->id}, {"inputs", n->value("inputs", Json::object())},
                         {"params", n->value("params", Json::object())}, {"output", n->at("output")}});
  // THE BYTES (4 a value: float32 and int32): the arrays, the input fields, the held fields, and the WORKSPACE, the most intermediate fields alive at once
  // (each from the node that makes it to the last that reads it; no fusion, so an upper bound of an engine's pool); peak their sum
  const Json held = composition.value("held", Json::array());
  std::map<std::string, std::int64_t> size, last;
  std::map<std::string, bool> is_held, is_input;
  for (const auto& h : held) is_held[h.get<std::string>()] = true;
  for (const auto& f : c.fields) size[f.at("id").get<std::string>()] = size_of(f);
  std::int64_t arrays = 0, inputs = 0, held_bytes = 0;
  for (const auto& a : composition.value("arrays", Json::array())) arrays += 4 * product(a.at("shape"));
  std::map<std::string, bool> made_here;
  for (const auto& [n, d] : c.nodes) made_here[n->at("output").get<std::string>()] = true;
  for (const auto& f : c.fields) {
    const std::string id = f.at("id");
    if (!made_here.count(id)) { is_input[id] = true; inputs += 4 * size[id]; }
    else if (is_held.count(id)) held_bytes += 4 * size[id];
  }
  for (std::size_t i = 0; i < c.nodes.size(); ++i) {
    const Json inputs = c.nodes[i].first->value("inputs", Json::object());   // a copy: items() of a temporary would dangle
    for (const auto& [role, ref] : inputs.items())
      if (ref.is_string() && size.count(ref.get<std::string>())) last[ref.get<std::string>()] = static_cast<std::int64_t>(i);
  }
  std::int64_t live = 0, workspace = 0;
  std::map<std::string, bool> alive;
  for (std::size_t i = 0; i < c.nodes.size(); ++i) {
    const std::string out = c.nodes[i].first->at("output");
    if (!is_held.count(out)) { alive[out] = true; live += 4 * size[out]; }
    workspace = std::max(workspace, live);
    for (auto it = alive.begin(); it != alive.end();) {   // a field no later node reads leaves the workspace
      const auto l = last.find(it->first);
      if (l == last.end() || l->second <= static_cast<std::int64_t>(i)) { live -= 4 * size[it->first]; it = alive.erase(it); } else ++it;
    }
  }
  const Json bytes{{"arrays", arrays}, {"inputs", inputs}, {"held", held_bytes}, {"workspace", workspace}, {"peak", arrays + inputs + held_bytes + workspace}};
  return Json{{"kind", "compute_graph"}, {"version", 0}, {"arrays", composition.value("arrays", Json::array())}, {"fields", c.fields}, {"nodes", nodes},
              {"held", held}, {"bytes", bytes}};
}

}  // namespace nxr::session
