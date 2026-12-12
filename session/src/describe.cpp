// The serialised linear operator (nxr/session/describe.h): the form tree walked once, each array written once under a new id.
#include "nxr/session/describe.h"

#include <algorithm>
#include <cmath>
#include <map>
#include <cstring>
#include <stdexcept>

#include "nxr/io/uuid.h"

namespace nxr::session {

namespace cl = nxr::io::classes;
namespace op = nxr::operators;
using io::Json;

namespace {

Json space_json(const op::Space& s) {
  return {{"manifold", s.manifold}, {"cells", s.cells}, {"value", s.value == op::ValueType::complex ? "complex" : "real"},
          {"within", s.within ? Json(*s.within) : Json()}, {"size", s.size}};
}

// the chosen codes bind as a uniform when they are one code, or several codes below 32 (a 32-bit table code -> chosen); otherwise the members are sent
bool codesUniform(const std::vector<std::int64_t>& codes) {
  if (codes.size() == 1) return codes[0] >= 0 && codes[0] < (std::int64_t{1} << 31);
  return std::all_of(codes.begin(), codes.end(), [](std::int64_t c) { return c >= 0 && c < 32; });
}

struct Writer {
  Description out;
  Json arrays = Json::object(), uniforms = Json::object();
  std::map<std::vector<std::int64_t>, std::string> labelled;   // the labellings written, by their codes

  std::string put(std::shared_ptr<const cl::ArraySource> src, const std::string& layout) {
    const std::string id = io::uuid7();
    arrays[id] = {{"dtype", src->dtype()}, {"shape", src->shape()}, {"layout", layout}};
    out.arrays[id] = std::move(src);
    return id;
  }
  std::string real(const Eigen::MatrixXd& m) {   // column-major, as Eigen holds it
    std::vector<double> v(m.data(), m.data() + m.size());
    const bool vector = m.cols() == 1;
    return put(cl::memory_source(std::move(v), vector ? std::vector<std::int64_t>{m.rows()} : std::vector<std::int64_t>{m.rows(), m.cols()}), vector ? "C" : "F");
  }
  std::string complex(const Eigen::MatrixXcd& m) {
    if (m.size() == 0 || m.imag().cwiseAbs().maxCoeff() == 0.0) return real(m.real());
    auto held = std::make_shared<std::vector<double>>(2 * static_cast<std::size_t>(m.size()));
    std::memcpy(held->data(), m.data(), held->size() * sizeof(double));   // std::complex<double> is two doubles, interleaved
    const void* data = held->data();
    const bool vector = m.cols() == 1;
    return put(cl::memory_source(held, data, "complex128", vector ? std::vector<std::int64_t>{m.rows()} : std::vector<std::int64_t>{m.rows(), m.cols()}), vector ? "C" : "F");
  }
  std::string uniform(const std::string& wanted, Json u) {
    // one selection read by several forms (a restriction and its embedding) is ONE uniform; an operator's own parameters stay apart
    if (u["kind"] != "parameter" && uniforms.contains(wanted) && uniforms[wanted] == u) return wanted;
    std::string name = wanted;
    for (int k = 2; uniforms.contains(name); ++k) name = wanted + " " + std::to_string(k);
    uniforms[name] = std::move(u);
    return name;
  }

  Json node(const op::LinearOperator& o) {
    const op::Form& f = o.form();
    const op::FormParts p = f.parts();
    Json n = {{"form", f.name()}, {"domain", space_json(o.domain())}, {"codomain", space_json(o.codomain())}, {"structure", op::structureNames(o.structure())}};
    n["words"] = p.words;
    n["numbers"] = Json::object();
    for (const auto& [k, v] : p.numbers) n["numbers"][k] = v;
    n["arrays"] = Json::object();
    for (const auto& [k, m] : p.real) n["arrays"][k] = real(m);
    for (const auto& [k, m] : p.complex) n["arrays"][k] = complex(m);
    // a selection made from a LABELLING: its codes bound once, the chosen code(s) a uniform; the members (which change with the code) are not sent
    const bool coded = p.indices.count("labels") && codesUniform(p.indices.at("codes"));
    for (const auto& [k, v] : p.indices) {
      if (coded && k != "labels") continue;
      if (coded && labelled.count(v)) { n["arrays"][k] = labelled.at(v); continue; }   // one labelling read by several forms: sent once
      n["arrays"][k] = put(cl::memory_source(std::vector<std::int64_t>(v), {static_cast<std::int64_t>(v.size())}), "C");
      if (coded) labelled[v] = n["arrays"][k].get<std::string>();
    }
    n["uniforms"] = Json::object();
    const std::string on = o.codomain().manifold;
    for (const auto& k : p.parameters) n["uniforms"][k] = uniform(on + "." + k, {{"kind", "parameter"}, {"value", p.numbers.at(k)}});
    if (coded) {
      const auto& codes = p.indices.at("codes");
      const std::string selection = p.words.count("selection") && !p.words.at("selection").empty() ? p.words.at("selection") : on;
      Json u = {{"kind", codes.size() == 1 ? "code" : "codes"}, {"count", p.indices.at("members").size()}, {"full", p.numbers.at("full")}};
      if (codes.size() == 1) u["value"] = codes[0];
      else { double mask = 0; for (const auto c : codes) mask += std::ldexp(1.0, static_cast<int>(c)); u["value"] = mask; }   // the table code -> chosen, as bits
      n["uniforms"][codes.size() == 1 ? "code" : "codes"] = uniform(selection + (codes.size() == 1 ? ".code" : ".codes"), std::move(u));
    } else if ((f.name() == "restriction" || f.name() == "embedding") && p.indices.count("members")) {   // a compact selection: a run (one member: a point)
      const auto& m = p.indices.at("members");
      bool run = !m.empty();
      for (std::size_t k = 1; run && k < m.size(); ++k) run = m[k] == m[0] + static_cast<std::int64_t>(k);
      if (run) {
        const std::string selection = p.words.count("selection") && !p.words.at("selection").empty() ? p.words.at("selection") : on;
        n["uniforms"]["start"] = uniform(selection + ".start", {{"kind", m.size() == 1 ? "point" : "run"}, {"value", m[0]}, {"count", m.size()},
                                                                {"full", p.numbers.at("full")}});
      }
    }
    n["children"] = Json::array();
    for (const auto& c : f.children()) n["children"].push_back(node(c));
    return n;
  }
};

std::vector<std::string> names_of(const cl::Manifold& m) {   // how a space may name the manifold: its id, its name; a product's factors joined
  std::vector<std::string> out{m.id(), m.name()};
  if (const auto by = m.made_by(); by && by->operation == "product") {
    std::string ids, names;
    for (const auto& f : by->of) { ids += (ids.empty() ? "" : ",") + f->id(); names += (names.empty() ? "" : ",") + f->name(); }
    out.push_back(ids);
    out.push_back(names);
  }
  return out;
}

}  // namespace

void check_fits(const cl::Field& field, const op::Space& space) {
  const auto on = std::get<std::shared_ptr<cl::Manifold>>(field.relation("manifold"));
  const auto names = names_of(*on);
  if (std::find(names.begin(), names.end(), space.manifold) == names.end())
    throw std::invalid_argument("'" + field.name() + "' lies on " + on->name() + ", not on the operator's domain " + space.manifold);
  const auto values = field.array("values");   // its source: shape and dtype, nothing read
  const std::string dtype = values->dtype();
  if (values->size() != space.size)
    throw std::invalid_argument("'" + field.name() + "' holds " + std::to_string(values->size()) + " values, the operator's domain " + space.describe() + " " + std::to_string(space.size));
  if (dtype.rfind("complex", 0) == 0 && space.value == op::ValueType::real)
    throw std::invalid_argument("'" + field.name() + "' is complex (" + dtype + "), the operator's domain " + space.manifold + " is real");
}

Description describe(const op::LinearOperator& o, const DescribeOptions& options) {
  if (options.input) check_fits(*options.input, o.domain());
  Writer w;
  Json tree = w.node(o);
  Json& d = w.out.document;
  d["version"] = 1;
  d["operator"] = std::move(tree);
  d["arrays"] = std::move(w.arrays);
  d["uniforms"] = std::move(w.uniforms);
  d["input"] = {{"field", options.input ? Json(options.input->id()) : Json()}, {"size", o.domain().size}, {"value", space_json(o.domain())["value"]}};
  d["result"] = {{"field", options.result_id.empty() ? io::uuid7() : options.result_id}, {"name", options.result_name}, {"size", o.codomain().size},
                 {"value", space_json(o.codomain())["value"]}};
  d["precision"] = options.precision;
  d["tolerance"] = options.tolerance;
  d["computed_where"] = options.computed_where;
  return std::move(w.out);
}

}  // namespace nxr::session
