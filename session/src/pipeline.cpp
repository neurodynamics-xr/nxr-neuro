// nxr::session — a pipeline run by the session: see nxr/session/pipeline.h.
#include "nxr/session/pipeline.h"

#include <algorithm>
#include <cctype>
#include <functional>
#include <stdexcept>

#include "makes.h"
#include "nxr/io/classes/made_objects.h"
#include "nxr/io/identity.h"
#include "nxr/io/object_store.h"
#include "nxr/io/task/commands.h"
#include "nxr/io/uuid.h"
#include "nxr/pipelines/definition.h"

namespace nxr::session {

namespace cl = io::classes;
namespace ex = pipelines::expression;
using io::Json;
using Objects = std::map<std::string, std::shared_ptr<cl::Instance>>;

namespace {

// A NODE THE SESSION REALISES: the operation (library row) it is, and how the session makes its outputs from its inputs (by port), its parameters and
// the ids its outputs are made under (by output port)
struct Realisation {
  std::string library_id;
  std::function<Objects(const Objects& in, const Json& with, const std::map<std::string, std::string>& ids)> run;
};

template <class T>
std::shared_ptr<T> as(const Objects& in, const std::string& port, bool required = true) {
  const auto it = in.find(port);
  if (it == in.end() || !it->second) {
    if (required) throw std::invalid_argument("the port '" + port + "' is not given");
    return nullptr;
  }
  auto p = std::dynamic_pointer_cast<T>(it->second);
  if (!p) throw std::invalid_argument("the port '" + port + "' is given an object of another class");
  return p;
}

const std::map<std::string, Realisation>& realisations() {
  static const std::map<std::string, Realisation> r = {
      // the Hodge-Dirac eigensolve of a surface on its intrinsic triangulation: the session's make (L-M01)
      {"geometry.hodge_dirac_eigensolve",
       {"L-M01",
        [](const Objects& in, const Json& with, const std::map<std::string, std::string>& ids) {
          const auto surface = as<cl::Manifold>(in, "surface");
          const auto intrinsic = as<cl::Manifold>(in, "intrinsic", false);
          Json a = with;
          a["intrinsic"] = intrinsic ? Json(intrinsic->id()) : Json();
          // the make's roles and the node's output ports: the eigenvalue line is the port `modes`
          const std::map<std::string, std::string> port_of_role = {{"line", "modes"}, {"eigenvalues", "eigenvalues"}, {"kinds", "kinds"},
                                                                    {"eigenvectors", "eigenvectors"}, {"triangulation", "triangulation"}};
          Json made = Json::object();
          const auto roles = makes::roles("eigensolve", a);
          for (const auto& role : roles) {
            const auto port = ids.find(port_of_role.at(role));
            made[role] = port != ids.end() ? port->second : io::uuid7();
          }
          a["made"] = made;
          const makes::Made objects = makes::eigensolve(surface, intrinsic, a);
          Objects out;
          for (std::size_t k = 0; k < roles.size() && k < objects.size(); ++k) out[port_of_role.at(roles[k])] = objects[k];
          return out;
        }}},
  };
  return r;
}

// `$name` (a whole value) is the parameter's value; `${name}` inside a text is its text
Json substitute(const Json& v, const Json& params) {
  if (v.is_string()) {
    const std::string s = v.get<std::string>();
    if (s.size() > 1 && s[0] == '$' && s[1] != '{' && params.contains(s.substr(1))) return params[s.substr(1)];
    std::string o;
    for (std::size_t i = 0; i < s.size();) {
      if (s.compare(i, 2, "${") == 0) {
        const auto e = s.find('}', i);
        if (e != std::string::npos && params.contains(s.substr(i + 2, e - i - 2))) {
          const Json& p = params[s.substr(i + 2, e - i - 2)];
          o += p.is_string() ? p.get<std::string>() : p.dump();
          i = e + 1;
          continue;
        }
      }
      o += s[i++];
    }
    return o;
  }
  if (v.is_object()) {
    Json o = Json::object();
    for (const auto& [k, x] : v.items()) o[k] = substitute(x, params);
    return o;
  }
  if (v.is_array()) {
    Json o = Json::array();
    for (const auto& x : v) o.push_back(substitute(x, params));
    return o;
  }
  return v;
}

const char* const kClasses[] = {"manifold", "field", "selection", "operator"};

std::string class_of(const Json& spec) {
  for (const char* c : kClasses)
    if (spec.contains(c)) return c;
  throw std::invalid_argument("an input names its class: manifold, field, selection or operator");
}

std::string kind_of(const std::shared_ptr<cl::Instance>& o) {
  if (const auto m = std::dynamic_pointer_cast<cl::Manifold>(o)) return m->kind().value_or("");
  try {
    const Json k = o->property("kind");
    return k.is_string() ? k.get<std::string>() : std::string();
  } catch (const std::exception&) {
    return {};
  }
}

std::shared_ptr<cl::Instance> named(const cl::Subject& s, const std::string& cls, const std::string& name) {
  try {
    if (cls == "manifold") return s.manifold(name);
    if (cls == "field") return s.field(name);
    if (cls == "selection") return s.selection(name);
    return s.operator_(name);
  } catch (const io::Error& e) {
    if (e.code() == io::code::not_found) return nullptr;
    throw;
  }
}

std::vector<std::shared_ptr<cl::Instance>> every(const cl::Subject& s, const std::string& cls) {
  std::vector<std::shared_ptr<cl::Instance>> out;
  if (cls == "manifold") for (auto& x : s.manifolds()) out.push_back(x);
  else if (cls == "field") for (auto& x : s.fields()) out.push_back(x);
  else if (cls == "selection") for (auto& x : s.selections()) out.push_back(x);
  else for (auto& x : s.operators()) out.push_back(x);
  return out;
}

// the bytes a writer takes for an array (a complex value as its two real parts, the last axis)
io::task::ArrayInput bytes_of(const cl::ArraySource& src, const std::string& part) {
  const std::string dt = src.dtype();
  if (dt == "complex64" || dt == "complex128") {
    auto shape = src.shape();
    shape.push_back(2);
    return io::task::ArrayInput::memory(part + ".npy", dt == "complex64" ? "float32" : "float64", shape, src.read());
  }
  return io::task::ArrayInput::memory(part + ".npy", dt, src.shape(), src.read());
}

std::shared_ptr<const cl::ArraySource> array_of(const cl::Node& n, const std::string& part) {
  static const std::map<std::string, std::string> named_as = {{"cells_1", "edges"}, {"cells_2", "faces"}, {"cells_3", "volumes"}};
  try {
    return n.array(part);
  } catch (const io::Error&) {
    const auto it = named_as.find(part);
    if (it == named_as.end()) throw;
    return n.array(it->second);
  }
}

int class_rank(const std::shared_ptr<cl::Instance>& o) {
  if (std::dynamic_pointer_cast<cl::Manifold>(o)) return 0;
  if (std::dynamic_pointer_cast<cl::Operator>(o)) return 2;
  return 1;
}

}  // namespace

std::map<std::string, std::string> realised_nodes() {
  std::map<std::string, std::string> out;
  for (const auto& [node, r] : realisations()) out[node] = r.library_id;
  return out;
}

PipelineRun run_pipeline(const std::shared_ptr<cl::Subject>& subject, const std::string& name_or_path, const Json& given, const std::string& preset) {
  if (!subject) throw std::invalid_argument("run a pipeline on a subject: none is given");
  const ex::Definition declared = ex::load(name_or_path);
  if (declared.scope != "subject") throw std::invalid_argument(declared.name + ": a pipeline of scope '" + declared.scope + "': the session runs subject pipelines in this step");

  // the parameters: the defaults, then the preset's, then the ones given
  Json params = Json::object();
  for (const auto& [k, v] : declared.parameters.items()) params[k] = v;
  if (!preset.empty()) {
    if (!declared.presets.contains(preset)) throw std::invalid_argument(declared.name + ": no preset '" + preset + "'");
    for (const auto& [k, v] : declared.presets[preset].items()) params[k] = v;
  }
  if (!given.is_null())
    for (const auto& [k, v] : given.items()) {
      if (!declared.parameters.contains(k)) throw std::invalid_argument(declared.name + ": it has no parameter '" + k + "'");
      params[k] = v;
    }
  const ex::Definition d = ex::expand(declared, params);
  if (!d.do_.empty() || d.over)
    throw std::invalid_argument(d.name + ": it has a chunk loop over a recording: the session's time loop is not built yet (the runner runs it)");

  // every step realised before anything is read or computed
  for (const auto& u : d.uses())
    if (!realisations().count(u.step))
      throw std::invalid_argument(d.name + ": the step '" + u.step + "' is not yet an operation the session runs (the runner runs this pipeline)");

  PipelineRun run;
  run.pipeline = d.name;
  run.parameters = params;
  const std::string code_version = "pipeline " + d.name + " version " + std::to_string(d.version);

  // the inputs, found through the subject's objects
  Objects things;
  for (const auto& item : d.inputs.items()) {
    const std::string name = item.key();
    const Json& spec = item.value();
    if (spec.contains("when") && !ex::when_holds(spec["when"], params)) continue;
    const std::string cls = class_of(spec);
    const std::string kind = spec[cls].is_string() ? spec[cls].get<std::string>() : std::string("any");
    const Json where = substitute(spec.value("where", Json::object()), params);
    const Json wanted = where.value("name", Json());
    std::shared_ptr<cl::Instance> found;
    auto look = [&] {
      if (wanted.is_string()) return named(*subject, cls, wanted.get<std::string>());
      std::vector<std::shared_ptr<cl::Instance>> of_kind;
      for (auto& o : every(*subject, cls))
        if (kind == "any" || kind_of(o) == kind) of_kind.push_back(o);
      if (of_kind.size() > 1) throw std::invalid_argument(d.name + ": the input '" + name + "': the subject has " + std::to_string(of_kind.size()) + " " + cls + "s of kind " + kind + ": name one");
      return of_kind.empty() ? std::shared_ptr<cl::Instance>() : of_kind.front();
    };
    found = look();
    if (!found && spec.contains("made_by")) {   // made first by its own pipeline, with the parameters it names
      const Json by = substitute(spec["made_by"], params);
      run_pipeline(subject, by.at("pipeline").get<std::string>(), by.value("with", Json::object()));
      found = look();
    }
    if (!found) {
      if (spec.contains("required") && spec["required"] == false) continue;
      throw std::invalid_argument(d.name + ": the input '" + name + "' (" + cls + (wanted.is_string() ? " '" + wanted.get<std::string>() + "'" : " of kind " + kind) +
                                  ") is not in subject " + subject->name() + (spec.contains("hint") ? ": " + spec["hint"].get<std::string>() : std::string()));
    }
    if (wanted.is_string() && kind != "any" && cls == "manifold" && kind_of(found) != kind)
      throw std::invalid_argument(d.name + ": the input '" + name + "' (" + wanted.get<std::string>() + ") is a " + kind_of(found) + ", not a " + kind);
    things[name] = found;
  }

  // the steps: each looked up by its derivation, else computed under the ids its derivation gives
  std::map<std::string, io::Derivation> derivation_of;   // made object id -> its derivation (to keep it with)
  std::map<std::string, std::string> output_of;          // made object id -> its derivation's output port
  for (const auto& u : d.uses()) {
    const Realisation& r = realisations().at(u.step);
    Objects in;
    io::Derivation der;
    der.operator_id = io::library_operator(r.library_id).id();
    der.code_version = code_version;
    der.parameters = substitute(u.with, params);
    for (const auto& [port, thing] : u.ins.items()) {
      if (!thing.is_string()) throw std::invalid_argument(d.name + ": " + u.step + ": the port '" + port + "' names a thing by its name");
      const auto it = things.find(thing.get<std::string>());
      if (it == things.end()) continue;   // an input this run has none of (left out by its `when`)
      in[port] = it->second;
      der.inputs[port] = {it->second->id()};
    }
    const std::string did = der.id();
    Objects outs;
    bool all_found = true;
    for (const auto& port : u.outs) {
      auto o = subject->made_by(did, port);
      if (!o) { all_found = false; break; }
      outs[port] = o;
    }
    if (all_found && !u.outs.empty()) {
      run.found.push_back(u.step);
    } else {
      std::map<std::string, std::string> ids;
      for (const auto& port : u.outs) ids[port] = io::made_id(did, port);
      outs = r.run(in, der.parameters, ids);
      for (const auto& [port, o] : outs) {
        if (!o || o->id() != io::made_id(did, port)) continue;   // an object the step makes beside its outputs keeps the id it was made with
        derivation_of[o->id()] = der;
        output_of[o->id()] = port;
      }
      run.computed.push_back(u.step);
    }
    for (const auto& port : u.outs) {
      const auto it = outs.find(port);
      if (it == outs.end() || !it->second) throw std::invalid_argument(d.name + ": " + u.step + " made no '" + port + "'");
      things[port] = it->second;
    }
  }

  // the outputs, kept in the subject's store with their derivations, what each names kept before it
  std::vector<std::pair<std::string, std::shared_ptr<cl::Instance>>> outputs;
  for (const auto& [name, spec] : d.outputs.items()) {
    if (spec.contains("when") && !ex::when_holds(spec["when"], params)) continue;
    const auto it = things.find(name);
    if (it == things.end()) throw std::invalid_argument(d.name + ": the output '" + name + "' is made by no step");
    outputs.emplace_back(name, it->second);
  }
  std::stable_sort(outputs.begin(), outputs.end(), [](const auto& a, const auto& b) { return class_rank(a.second) < class_rank(b.second); });
  const std::string folder = subject->dataset_instance()->folder().string();
  for (const auto& [name, object] : outputs) {
    // its name: `$parameter`, `{parameter}` or `{input}` filled; a `{…}` nothing fills takes the made object's own name
    std::string kept_as = substitute(Json(d.outputs[name].value("name", name)), params).get<std::string>();
    for (std::size_t a; (a = kept_as.find('{')) != std::string::npos;) {
      const auto e = kept_as.find('}', a);
      if (e == std::string::npos) break;
      const std::string k = kept_as.substr(a + 1, e - a - 1);
      std::string with;
      if (params.contains(k) && params[k].is_string()) with = params[k].get<std::string>();
      else if (const auto t = things.find(k); t != things.end()) with = t->second->name();
      else { kept_as = object->name(); break; }
      kept_as.replace(a, e - a + 1, with);
    }
    run.outputs[name] = object;
    run.names[name] = kept_as;
    if (!derivation_of.count(object->id())) continue;   // found by its derivation: kept already
    std::vector<io::ObjectRecord> records = cl::records_for(object->id());
    for (auto& rec : records)
      if (const auto dv = derivation_of.find(rec.id()); dv != derivation_of.end()) {
        const std::string id = rec.id();
        rec.source.reset();
        rec.derivation = dv->second;
        rec.output = output_of.at(id);
      }
    io::task::KeepObjectRequest rq;
    rq.dataset = folder;
    rq.subject = subject->name();
    rq.name = kept_as;
    rq.id = object->id();
    rq.records = std::move(records);
    rq.created_by = "nxr-neuro session: pipeline " + d.name;
    const auto node = std::dynamic_pointer_cast<cl::Node>(object);
    for (const auto& a : rq.records.back().arrays) {
      if (a.value("layout", std::string()) == "analytic") continue;
      const std::string part = a.value("part", std::string());
      rq.arrays[part] = bytes_of(*array_of(*node, part), part);
    }
    io::task::keep_object(rq);
  }
  return run;
}

}  // namespace nxr::session
