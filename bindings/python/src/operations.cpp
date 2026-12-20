// nxr::operators' operations library for Python (compute/include/nxr/core/operation.h): the declarations, read only, as plain dicts; the lookups
// are in nxr_neuro/operations.py. A face: the library called, no logic.
#include <nanobind/nanobind.h>
#include <nanobind/stl/map.h>
#include <nanobind/stl/shared_ptr.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/vector.h>

#include "nxr/core/operation.h"
#include "nxr/io/classes/classes.h"
#include "nxr/session/describe.h"
#include "nxr/session/stored_composition.h"
#include "nxr/session/pipeline.h"
#include "nxr/session/session.h"

namespace nb = nanobind;
using namespace nb::literals;

namespace nxrpy {

namespace {

namespace op = nxr::operators;

nb::list strings(const std::vector<std::string>& v) {
  nb::list out;
  for (const auto& s : v) out.append(s);
  return out;
}

nb::dict end(const op::OperationEnd& e) {
  nb::dict out;
  out["manifold"] = e.manifold;
  out["cells"] = e.cells;
  out["value"] = e.value;
  return out;
}

nb::dict declaration(const op::OperationDeclaration& d) {
  nb::dict out;
  out["id"] = d.id;
  out["name"] = d.name;
  out["family"] = d.family;
  out["layer"] = d.layer;
  out["toolbox"] = d.toolbox;
  out["tags"] = strings(d.tags);
  out["from"] = end(d.from);
  out["to"] = end(d.to);
  out["linear"] = d.linear;
  out["part_of"] = d.part_of;
  nb::list forms;
  for (const auto& f : d.forms) {
    nb::dict form;
    form["basis"] = f.basis;
    form["exact"] = f.exact;
    form["name"] = f.name;
    nb::list functions;
    for (const auto& fn : f.functions) {
      nb::dict x;
      x["function"] = fn.function;
      x["file"] = fn.file;
      functions.append(x);
    }
    form["functions"] = functions;
    forms.append(form);
  }
  out["forms"] = forms;
  nb::list realisations;
  for (const auto& r : d.realisations) {
    nb::dict x;
    x["engine"] = r.engine;
    x["function"] = r.function;
    x["file"] = r.file;
    realisations.append(x);
  }
  out["realisations"] = realisations;
  return out;
}

nb::list operations() {
  nb::list out;
  for (const auto& d : op::operationLibrary()) out.append(declaration(d));
  return out;
}

nb::dict lists() {
  nb::dict out;
  out["families"] = strings(op::operationFamilies());
  nb::list toolboxes;
  for (const auto& t : op::operationToolboxes()) toolboxes.append(nb::make_tuple(t.name, t.layer));
  out["toolboxes"] = toolboxes;
  out["tags"] = strings(op::operationTags());
  out["manifold_kinds"] = strings(op::operationManifoldKinds());
  out["value_types"] = strings(op::operationValueTypes());
  return out;
}

namespace cl = nxr::io::classes;

nxr::session::Composition composition_of(const nb::dict& c) {
  nxr::session::Composition out;
  if (c.contains("fields")) for (nb::handle f : nb::cast<nb::list>(c["fields"])) out.fields.push_back(nb::cast<std::shared_ptr<cl::Field>>(f));
  for (nb::handle h : nb::cast<nb::list>(c["steps"])) {
    const nb::dict s = nb::cast<nb::dict>(h);
    nxr::session::Step step;
    step.op = nb::cast<std::shared_ptr<cl::Operator>>(s["operator"]);
    if (s.contains("inputs")) step.inputs = nb::cast<std::map<std::string, std::string>>(s["inputs"]);
    if (s.contains("output")) step.output = nb::cast<std::string>(s["output"]);
    if (s.contains("name")) step.name = nb::cast<std::string>(s["name"]);
    out.steps.push_back(std::move(step));
  }
  if (c.contains("held")) out.held = nb::cast<std::vector<std::string>>(c["held"]);
  return out;
}

nb::dict dict_of(const nxr::session::Composition& c) {
  nb::dict out;
  nb::list fields, steps;
  for (const auto& f : c.fields) fields.append(f);
  for (const auto& s : c.steps) {
    nb::dict d;
    d["operator"] = s.op;
    d["inputs"] = s.inputs;
    d["output"] = s.output;
    d["name"] = s.name;
    steps.append(d);
  }
  out["fields"] = fields;
  out["steps"] = steps;
  out["held"] = c.held;
  return out;
}

// host arrays by id; an array on a device stays there (None: its engine holds it)
nb::dict host_arrays(const std::map<std::string, std::shared_ptr<const cl::ArraySource>>& sources) {
  nb::module_ np = nb::module_::import_("numpy");
  nb::dict arrays;
  for (const auto& [id, src] : sources) {
    if (cl::device_buffer(*src)) { arrays[id.c_str()] = nb::none(); continue; }
    const auto bytes = src->read();
    nb::object flat = np.attr("frombuffer")(nb::bytes(reinterpret_cast<const char*>(bytes.data()), bytes.size()), src->dtype()).attr("copy")();
    arrays[id.c_str()] = flat.attr("reshape")(nb::cast(src->shape()));
  }
  return arrays;
}

std::map<std::string, std::shared_ptr<cl::Field>> fields_of(const nb::dict& inputs) {
  std::map<std::string, std::shared_ptr<cl::Field>> out;
  for (auto [k, v] : inputs) out[nb::cast<std::string>(k)] = nb::cast<std::shared_ptr<cl::Field>>(v);
  return out;
}

}  // namespace

op::OperationEnd end_of(const nb::object& o) {
  op::OperationEnd e;
  if (o.is_none()) return e;
  const nb::dict d = nb::cast<nb::dict>(o);
  if (d.contains("manifold")) e.manifold = nb::cast<std::string>(d["manifold"]);
  if (d.contains("cells")) e.cells = nb::cast<std::string>(d["cells"]);
  if (d.contains("value")) e.value = nb::cast<std::string>(d["value"]);
  return e;
}

nb::list search(const std::vector<std::string>& words, const nb::object& from, const nb::object& to, int linear, const std::string& engine,
                const std::string& lacks_engine, int layer, const std::string& toolbox) {
  op::OperationQuery q;
  q.words = words;
  q.from = end_of(from);
  q.to = end_of(to);
  q.linear = linear;
  q.engine = engine;
  q.lacks_engine = lacks_engine;
  q.layer = layer;
  q.toolbox = toolbox;
  nb::list out;
  for (const auto* d : op::searchOperations(q)) out.append(declaration(*d));
  return out;
}

nb::list coverage() {
  nb::list out;
  for (const auto& r : op::operationCoverage()) {
    nb::dict row;
    row["id"] = r.id;
    row["name"] = r.name;
    row["toolbox"] = r.toolbox;
    row["named_form"] = r.named_form;
    row["engines"] = strings(r.engines);
    out.append(row);
  }
  return out;
}

void bind_operations(nb::module_& m) {
  m.def("operators_searchOperations", &search, "words"_a, "from_"_a.none(), "to"_a.none(), "linear"_a, "engine"_a, "lacks_engine"_a, "layer"_a, "toolbox"_a,
        "the operations a query finds, best first (nxr/core/operation.h, searchOperations)");
  m.def("operators_operationCoverage", &coverage, "one row an operation: which engines realise it, and whether an engine runs it from a description");
  m.def("operators_operationEngines", [] { return strings(op::operationEngines()); }, "every engine named in the declarations, C++ first");
  // the names are the library's (nxr::operators::<word> -> operators_<word>); the controlled lists are one dict
  m.def("operators_operationLibrary", &operations, "every declared operation of the library, as dicts (read only)");
  m.def("operators_operationLists", &lists, "the controlled lists: families, toolboxes with their layers, tags, manifold kinds, value types");
  m.def("operators_libraryTable", &op::libraryTable, "the library's table (CSV) written from the declarations");
  // THE ONE DESCRIPTION over the session's objects (nxr/session/describe.h): a composition {fields: [Field], steps: [{operator, inputs, output, name}], held};
  // refused: ValueError naming the operator
  m.def("session_check_fits", [](nb::dict composition) { return nxr::session::check_fits(composition_of(composition)).dump(); }, "composition"_a,
        "the fields of a composition of Operators applied to Fields (inputs, then each output), checked on attributes; JSON text");
  m.def("session_describe", [](nb::dict composition) {
          const auto d = nxr::session::describe(composition_of(composition));
          return nb::make_tuple(d.document.dump(), host_arrays(d.arrays));
        }, "composition"_a, "the composition, composed first, as the document an engine runs ($defs.description, version 1; JSON text) and its host arrays by id");
  m.def("session_execute", [](nb::dict composition, bool record) {
          nb::dict out;
          nxr::io::Json measured;
          std::map<std::string, std::shared_ptr<cl::Instance>> made_by_id;
          {
            const auto c = composition_of(composition);
            nb::gil_scoped_release free;   // the run holds no Python object: other threads go on
            made_by_id = nxr::session::execute(c, record ? &measured : nullptr);
          }
          for (const auto& [id, made] : made_by_id) {
            if (auto f = std::dynamic_pointer_cast<cl::Field>(made)) out[id.c_str()] = nb::cast(f);
            else out[id.c_str()] = nb::cast(std::dynamic_pointer_cast<cl::Selection>(made));
          }
          return nb::make_tuple(out, record ? nb::cast(measured.dump()) : nb::none());
        }, "composition"_a, "record"_a = false,
        "the composition run by the C++ engine: (its held outputs by id, a Field each (a threshold: the Selection of the cells it keeps); with `record`, what the run "
        "measured as JSON text: each step's form and seconds, the total, the engine's peak bytes)");
  // A STORED COMPOSITION READ BY THE CORE (nxr/session/stored_composition.h): the definition, the composition it describes, the placement arithmetic and the run by name
  m.def("session_read_definition", [](const std::shared_ptr<cl::Subject>& subject, const std::string& name) { return nxr::session::read_definition(subject, name).dump(); },
        "subject"_a, "name"_a = "composition", "the definition stored as the field `name` of a subject; JSON text");
  m.def("session_stored_composition", [](const std::shared_ptr<cl::Subject>& subject, const std::string& definition, const nb::dict& inputs, const std::string& bindings) {
          std::map<std::string, nxr::io::Json> given;
          const nxr::io::Json parsed = nxr::io::Json::parse(bindings);   // named: items() of a temporary dangles
          for (const auto& [k, v] : parsed.items()) given[k] = v;
          return dict_of(nxr::session::stored_composition(subject, nxr::io::Json::parse(definition), fields_of(inputs), given));
        }, "subject"_a, "definition"_a, "inputs"_a, "bindings"_a,
        "the composition ({fields, steps, held}) a definition (JSON text) describes, from a subject's objects, the fields a run gives and its bindings (JSON text: name -> number or list)");
  m.def("session_registered_bindings", [](const std::shared_ptr<cl::Subject>& subject, const std::string& definition, const std::shared_ptr<cl::Manifold>& moving,
                                          const std::vector<double>& transition) {
          nxr::io::Json out = nxr::io::Json::object();
          for (const auto& [k, v] : nxr::session::registered_bindings(subject, nxr::io::Json::parse(definition), moving, transition)) out[k] = v;
          return out.dump();
        }, "subject"_a, "definition"_a, "moving"_a, "transition"_a,
        "the bindings `affine`, `placement_weights`, `placement_bias` of a run from a registration's 12 numbers (JSON text)");
  m.def("session_describe_stored_composition", [](const std::shared_ptr<cl::Subject>& subject, const std::string& name, const nb::dict& inputs, const std::string& moving,
                                                  const std::vector<double>& transition, const std::string& bindings) {
          const auto given_inputs = fields_of(inputs);
          std::map<std::string, nxr::io::Json> given;
          const nxr::io::Json parsed = nxr::io::Json::parse(bindings);   // named: items() of a temporary dangles
          for (const auto& [k, v] : parsed.items()) given[k] = v;
          nxr::session::StoredDescription d;
          {
            nb::gil_scoped_release free;
            d = nxr::session::describe_stored_composition(subject, name, given_inputs, moving, transition, given);
          }
          return nb::make_tuple(d.description.document.dump(), host_arrays(d.description.arrays), host_arrays(d.inputs));
        }, "subject"_a, "name"_a, "inputs"_a, "moving"_a, "transition"_a, "bindings"_a,
        "a stored composition checked and described, not run: (the document an engine runs as JSON text, the Operators' arrays by id, the values of the fields it reads by id)");
  m.def("session_run_stored_composition", [](const std::shared_ptr<cl::Subject>& subject, const std::string& name, const nb::dict& inputs, const std::string& moving,
                                             const std::vector<double>& transition) {
          const auto given = fields_of(inputs);
          nxr::session::StoredRun run;
          {
            nb::gil_scoped_release free;
            run = nxr::session::run_stored_composition(subject, name, given, moving, transition);
          }
          nb::dict out;
          for (const auto& [label, id] : run.held) out[label.c_str()] = nb::cast(std::dynamic_pointer_cast<cl::Field>(run.outputs.at(id)));
          return nb::make_tuple(out, run.record.dump());
        }, "subject"_a, "name"_a, "inputs"_a, "moving"_a, "transition"_a,
        "a stored composition run by name: (its held outputs by label, what the run measured as JSON text)");
  // A PIPELINE RUN BY THE SESSION (nxr/session/pipeline.h) on a subject, with the subjects opened by reference its `reference` inputs are found in
  // `store`: the caller's store options as JSON text ({"default": V, "intermediates": V, NAME: V}; null: the defaults); `session`: the session whose objects in play are looked up
  // and that holds what is stored `session` and records the run's derivations (none: the run keeps its own); `missing`: recompute (the default) or refuse an input kept as a recipe
  m.def("session_run_pipeline", [](const std::shared_ptr<cl::Subject>& subject, const std::string& name, const std::string& parameters, const std::vector<std::shared_ptr<cl::Subject>>& references,
                                   const std::string& store, nxr::session::Session* session, const std::string& missing) {
          nxr::session::PipelineRun run;
          {
            nb::gil_scoped_release free;
            run = nxr::session::run_pipeline(subject, name, nxr::io::Json::parse(parameters), "", references, nxr::io::StoreOptions::from_json(nxr::io::Json::parse(store)), session,
                                             nxr::io::missing_from(missing));
          }
          nb::dict out;
          nb::list computed, found;
          for (const auto& [k, v] : run.outputs) out[k.c_str()] = nb::cast(v);
          for (const auto& c : run.computed) computed.append(c);
          for (const auto& c : run.found) found.append(c);
          return nb::make_tuple(out, computed, found);
        }, "subject"_a, "name"_a, "parameters"_a, "references"_a = std::vector<std::shared_ptr<cl::Subject>>{}, "store"_a = "null", nb::arg("session").none() = nb::none(), "missing"_a = "recompute",
        "a pipeline run on a subject: (its outputs by name, the steps computed, the steps found by derivation)");
  m.def("session_convolution_grid", [](const std::shared_ptr<cl::Manifold>& input, std::int64_t kernel, std::int64_t stride, std::int64_t pad, bool transpose,
                                       const std::string& name, const std::string& id) { return nxr::session::convolution_grid(input, kernel, stride, pad, transpose, name, id); },
        "input"_a, "kernel"_a, "stride"_a = 1, "pad"_a = 0, "transpose"_a = false, "name"_a = "", "id"_a = "",
        "THE OUTPUT VOLUME OF A CONVOLUTION (L-F02): the lattice a kernel makes from `input` (a volume), shaped as torch's conv3d / conv_transpose3d and placed where "
        "each output voxel's window is centred (nxr/session/describe.h, convolution_grid): the to manifold a convolution's check_fits accepts");
  m.def("session_compose", &nxr::session::compose, "outer"_a, "inner"_a, "name"_a = "", "id"_a = "",
        "outer after inner as ONE Operator; only linear Operators compose (ValueError otherwise)");
}

}  // namespace nxrpy
