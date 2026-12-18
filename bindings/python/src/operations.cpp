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
          nb::module_ np = nb::module_::import_("numpy");
          nb::dict arrays;
          for (const auto& [id, src] : d.arrays) {   // host arrays by id; an array on a device stays there (None: its engine holds it)
            if (cl::device_buffer(*src)) { arrays[id.c_str()] = nb::none(); continue; }
            const auto bytes = src->read();
            nb::object flat = np.attr("frombuffer")(nb::bytes(reinterpret_cast<const char*>(bytes.data()), bytes.size()), src->dtype()).attr("copy")();
            arrays[id.c_str()] = flat.attr("reshape")(nb::cast(src->shape()));
          }
          return nb::make_tuple(d.document.dump(), arrays);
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
  m.def("session_convolution_grid", [](const std::shared_ptr<cl::Manifold>& input, std::int64_t kernel, std::int64_t stride, std::int64_t pad, bool transpose,
                                       const std::string& name, const std::string& id) { return nxr::session::convolution_grid(input, kernel, stride, pad, transpose, name, id); },
        "input"_a, "kernel"_a, "stride"_a = 1, "pad"_a = 0, "transpose"_a = false, "name"_a = "", "id"_a = "",
        "THE OUTPUT VOLUME OF A CONVOLUTION (L-F02): the lattice a kernel makes from `input` (a volume), shaped as torch's conv3d / conv_transpose3d and placed where "
        "each output voxel's window is centred (nxr/session/describe.h, convolution_grid): the to manifold a convolution's check_fits accepts");
  m.def("session_compose", &nxr::session::compose, "outer"_a, "inner"_a, "name"_a = "", "id"_a = "",
        "outer after inner as ONE Operator; only linear Operators compose (ValueError otherwise)");
}

}  // namespace nxrpy
