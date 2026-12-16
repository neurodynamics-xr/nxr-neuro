// nxr::operators' operations library for Python (compute/include/nxr/operators/operation.h): the declarations, read only, as plain dicts; the lookups
// are in nxr_neuro/operations.py. A face: the library called, no logic.
#include <nanobind/nanobind.h>
#include <nanobind/stl/string.h>

#include "nxr/operators/operation.h"

namespace nb = nanobind;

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

}  // namespace

void bind_operations(nb::module_& m) {
  // the names are the library's (nxr::operators::<word> -> operators_<word>); the controlled lists are one dict
  m.def("operators_operationLibrary", &operations, "every declared operation of the library, as dicts (read only)");
  m.def("operators_operationLists", &lists, "the controlled lists: families, toolboxes with their layers, tags, manifold kinds, value types");
  m.def("operators_libraryTable", &op::libraryTable, "the library's table (CSV) written from the declarations");
}

}  // namespace nxrpy
