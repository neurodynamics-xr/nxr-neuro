// nxr::operators' operations library for WebAssembly (compute/include/nxr/core/operation.h): the declarations, read only, as plain objects with the
// same fields as the Python module's dicts (bindings/python/src/operations.cpp), under the toolbox name `operators.<function>`.
//
//   OperationDeclaration { id, name, family, layer, toolbox, tags: string[], from, to: { manifold, cells, value }, linear, part_of,
//                          forms: { basis, exact, name, functions: { function, file }[] }[], realisations: { engine, function, file }[] }
#include <emscripten/bind.h>
#include <emscripten/val.h>

#include <string>
#include <vector>

#include "nxr/core/operation.h"

namespace {

namespace op = nxr::operators;
using emscripten::val;

val strings(const std::vector<std::string>& v) {
  val out = val::array();
  for (const auto& s : v) out.call<void>("push", s);
  return out;
}

val end(const op::OperationEnd& e) {
  val out = val::object();
  out.set("manifold", e.manifold);
  out.set("cells", e.cells);
  out.set("value", e.value);
  return out;
}

val declaration(const op::OperationDeclaration& d) {
  val out = val::object();
  out.set("id", d.id);
  out.set("name", d.name);
  out.set("family", d.family);
  out.set("layer", d.layer);
  out.set("toolbox", d.toolbox);
  out.set("tags", strings(d.tags));
  out.set("from", end(d.from));
  out.set("to", end(d.to));
  out.set("linear", d.linear);
  out.set("part_of", d.part_of);
  val forms = val::array();
  for (const auto& f : d.forms) {
    val form = val::object();
    form.set("basis", f.basis);
    form.set("exact", f.exact);
    form.set("name", f.name);
    val functions = val::array();
    for (const auto& fn : f.functions) {
      val x = val::object();
      x.set("function", fn.function);
      x.set("file", fn.file);
      functions.call<void>("push", x);
    }
    form.set("functions", functions);
    forms.call<void>("push", form);
  }
  out.set("forms", forms);
  val realisations = val::array();
  for (const auto& r : d.realisations) {
    val x = val::object();
    x.set("engine", r.engine);
    x.set("function", r.function);
    x.set("file", r.file);
    realisations.call<void>("push", x);
  }
  out.set("realisations", realisations);
  return out;
}

}  // namespace

EMSCRIPTEN_BINDINGS(nxr_compute_wasm_operations) {
  using emscripten::function;
  function("operators.operationLibrary", +[]() {
    val out = val::array();
    for (const auto& d : op::operationLibrary()) out.call<void>("push", declaration(d));
    return out;
  });
  // the declaration with this library id, or null
  function("operators.findOperation", +[](std::string id) {
    const auto* d = op::findOperation(id);
    return d ? declaration(*d) : val::null();
  });
  function("operators.libraryTable", +[]() { return op::libraryTable(); });
}
