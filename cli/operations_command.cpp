// nxr-neuro list operations: the operations library (compute/include/nxr/core/operation.h), read only. Every filter is the library's own search
// (searchOperations); --coverage gives which engines realise each operation; --table the library's table (CSV); --id one declaration.
#include <sstream>
#include <string>
#include <vector>

#include "cli.h"
#include "nxr/core/operation.h"
#include "nxr/io/errors.h"

namespace op = nxr::operators;
using nxr::io::Error;
namespace code = nxr::io::code;
using cli::Json;

namespace {

Json endJson(const op::OperationEnd& e) { return Json{{"manifold", e.manifold}, {"cells", e.cells}, {"value", e.value}}; }

op::OperationEnd endOf(const std::string& text) {   // "kind:cells:value", an empty part for any
  op::OperationEnd e;
  std::vector<std::string> parts;
  std::stringstream in(text);
  std::string part;
  while (std::getline(in, part, ':')) parts.push_back(part);
  if (parts.size() > 0) e.manifold = parts[0];
  if (parts.size() > 1) e.cells = parts[1];
  if (parts.size() > 2) e.value = parts[2];
  return e;
}

Json declarationJson(const op::OperationDeclaration& d) {
  Json forms = Json::array(), realisations = Json::array();
  for (const auto& f : d.forms) {
    Json functions = Json::array();
    for (const auto& fn : f.functions) functions.push_back(Json{{"function", fn.function}, {"file", fn.file}});
    forms.push_back(Json{{"basis", f.basis}, {"exact", f.exact}, {"name", f.name}, {"functions", functions}});
  }
  for (const auto& r : d.realisations) realisations.push_back(Json{{"engine", r.engine}, {"function", r.function}, {"file", r.file}});
  return Json{{"id", d.id}, {"name", d.name}, {"family", d.family}, {"layer", d.layer}, {"toolbox", d.toolbox}, {"tags", d.tags},
              {"from", endJson(d.from)}, {"to", endJson(d.to)}, {"linear", d.linear}, {"part_of", d.part_of}, {"forms", forms},
              {"realisations", realisations}};
}

}  // namespace

namespace cli {

int list_operations_main(const std::vector<std::string>& rest) {
  const std::string prog = "nxr-neuro list operations";
  const Args a = parse(prog, rest, {"--id", "--words", "--from", "--to", "--engine", "--lacks-engine", "--layer", "--toolbox"},
                       {"--linear", "--nonlinear", "--coverage", "--table"}, {});
  if (a.flag.count("--table")) {
    for (const char* o : {"--id", "--words", "--from", "--to", "--engine", "--lacks-engine", "--layer", "--toolbox"})
      if (a.maybe(o)) throw Usage(prog + ": error: --table is the whole library's table; " + o + " searches it (leave out --table)");
    if (a.flag.count("--linear") || a.flag.count("--nonlinear") || a.flag.count("--coverage"))
      throw Usage(prog + ": error: --table is the whole library's table; leave out --table to search or list coverage");
    emit_result(Json{{"stage", "result"}, {"table", op::libraryTable()}});
    return 0;
  }
  if (a.flag.count("--coverage")) {
    Json rows = Json::array();
    for (const auto& r : op::operationCoverage())
      rows.push_back(Json{{"id", r.id}, {"name", r.name}, {"toolbox", r.toolbox}, {"named_form", r.named_form}, {"engines", r.engines}});
    emit_result(Json{{"stage", "result"}, {"engines", op::operationEngines()}, {"coverage", rows}});
    return 0;
  }
  if (const auto id = a.maybe("--id")) {
    const auto* d = op::findOperation(*id);
    if (!d) throw Error(code::not_found, "list operations: no operation " + *id + " is declared");
    emit_result(Json{{"stage", "result"}, {"operation", declarationJson(*d)}});
    return 0;
  }
  if (a.flag.count("--linear") && a.flag.count("--nonlinear")) throw Usage(prog + ": error: --linear and --nonlinear exclude each other");
  op::OperationQuery q;
  if (const auto w = a.maybe("--words")) {
    std::stringstream in(*w);
    std::string word;
    while (in >> word) q.words.push_back(word);
  }
  if (const auto f = a.maybe("--from")) q.from = endOf(*f);
  if (const auto t = a.maybe("--to")) q.to = endOf(*t);
  if (a.flag.count("--linear")) q.linear = 1;
  if (a.flag.count("--nonlinear")) q.linear = 0;
  if (const auto e = a.maybe("--engine")) q.engine = *e;
  if (const auto e = a.maybe("--lacks-engine")) q.lacks_engine = *e;
  if (const auto l = a.maybe("--layer")) q.layer = std::stoi(*l);
  if (const auto t = a.maybe("--toolbox")) q.toolbox = *t;
  Json found = Json::array();
  for (const auto* d : op::searchOperations(q))
    found.push_back(Json{{"id", d->id}, {"name", d->name}, {"toolbox", d->toolbox}, {"from", endJson(d->from)}, {"to", endJson(d->to)},
                         {"linear", d->linear}});
  emit_result(Json{{"stage", "result"}, {"operations", found}});
  return 0;
}

}  // namespace cli
