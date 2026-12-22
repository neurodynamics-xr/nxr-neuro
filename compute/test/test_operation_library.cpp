// THE OPERATIONS LIBRARY IN CODE (nxr/core/operation.h):
//   1. the declarations are complete and consistent: ids unique; family, toolbox, layer, tags, manifold kinds and value types from the controlled lists;
//      every form realised by at least one function, which is also a C++ realisation (or, a named form only declared, its `exact` "not yet realised"); every named C++ function present in its file;
//   2. the lookups (by id, family, toolbox, tag, a form's name) and the table written from the declarations;
//   3. with NXR_OPERATIONS_LIBRARY set to a table of the library (CSV with the columns op_id, family, layer, home_toolbox, canonical_cell,
//      canonical_spectral), every disagreement is REPORTED (a row realised here with no declaration; a declaration the table lacks; a different family,
//      layer or toolbox). A report, not a failure: the table is reconciled by its maintainers. Skipped when the variable is unset.
#include <algorithm>
#include <cstdlib>
#include <fstream>
#include <map>
#include <regex>
#include <set>
#include <sstream>
#include <string>
#include <vector>

#include "check.h"
#include "nxr/core/operation.h"

namespace ops = nxr::operators;

namespace {

template <class... Args>
void fail(const char* format, Args... args) {
  std::printf(format, args...);
  ++nxrtest::failures();
}

bool contains(const std::vector<std::string>& v, const std::string& s) { return std::find(v.begin(), v.end(), s) != v.end(); }

std::string readFile(const std::string& path) {
  std::ifstream f(path, std::ios::binary);
  if (!f) return {};
  std::ostringstream s;
  s << f.rdbuf();
  return s.str();
}

// a function is present in its file: a registered node or a binding entry ("spectral.isoline") as a whole quoted name, a bound method
// ("LinearOperator.compose") by its class and its quoted method; a C++ name (with its namespace, "query::point", or not) by its last part as a word
bool namedIn(const std::string& function, const std::string& source) {
  if (const auto dot = function.find('.'); dot != std::string::npos)
    return source.find("\"" + function + "\"") != std::string::npos ||
           (source.find(function.substr(0, dot)) != std::string::npos && source.find("\"" + function.substr(dot + 1) + "\"") != std::string::npos);
  if (source.find(function) != std::string::npos) return true;
  const auto at = function.rfind("::");
  const std::string last = at == std::string::npos ? function : function.substr(at + 2);
  return std::regex_search(source, std::regex("\\b" + last + "\\b"));
}

std::vector<std::vector<std::string>> readCsv(const std::string& text) {
  std::vector<std::vector<std::string>> rows(1);
  std::string field;
  bool quoted = false;
  for (std::size_t i = 0; i < text.size(); ++i) {
    const char c = text[i];
    if (quoted) {
      if (c == '"' && i + 1 < text.size() && text[i + 1] == '"') field += '"', ++i;
      else if (c == '"') quoted = false;
      else field += c;
    } else if (c == '"') quoted = true;
    else if (c == ',') rows.back().push_back(field), field.clear();
    else if (c == '\n') rows.back().push_back(field), field.clear(), rows.emplace_back();
    else if (c != '\r') field += c;
  }
  if (!field.empty() || !rows.back().empty()) rows.back().push_back(field);
  if (rows.back().empty()) rows.pop_back();
  return rows;
}

void checkDeclarations() {
  const auto& lib = ops::operationLibrary();
  CHECK(lib.size() > 100);
  std::map<std::string, int> layerOf;
  for (const auto& t : ops::operationToolboxes()) layerOf[t.name] = t.layer;
  std::set<std::string> ids;
  for (const auto& d : lib) {
    const std::string at = d.id + ": ";
    if (!ids.insert(d.id).second) fail("  %sthe id is declared twice\n", at.c_str());
    CHECK(d.id.rfind("L-", 0) == 0 && !d.name.empty());
    if (!contains(ops::operationFamilies(), d.family)) fail("  %sfamily '%s' is not in the list\n", at.c_str(), d.family.c_str());
    if (!layerOf.count(d.toolbox)) fail("  %stoolbox '%s' is not in the list\n", at.c_str(), d.toolbox.c_str());
    else if (layerOf[d.toolbox] != d.layer) fail("  %slayer %d, its toolbox's is %d\n", at.c_str(), d.layer, layerOf[d.toolbox]);
    for (const auto& t : d.tags)
      if (!contains(ops::operationTags(), t)) fail("  %stag '%s' is not in the list\n", at.c_str(), t.c_str());
    for (const auto* e : {&d.from, &d.to}) {
      if (!contains(ops::operationManifoldKinds(), e->manifold)) fail("  %smanifold kind '%s'\n", at.c_str(), e->manifold.c_str());
      if (!contains(ops::operationValueTypes(), e->value)) fail("  %svalue type '%s'\n", at.c_str(), e->value.c_str());
      CHECK(!e->cells.empty());
    }
    CHECK(d.part_of.empty() || d.part_of.rfind("L-", 0) == 0);
    CHECK(!d.forms.empty());
    for (const auto& f : d.forms) {
      CHECK(f.basis == "cells" || f.basis == "spectral");
      // a form is realised by functions here, or (a named form an engine runs from a description) by another engine under its name
      bool namedElsewhere = false;
      for (const auto& r : d.realisations) namedElsewhere = namedElsewhere || (!f.name.empty() && r.engine != "C++" && r.function == f.name);
      // a DECLARED form not realised yet says so in its `exact` ("not yet realised"): a named form of the library with no engine running it
      const bool declaredOnly = f.functions.empty() && f.exact == "not yet realised" && !f.name.empty();
      if (f.functions.empty() && !namedElsewhere && !declaredOnly) fail("  %sa form with no function here and no engine realising it by name\n", at.c_str());
      if (!f.name.empty() && ops::findOperationOfForm(f.name) != &d) fail("  %sthe form name %s is declared twice\n", at.c_str(), f.name.c_str());
      for (const auto& fn : f.functions) {
        bool realised = false;
        for (const auto& r : d.realisations) realised = realised || (r.engine == "C++" && r.function == fn.function && r.file == fn.file);
        if (!realised) fail("  %sform function %s is not among its C++ realisations\n", at.c_str(), fn.function.c_str());
      }
    }
    for (const auto& r : d.realisations) {
      CHECK(!r.engine.empty() && !r.function.empty());
      if (r.engine != "C++") {
        CHECK(r.file.empty());
        continue;
      }
      const std::string source = readFile(std::string(NXR_REPO_ROOT) + "/" + r.file);
      if (source.empty()) fail("  %s%s: no file %s\n", at.c_str(), r.function.c_str(), r.file.c_str());
      else if (!namedIn(r.function, source)) fail("  %s%s is not in %s\n", at.c_str(), r.function.c_str(), r.file.c_str());
    }
  }
}

void checkLookupsAndTable() {
  const auto* d0 = ops::findOperation("L-D01");
  CHECK(d0 && d0->family == "differential" && d0->toolbox == "exterior calculus" && d0->linear);
  CHECK(d0 && d0->from.cells == "0" && d0->to.cells == "1");
  CHECK(ops::findOperation("L-none") == nullptr);
  // the forms an engine runs by name (a compute graph's node forms), each under its declared operation
  for (const auto& [form, id] : std::vector<std::pair<std::string, std::string>>{{"convolution", "L-F02"}, {"dense", "L-O01"}, {"add", "L-P02"},
                                                                                   {"multiply", "L-P02"}, {"maximum", "L-P02"}, {"neighbour_sum", "L-E12"},
                                                                                   {"sample_at_points", "L-M25"}, {"restriction", "L-M14"}}) {
    const auto* d = ops::findOperationOfForm(form);
    CHECK(d && d->id == id);
  }
  CHECK(ops::findOperationOfForm("") == nullptr && ops::findOperationOfForm("no such form") == nullptr);
  for (const auto* d : ops::operationsOfFamily("differential")) CHECK(d->family == "differential");
  CHECK(!ops::operationsOfToolbox("exterior calculus").empty());
  CHECK(!ops::operationsTagged("eigensolve").empty());
  const auto table = readCsv(ops::libraryTable());
  CHECK(table.size() == ops::operationLibrary().size() + 1);
  CHECK(table.size() > 1 && table[0][0] == "op_id" && table[1].size() == table[0].size());
}

// the disagreements with a table of the library; printed, counted, never failing
void compareWithTable() {
  const char* path = std::getenv("NXR_OPERATIONS_LIBRARY");
  if (!path || !*path) {
    std::printf("  comparison skipped: NXR_OPERATIONS_LIBRARY is not set\n");
    return;
  }
  const auto rows = readCsv(readFile(path));
  if (rows.empty()) {
    fail("  comparison: %s is empty or unreadable\n", path);
    return;
  }
  std::map<std::string, std::size_t> col;
  for (std::size_t i = 0; i < rows[0].size(); ++i) col[rows[0][i]] = i;
  for (const char* c : {"op_id", "family", "layer", "home_toolbox", "canonical_cell", "canonical_spectral"})
    if (!col.count(c)) fail("  comparison: the table has no column %s\n", c);
  if (nxrtest::failures()) return;
  const std::regex here("\\bN[CP]-[A-Z]?[0-9]+");   // the table's ids of functions in this repository
  int disagreements = 0;
  std::set<std::string> inTable;
  auto report = [&](const std::string& s) {
    std::printf("  DISAGREES %s\n", s.c_str());
    ++disagreements;
  };
  for (std::size_t i = 1; i < rows.size(); ++i) {
    const auto& r = rows[i];
    if (r.size() < rows[0].size()) continue;
    const std::string id = r[col["op_id"]];
    inTable.insert(id);
    const auto* d = ops::findOperation(id);
    const bool realisedHere = std::regex_search(r[col["canonical_cell"]], here) || std::regex_search(r[col["canonical_spectral"]], here);
    if (!d) {
      if (realisedHere) report(id + ": canonical here in the table, no declaration");
      continue;
    }
    if (d->family != r[col["family"]]) report(id + ": family " + d->family + " here, " + r[col["family"]] + " in the table");
    if (std::to_string(d->layer) != r[col["layer"]]) report(id + ": layer " + std::to_string(d->layer) + " here, " + r[col["layer"]] + " in the table");
    if (d->toolbox != r[col["home_toolbox"]]) report(id + ": toolbox " + d->toolbox + " here, " + r[col["home_toolbox"]] + " in the table");
  }
  for (const auto& d : ops::operationLibrary())
    if (!inTable.count(d.id)) report(d.id + ": declared here, not in the table");
  std::printf("  comparison with %s: %d disagreement(s)\n", path, disagreements);
}

/** 4. THE SEARCH AND THE COVERAGE (searchOperations, operationCoverage): words, ends, linearity, engines */
void checkSearch() {
  auto ids = [](const std::vector<const ops::OperationDeclaration*>& found) {
    std::vector<std::string> out;
    for (const auto* d : found) out.push_back(d->id);
    return out;
  };
  auto has = [](const std::vector<std::string>& v, const char* id) { return std::find(v.begin(), v.end(), id) != v.end(); };
  ops::OperationQuery byWord;
  byWord.words = {"laplacian"};
  const auto laplacian = ids(ops::searchOperations(byWord));
  if (!has(laplacian, "L-E02")) fail("  search: 'laplacian' does not find L-E02\n");
  if (!laplacian.empty() && laplacian.front() != "L-E02" && ops::findOperation(laplacian.front())->name.find("aplacian") == std::string::npos)
    fail("  search: a word in the name does not rank first (%s first)\n", laplacian.front().c_str());
  ops::OperationQuery nothing;
  nothing.words = {"zzzz_no_such_word"};
  if (!ops::searchOperations(nothing).empty()) fail("  search: a word no declaration holds finds something\n");
  if (ops::searchOperations(ops::OperationQuery{}).size() != ops::operationLibrary().size()) fail("  search: an empty query does not find every operation\n");
  ops::OperationQuery linearOnes;
  linearOnes.linear = 1;
  for (const auto* d : ops::searchOperations(linearOnes))
    if (!d->linear) fail("  search: linear=1 finds the non-linear %s\n", d->id.c_str());
  const auto* e02 = ops::findOperation("L-E02");
  ops::OperationQuery byEnds;
  byEnds.from = e02->from;
  byEnds.to = e02->to;
  if (!has(ids(ops::searchOperations(byEnds)), "L-E02")) fail("  search: L-E02's own ends do not find it\n");
  const auto engines = ops::operationEngines();
  if (engines.empty() || engines.front() != "C++") fail("  engines: C++ is not first\n");
  for (const auto& engine : engines) {
    ops::OperationQuery on, lacking;
    on.engine = engine;
    lacking.lacks_engine = engine;
    if (ops::searchOperations(on).size() + ops::searchOperations(lacking).size() != ops::operationLibrary().size())
      fail("  search: on %s and lacking %s do not split the library\n", engine.c_str(), engine.c_str());
  }
  const auto coverage = ops::operationCoverage();
  if (coverage.size() != ops::operationLibrary().size()) fail("  coverage: not one row an operation\n");
  for (std::size_t i = 0; i < coverage.size(); ++i) {
    const auto& d = ops::operationLibrary()[i];
    for (const auto& r : d.realisations)
      if (std::find(coverage[i].engines.begin(), coverage[i].engines.end(), r.engine) == coverage[i].engines.end())
        fail("  coverage: %s lacks its engine %s\n", d.id.c_str(), r.engine.c_str());
  }
}

// lane loop-wiring-2: a region of an array read from its values (a C-order copy), and through its region reader when it holds none: the same values
void checkRegions() {
  using namespace nxr::operators;
  std::vector<double> values(2 * 3 * 4);
  for (std::size_t k = 0; k < values.size(); ++k) values[k] = static_cast<double>(k);
  const OperationArray whole = OperationArray::of(values, {2, 3, 4});
  const OperationArray part = readRegion(whole, {0, 1, 1}, {2, 3, 3});   // [2 x 2 x 2]: (a, b, c) at a 12 + b 4 + c
  const std::vector<double> expected{5, 6, 9, 10, 17, 18, 21, 22};
  CHECK(part.shape == std::vector<std::int64_t>({2, 2, 2}) && realsOf(part, "region") == expected);
  OperationArray lazy;
  lazy.dtype = "float64";
  lazy.shape = {2, 3, 4};
  int calls = 0;
  lazy.region = [&](const std::vector<std::int64_t>& start, const std::vector<std::int64_t>& stop) { ++calls; return readRegion(whole, start, stop); };
  CHECK(realsOf(readRegion(lazy, {0, 1, 1}, {2, 3, 3}), "region") == expected && calls == 1);
  bool refused = false;
  try { (void)readRegion(whole, {0, 0, 0}, {2, 4, 4}); } catch (const std::invalid_argument&) { refused = true; }
  CHECK(refused);
}

}  // namespace

int main() {
  checkRegions();
  checkDeclarations();
  checkLookupsAndTable();
  checkSearch();
  compareWithTable();
  return nxrtest::finish("test_operation_library");
}
