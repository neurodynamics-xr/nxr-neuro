#pragma once
// nxr::operators — THE OPERATIONS LIBRARY IN CODE: every operation of the library that this repository realises, DECLARED with the operator attributes, read
// only. An operation is an operator, linear or not: it maps a field on one manifold's cells to a field on another's (or on the same), and is declared by
//
//   id, name        the library's id (L-...) and its name
//   family          ONE, read from what it changes (differential, duality, representation, pointwise, endomorphism, basis, manifold-op, map, measure, select,
//                   draw, other)
//   layer, toolbox  its HOME toolbox and that toolbox's layer: 0 mathematics (linear algebra, signal processing, statistics, optimisation), 1 spaces (geometry,
//                   exterior calculus, spectral geometry, grids and selections), 2 domain compositions (anatomy, MEG and EEG), 3 analyses (flow, events,
//                   sleep, fibres, group, validations, analyses). A toolbox builds only on the layers below it.
//   tags            the toolboxes and uses that find it (several), from one controlled list
//   from, to        its two ends: the manifold's kind, the cells and the value type ("any" where it acts on any; to == from for an endomorphism)
//   linear          whether it is linear in its input
//   part_of         the operation it is a member of, when it is one shape or one use of a more general one (a heat filter is the filter of a one-member bank)
//   forms           its forms per BASIS: the cell form (on the manifold's cells: the differential forms, incidence, stars, sparse operators, solves) and the
//                   spectral form (gains on a basis: the stored modes, the frequency line), each with where it is exact and the functions that realise it.
//                   The cell form is never a duplicate of the spectral one: both are kept.
//   realisations    every implementation, per engine: here, C++ (the function and its file in this repository); other engines (PyTorch, TSL, WGSL, numpy,
//                   TypeScript) by name only.
//
// The library's table is WRITTEN from these declarations (libraryTable); a test keeps them complete and consistent (ids unique, families, toolboxes, layers
// and tags from the controlled lists, every named C++ function present in its file). PURE DATA: nothing here computes.
//
// AN IMPLEMENTATION'S CALLABLE: an entry may also carry what RUNS it, bound into the entry by the layer that knows the objects the operation takes (the
// session binds its C++ implementations at start-up, by library id, engine and function). This library knows only that a callable is there: its kind
// (what it takes and gives) is the binding layer's, derived from OperationCallable and checked by that layer when it calls. So the library stays the one
// place that says which function implements an operation, and compute depends on no layer above it.
#include <memory>
#include <string>
#include <string_view>
#include <vector>

namespace nxr::operators {

/** one end of an operation: the manifold's kind (surface, line, points, graph, volume, product, any), its cells ("0", "1", "2", "0+1+2", ..., "any") and the
 *  value type (real, integer, complex, vector3, quaternion, hermitian3, monogenic, any; or, for an end that is an object rather than a field: manifold,
 *  operator, selection, measurements) */
struct OperationEnd {
  std::string manifold;
  std::string cells;
  std::string value;
};

/** a function of this repository that realises a form (its name as written in the file, a namespace or a binding's prefix included) */
struct OperationFunction {
  std::string function;
  std::string file;   // relative to the repository's root
};

/** an operation's form in one basis: "cells" (the manifold's cells) or "spectral" (gains on a basis), where it is exact, and what realises it here.
 *  `name`: the name an engine runs the form by from a description (a compute graph's node form: "convolution", "dense", "add"); empty for a form called
 *  only through its functions. A named form may have no function here: it is then realised by other engines only, under its name. */
struct OperationForm {
  std::string basis;
  std::string exact;
  std::vector<OperationFunction> functions;
  std::string name;
};

/** what runs an implementation: the base of the binding layer's callable kinds (nothing here calls it) */
struct OperationCallable {
  virtual ~OperationCallable() = default;
};

/** one implementation: the engine ("C++" here; "PyTorch", "TSL", "WGSL", "numpy", "TS CPU", "WebGPU"... elsewhere), the function, its file (C++ only), and
 *  the callable that runs it when a layer has bound one (bindOperationCallable; null otherwise) */
struct OperationRealisation {
  std::string engine;
  std::string function;
  std::string file;
  std::shared_ptr<const OperationCallable> callable;
};

struct OperationDeclaration {
  std::string id;
  std::string name;
  std::string family;
  int layer = 0;
  std::string toolbox;
  std::vector<std::string> tags;
  OperationEnd from;
  OperationEnd to;
  bool linear = false;
  std::string part_of;
  std::vector<OperationForm> forms;
  std::vector<OperationRealisation> realisations;
};

/** every declared operation, in the library's order */
const std::vector<OperationDeclaration>& operationLibrary();
/** the operation with this id, or null */
const OperationDeclaration* findOperation(std::string_view id);
/** BIND THE CALLABLE of the implementation `function` on `engine` declared by the operation `id`, into that entry. std::invalid_argument when the library
 *  declares no such implementation, when the entry has another callable already, or when another operation's entry of the same engine and function has one
 *  (a function name runs one operation). Binding the same callable again does nothing. Safe to call from several threads. */
void bindOperationCallable(std::string_view id, std::string_view engine, std::string_view function, std::shared_ptr<const OperationCallable> callable);
/** the operation with a form of this name (OperationForm::name), or null */
const OperationDeclaration* findOperationOfForm(std::string_view form);
/** the operations of a family, a home toolbox, or carrying a tag (the home toolbox counts as a tag) */
std::vector<const OperationDeclaration*> operationsOfFamily(std::string_view family);
std::vector<const OperationDeclaration*> operationsOfToolbox(std::string_view toolbox);
std::vector<const OperationDeclaration*> operationsTagged(std::string_view tag);

/** THE CONTROLLED LISTS: families; toolboxes with their layers (in layer order); tags; manifold kinds; value types */
const std::vector<std::string>& operationFamilies();
struct Toolbox {
  std::string name;
  int layer;
};
const std::vector<Toolbox>& operationToolboxes();
const std::vector<std::string>& operationTags();
const std::vector<std::string>& operationManifoldKinds();
const std::vector<std::string>& operationValueTypes();

/** A SEARCH OF THE LIBRARY: every filter given must hold (an empty or unset one matches any).
 *  `words`: each word matches a whole word or the start of one, in any case, in the id, name, family, toolbox, tags, a form's name or a realising
 *  function's name (split at `_`, `.`, `::` and camelCase); words found in the name or id rank first. `from`, `to`: an end's manifold kind, cells and
 *  value type, each empty for any (a declaration whose end is "any" matches every value asked). `linear`: -1 any, 0 not linear, 1 linear.
 *  `engine` / `lacks_engine`: has, or has no, realisation on that engine ("C++", "torch", "numpy", "TS CPU", "WebGPU", "TSL"). `layer` -1 for any. */
struct OperationQuery {
  std::vector<std::string> words;
  OperationEnd from;
  OperationEnd to;
  int linear = -1;
  std::string engine;
  std::string lacks_engine;
  int layer = -1;
  std::string toolbox;
};
/** the operations a query finds, best first (then in the library's order) */
std::vector<const OperationDeclaration*> searchOperations(const OperationQuery& query);

/** WHICH ENGINE REALISES WHAT: one row an operation: its id, name, home toolbox, whether a form has a NAME an engine runs from a description, and the
 *  engines with a realisation (every engine named anywhere in the declarations, in `operationEngines()` order) */
struct OperationCoverage {
  std::string id;
  std::string name;
  std::string toolbox;
  bool named_form = false;
  std::vector<std::string> engines;
};
std::vector<OperationCoverage> operationCoverage();
/** every engine named in the declarations' realisations, "C++" first, then by first appearance */
std::vector<std::string> operationEngines();

/** the library's table written from the declarations: CSV, one row an operation, columns op_id, name, family, layer, home_toolbox, tags, from, to, linear,
 *  part_of, canonical_cell, cell_form_exact, canonical_spectral, spectral_form_exact, realisations (an end as kind:cells:value; lists joined by "; ",
 *  engines by " || ") */
std::string libraryTable();

}  // namespace nxr::operators
