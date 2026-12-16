// nxr::select levels for WebAssembly (compute/include/nxr/grids/levels.h; spec docs/specs/2026-11-26-levels-of-one-manifold.md): the same functions and names as the Python
// module (bindings/python/src/levels.cpp), under the toolbox name `select.<function>`. Nothing is kept between calls: a LEVEL IS DATA, as the surface is, a plain object with
// every field of the library's Level (pass it on, do not edit it), and each navigation function rebuilds the library's Level from it. To visit many cells, read the CSR
// adjacency (`adjacencyOffsets`, `adjacencyCells`, `adjacencyEdges`) and the arrays directly instead of calling once a cell.
//
//   Level { ladder: 'vertices' | 'dyadic' | 'time', level, depth, slots, codes: Int32Array, samples, rate, cells, cellOf: Int32Array, edges: Int32Array [2 E] (tail, tip),
//           d0, crossing, d1: sparse {row, col, data, rows, cols}, star0, star1: Float64Array, faces: Int32Array [3 F], junctions: Float64Array, valid, why,
//           heTwin, heEdge: Int32Array, adjacencyOffsets, adjacencyCells, adjacencyEdges: Float64Array, negativeConductances, fineEuler, euler }
//   ProductLevel { space: Level, time: Level, coupling: { kind: 'separable' | 'dispersion', speed, sense }, cells }
#include <emscripten/bind.h>
#include <emscripten/val.h>

#include <Eigen/Dense>
#include <Eigen/Sparse>
#include <cstdint>
#include <optional>
#include <string>
#include <vector>

#include "nxr/grids/dyadic.h"
#include "nxr/grids/addresses.h"
#include "nxr/grids/levels.h"
#include "values.h"

namespace {

namespace sel = nxr::grid;
using emscripten::val;
using nxrwasm::doublesIn;
using nxrwasm::doublesOut;
using nxrwasm::idsIn;
using nxrwasm::idsOut;
using nxrwasm::int32sIn;
using nxrwasm::int32sOut;
using nxrwasm::invalidInput;
using nxrwasm::isMissing;
using nxrwasm::numbersOut;
using nxrwasm::sparseToVal;
using nxrwasm::toJsArrayCopy;
using nxrwasm::valToSparse;
using RowMajorMatrix = Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>;

bool has(const val& o, const char* name) { return o.hasOwnProperty(name) && !isMissing(o[name]); }
double number(const val& o, const char* name, double fallback = 0) { return has(o, name) ? o[name].as<double>() : fallback; }
Eigen::VectorXd vector_in(const val& a) {
  const std::vector<double> v = doublesIn(a);
  return Eigen::Map<const Eigen::VectorXd>(v.data(), static_cast<Eigen::Index>(v.size()));
}
val vector_out(const Eigen::VectorXd& v) { return toJsArrayCopy(v.data(), static_cast<std::size_t>(v.size())); }

sel::FineComplex fine_in(const val& d0, const val& d1, const val& star0, const val& star1) {
  sel::FineComplex f;
  f.d0 = valToSparse(d0, "d0");
  if (!isMissing(d1)) f.d1 = valToSparse(d1, "d1");
  f.star0 = vector_in(star0);
  f.star1 = vector_in(star1);
  return f;
}

const char* ladder_name(sel::Level::Ladder l) { return l == sel::Level::Ladder::vertices ? "vertices" : l == sel::Level::Ladder::dyadic ? "dyadic" : "time"; }
sel::Level::Ladder ladder_in(const std::string& name) {
  if (name == "vertices") return sel::Level::Ladder::vertices;
  if (name == "dyadic") return sel::Level::Ladder::dyadic;
  if (name == "time") return sel::Level::Ladder::time;
  invalidInput("a level's ladder is '" + name + "': vertices, dyadic or time");
}

val level_out(const sel::Level& L) {
  val o = val::object();
  o.set("ladder", std::string(ladder_name(L.ladder)));
  o.set("level", L.level); o.set("depth", L.depth); o.set("slots", static_cast<double>(L.slots));
  o.set("codes", int32sOut(L.codes));
  o.set("samples", static_cast<double>(L.samples)); o.set("rate", L.rate);
  o.set("cells", static_cast<double>(L.cells));
  o.set("cellOf", int32sOut(L.cellOf));
  o.set("edges", toJsArrayCopy(L.edges.data(), static_cast<std::size_t>(L.edges.size())));
  o.set("d0", sparseToVal(L.d0));
  o.set("star0", vector_out(L.star0)); o.set("star1", vector_out(L.star1));
  o.set("crossing", sparseToVal(L.crossing));
  o.set("faces", toJsArrayCopy(L.faces.data(), static_cast<std::size_t>(L.faces.size())));
  o.set("junctions", idsOut(L.junctions));
  o.set("d1", sparseToVal(L.d1));
  o.set("valid", L.valid); o.set("why", L.why);
  o.set("heTwin", int32sOut(L.heTwin)); o.set("heEdge", int32sOut(L.heEdge));
  o.set("adjacencyOffsets", idsOut(L.adjacencyOffsets)); o.set("adjacencyCells", idsOut(L.adjacencyCells)); o.set("adjacencyEdges", idsOut(L.adjacencyEdges));
  o.set("negativeConductances", static_cast<double>(L.negativeConductances));
  o.set("fineEuler", static_cast<double>(L.fineEuler)); o.set("euler", static_cast<double>(L.euler));
  return o;
}
sel::Level level_in(const val& o) {
  if (isMissing(o) || o.typeOf().as<std::string>() != "object" || !o.hasOwnProperty("ladder")) invalidInput("expected a level: the object select.lineLevel, select.dyadicLevel, select.vertexLevel or select.levelComplex returns");
  sel::Level L;
  L.ladder = ladder_in(o["ladder"].as<std::string>());
  L.level = static_cast<int>(number(o, "level", sel::kVertexLevel)); L.depth = static_cast<int>(number(o, "depth")); L.slots = static_cast<std::int64_t>(number(o, "slots"));
  if (has(o, "codes")) L.codes = int32sIn(o["codes"]);
  L.samples = static_cast<std::int64_t>(number(o, "samples")); L.rate = number(o, "rate");
  L.cells = static_cast<std::int64_t>(number(o, "cells"));
  if (has(o, "cellOf")) L.cellOf = int32sIn(o["cellOf"]);
  if (has(o, "edges")) {
    const std::vector<std::int32_t> e = int32sIn(o["edges"]);
    L.edges.resize(static_cast<Eigen::Index>(e.size() / 2), 2);
    for (std::size_t i = 0; i < e.size(); ++i) L.edges(static_cast<Eigen::Index>(i / 2), static_cast<Eigen::Index>(i % 2)) = e[i];
  }
  if (has(o, "d0")) L.d0 = valToSparse(o["d0"], "level.d0");
  if (has(o, "star0")) L.star0 = vector_in(o["star0"]);
  if (has(o, "star1")) L.star1 = vector_in(o["star1"]);
  if (has(o, "crossing")) L.crossing = valToSparse(o["crossing"], "level.crossing");
  if (has(o, "faces")) {
    const std::vector<std::int32_t> f = int32sIn(o["faces"]);
    L.faces.resize(static_cast<Eigen::Index>(f.size() / 3), 3);
    for (std::size_t i = 0; i < f.size(); ++i) L.faces(static_cast<Eigen::Index>(i / 3), static_cast<Eigen::Index>(i % 3)) = f[i];
  }
  if (has(o, "junctions")) L.junctions = idsIn(o["junctions"]);
  if (has(o, "d1")) L.d1 = valToSparse(o["d1"], "level.d1");
  L.valid = has(o, "valid") && o["valid"].as<bool>();
  if (has(o, "why")) L.why = o["why"].as<std::string>();
  if (has(o, "heTwin")) L.heTwin = int32sIn(o["heTwin"]);
  if (has(o, "heEdge")) L.heEdge = int32sIn(o["heEdge"]);
  if (has(o, "adjacencyOffsets")) L.adjacencyOffsets = idsIn(o["adjacencyOffsets"]);
  if (has(o, "adjacencyCells")) L.adjacencyCells = idsIn(o["adjacencyCells"]);
  if (has(o, "adjacencyEdges")) L.adjacencyEdges = idsIn(o["adjacencyEdges"]);
  L.negativeConductances = static_cast<std::int64_t>(number(o, "negativeConductances"));
  L.fineEuler = static_cast<std::int64_t>(number(o, "fineEuler")); L.euler = static_cast<std::int64_t>(number(o, "euler"));
  return L;
}

val coupling_out(const sel::Coupling& c) {
  val o = val::object();
  o.set("kind", std::string(c.kind == sel::Coupling::Kind::separable ? "separable" : "dispersion"));
  o.set("speed", c.speed); o.set("sense", c.sense);
  return o;
}
sel::Coupling coupling_in(const val& d) {
  sel::Coupling c;
  if (isMissing(d)) return c;
  const std::string kind = has(d, "kind") ? d["kind"].as<std::string>() : std::string("separable");
  if (kind == "dispersion") c.kind = sel::Coupling::Kind::dispersion;
  else if (kind != "separable") invalidInput("coupling kind '" + kind + "' is not one of separable, dispersion");
  if (has(d, "speed")) c.speed = d["speed"].as<double>();
  if (has(d, "sense")) c.sense = d["sense"].as<int>();
  return c;
}
val product_level_out(const sel::ProductLevel& p) {
  val o = val::object();
  o.set("space", level_out(p.space)); o.set("time", level_out(p.time)); o.set("coupling", coupling_out(p.coupling)); o.set("cells", static_cast<double>(p.cells()));
  return o;
}
sel::ProductLevel product_level_in(const val& o) {
  if (isMissing(o) || !o.hasOwnProperty("space") || !o.hasOwnProperty("time")) invalidInput("expected a product level: the object select.productLevel returns");
  sel::ProductLevel p;
  p.space = level_in(o["space"]); p.time = level_in(o["time"]); p.coupling = coupling_in(o["coupling"]);
  return p;
}
val address_out(const sel::LevelAddress& a) {
  if (a.level == sel::kNoLevel) return val::null();
  val o = val::object();
  o.set("level", a.level); o.set("code", static_cast<double>(a.code));
  return o;
}
std::int64_t whole(double x) { return static_cast<std::int64_t>(x); }

}  // namespace

EMSCRIPTEN_BINDINGS(nxr_compute_wasm_levels) {
  using emscripten::function;
  emscripten::constant("select.kVertexLevel", sel::kVertexLevel);

  // ── making: the fine complex is the DEC's (`operators.assembleDECOperators`: d0, d1) with the vertices' and edges' stars; d1 may be null ──
  function("select.levelComplex", +[](val d0, val d1, val star0, val star1, val cellOf, double cells) {
    return level_out(sel::levelComplex(fine_in(d0, d1, star0, star1), int32sIn(cellOf), whole(cells)));
  });
  function("select.vertexLevel", +[](val d0, val d1, val star0, val star1, val codes, int depth, double slots) {
    return level_out(sel::vertexLevel(fine_in(d0, d1, star0, star1), isMissing(codes) ? std::vector<std::int32_t>{} : int32sIn(codes), depth, whole(slots)));
  });
  function("select.dyadicLevel", +[](val d0, val d1, val star0, val star1, val codes, int depth, double slots, int level) {
    return level_out(sel::dyadicLevel(fine_in(d0, d1, star0, star1), int32sIn(codes), depth, whole(slots), level));
  });
  function("select.lineLevel", +[](double samples, double rate, int k) { return level_out(sel::lineLevel(whole(samples), rate, k)); });
  function("select.productLevel", +[](val space, val time, val coupling) { return product_level_out(sel::productLevel(level_in(space), level_in(time), coupling_in(coupling))); });
  function("select.timeLevelOfBand", +[](double lowHz, double highHz, double sampleRate, double cycles, val maxLevel) {
    return sel::timeLevelOfBand(lowHz, highHz, sampleRate, cycles, isMissing(maxLevel) ? std::nullopt : std::optional<int>(maxLevel.as<int>()));
  });
  function("select.subjectTree", +[](val vertices, val faces, int depth) {
    const std::vector<double> xyz = doublesIn(vertices);
    const std::vector<std::int32_t> triangles = int32sIn(faces);
    if (xyz.size() % 3 != 0 || triangles.size() % 3 != 0) invalidInput("subjectTree: vertices [n x 3] and faces [m x 3]");
    const sel::bisection::Tree t = sel::subjectTree(xyz.data(), static_cast<int>(xyz.size() / 3), triangles.data(), static_cast<int>(triangles.size() / 3), depth);
    val o = val::object();
    o.set("codes", int32sOut(t.codes)); o.set("depth", t.depth); o.set("finest", t.finest); o.set("slots", t.slots); o.set("diameter", doublesOut(t.diameter));
    return o;
  });

  // ── navigating one level ──
  function("select.neighbours", +[](val level, double cell) { return numbersOut(sel::neighbours(level_in(level), whole(cell))); });
  function("select.incidentEdges", +[](val level, double cell) { return numbersOut(sel::incidentEdges(level_in(level), whole(cell))); });
  function("select.outgoing", +[](val level, double cell) { return numbersOut(sel::outgoing(level_in(level), whole(cell))); });
  function("select.twin", +[](val level, double halfedge) { return static_cast<double>(sel::twin(level_in(level), whole(halfedge))); });
  function("select.next", +[](val level, double halfedge) { return static_cast<double>(sel::next(level_in(level), whole(halfedge))); });
  function("select.tail", +[](val level, double halfedge) { return static_cast<double>(sel::tail(level_in(level), whole(halfedge)).code); });
  function("select.tip", +[](val level, double halfedge) { return static_cast<double>(sel::tip(level_in(level), whole(halfedge)).code); });
  function("select.parent", +[](val level, double cell) { return address_out(sel::parent(level_in(level), whole(cell))); });
  function("select.children", +[](val level, double cell) {
    const sel::Children c = sel::children(level_in(level), whole(cell));
    val o = val::object();
    o.set("level", c.level); o.set("codes", numbersOut(c.codes));
    return o;
  });
  function("select.area", +[](val level, double cell) { return sel::area(level_in(level), whole(cell)); });
  function("select.crossingEdge", +[](val level, double edge) { return static_cast<double>(sel::crossingEdge(level_in(level), whole(edge))); });
  function("select.laplacian", +[](val level) { return sparseToVal(sel::laplacian(level_in(level))); });

  // ── between levels ──
  function("select.cellMap", +[](val from, val to) { return idsOut(sel::cellMap(level_in(from), level_in(to))); });
  function("select.reductionOperator", +[](val from, val to, std::string rule) { return sparseToVal(sel::reductionOperator(level_in(from), level_in(to), rule)); });
  function("select.expansionOperator", +[](val coarse, val fine, std::string rule) { return sparseToVal(sel::expansionOperator(level_in(coarse), level_in(fine), rule)); });
  // values: row-major [rows x from.cells]; the reduced values: row-major [rows x to.cells]
  function("select.reduce", +[](val from, val to, std::string rule, val values) {
    const sel::Level f = level_in(from), t = level_in(to);
    const std::vector<double> v = doublesIn(values);
    if (f.cells <= 0 || v.size() % static_cast<std::size_t>(f.cells) != 0) invalidInput("reduce: values are row-major [rows x " + std::to_string(f.cells) + "]");
    const Eigen::Index rows = static_cast<Eigen::Index>(v.size() / static_cast<std::size_t>(f.cells));
    const Eigen::MatrixXd in = Eigen::Map<const RowMajorMatrix>(v.data(), rows, static_cast<Eigen::Index>(f.cells));
    const RowMajorMatrix out = sel::reduce(f, t, rule, in);
    return toJsArrayCopy(out.data(), static_cast<std::size_t>(out.size()));
  });

  // ── the product of a surface level and a time level ──
  function("select.jointCode", +[](val product, double space, double time) { return static_cast<double>(sel::jointCode(product_level_in(product), whole(space), whole(time))); });
  function("select.jointAddress", +[](val product, double code) {
    const sel::JointAddress a = sel::jointAddress(product_level_in(product), whole(code));
    val o = val::object();
    o.set("space", address_out(a.space)); o.set("time", address_out(a.time));
    return o;
  });
  function("select.productNeighbours", +[](val product, double code) { return numbersOut(sel::productNeighbours(product_level_in(product), whole(code))); });
  function("select.productOperators", +[](val product) {
    const sel::ProductOperators ops = sel::productOperators(product_level_in(product));
    val o = val::object();
    o.set("d0", sparseToVal(ops.d0)); o.set("star0", vector_out(ops.star0)); o.set("star1", vector_out(ops.star1));
    return o;
  });
}
