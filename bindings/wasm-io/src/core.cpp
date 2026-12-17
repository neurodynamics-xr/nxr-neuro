// nxr-neuro in WebAssembly, THE CORE'S OBJECTS AND SESSION (js/core.mjs gives them their JavaScript names): the session (session/include/nxr/session/session.h:
// its operations as JSON text, state, log, subscribers, undo, display layers, navigation, grid modes), the classes (io/include/nxr/io/classes/classes.h: Dataset,
// Subject, Manifold, Field, Selection, Operator, Measurements made or stored; Eigenmodes), a manifold's grid and filterbank (nxr/session/grid_of.h). A face, as
// bindings/python/src/{session,classes,grid}.cpp are: arguments converted, the library called, nothing decided here.
//
// ONE OBJECT CLASS: every instance crosses as an `Instance` (its shared pointer); js/core.mjs wraps it in the class its `class_name` names, with the generated
// properties (class_property_names) as getters, and keeps one wrapper an id (the same object every time it is asked for while it is held).
//
// THE ARRAYS ACROSS THE BOUNDARY (an array spec is { dtype, shape, bytes | heap | read }):
//   in, `heap`: a HeapBuffer (js `alloc`: memory in the module's heap that JavaScript fills through a typed-array view): the memory source holds the buffer,
//       NO COPY. `bytes`: a typed array JavaScript owns: ONE COPY into the heap (WebAssembly addresses only its own memory, so JS-owned memory cannot be viewed).
//       `device`: a DEVICE source (the GPU source), its bytes in an executor's buffer (`owner`, a GPUBuffer), read by region through the callback
//       `read(start, stop) -> Uint8Array`; nothing is copied when it is made.
//   out: a memory source's bytes as a view INTO THE HEAP (no copy; valid while the object lives and until the heap grows: re-read after a call that may
//       allocate); a stored or device source's bytes read (the store's read is the one copy) into a new Uint8Array.
// Complex values (complex64, complex128) cross as their interleaved (re, im) parts; the dtype says so and the shape is the complex array's.
#include <emscripten/bind.h>
#include <emscripten/val.h>

#include <cstdint>
#include <cstring>
#include <map>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#include "nxr/core/errors.h"
#include "nxr/io/classes/classes.h"
#include "nxr/io/errors.h"
#include "nxr/io/task/handle.h"
#include "nxr/session/describe.h"
#include "nxr/session/grid_of.h"
#include "nxr/spectral_geometry/linear_forms.h"
#include "nxr/session/objects.h"
#include "nxr/session/replica.h"
#include "nxr/session/session.h"

namespace nxr_wasm {
nxr::io::task::Handle* handle_of(int id);   // src/binding.cpp: the handles open in this module
}

namespace {

using emscripten::val;
using nxr::io::Json;
namespace cl = nxr::io::classes;
namespace ss = nxr::session;
namespace g = nxr::grid;

// ── a refusal as a JavaScript error carrying the library's code (js/core.mjs makes it an NxrError) ──
[[noreturn]] void throw_js(const std::string& message, const std::string& code) {
  val e = val::global("Error").new_(message);
  e.set("code", code);
  e.throw_();
  throw std::logic_error("unreachable");
}
template <class F>
auto guard(F&& f) -> decltype(f()) {
  try {
    return f();
  } catch (const nxr::io::Error& e) {
    throw_js(e.what(), e.code());
  } catch (const nxr::core::Error& e) {
    throw_js(e.what(), std::string(nxr::core::errorCodeName(e.code())));
  } catch (const std::invalid_argument& e) {
    throw_js(e.what(), "invalid_argument");
  } catch (const std::out_of_range& e) {
    throw_js(e.what(), "invalid_argument");
  } catch (const std::exception& e) {
    throw_js(e.what(), "internal");
  }
}

std::vector<std::int64_t> ints_of(const val& a) {
  std::vector<std::int64_t> out;
  if (a.isUndefined() || a.isNull()) return out;
  for (const double d : emscripten::vecFromJSArray<double>(val::global("Array").call<val>("from", a))) out.push_back(static_cast<std::int64_t>(d));
  return out;
}
val js_ints(const std::vector<std::int64_t>& v) {
  val a = val::array();
  for (const auto x : v) a.call<void>("push", static_cast<double>(x));
  return a;
}
val js_json(const Json& j) { return val::global("JSON").call<val>("parse", j.dump()); }
Json json_of(const val& v) { return v.isUndefined() ? Json() : Json::parse(val::global("JSON").call<std::string>("stringify", v)); }
std::string text_or(const val& v, const std::string& fallback) { return v.isUndefined() || v.isNull() ? fallback : v.as<std::string>(); }

g::GridMode mode_of(const val& v) {
  g::GridMode m;
  if (v.isUndefined() || v.isNull()) return m;
  if (!v["kind"].isUndefined()) m.kind = v["kind"].as<std::string>();
  if (!v["ratio"].isUndefined()) m.ratio = v["ratio"].as<int>();
  if (!v["grid_cell_vertices"].isUndefined()) m.grid_cell_vertices = static_cast<std::int64_t>(v["grid_cell_vertices"].as<double>());
  if (!v["grid_cell_samples"].isUndefined()) m.grid_cell_samples = static_cast<std::int64_t>(v["grid_cell_samples"].as<double>());
  return m;
}
val js_mode(const g::GridMode& m) {
  val o = val::object();
  o.set("kind", m.kind); o.set("ratio", m.ratio);
  o.set("grid_cell_vertices", static_cast<double>(m.grid_cell_vertices)); o.set("grid_cell_samples", static_cast<double>(m.grid_cell_samples));
  return o;
}

// ── arrays ──
/** memory in the module's heap, filled by JavaScript through a view, held by the memory sources made over it (no copy) */
struct HeapBuffer {
  explicit HeapBuffer(double bytes) : bytes(static_cast<std::size_t>(bytes)) {}
  std::vector<std::uint8_t> bytes;
  val view() { return val(emscripten::typed_memory_view(bytes.size(), bytes.data())); }
};

/** a DEVICE SOURCE (the GPU source; nxr/io/classes/classes.h `device_source`): the executor's buffer, held by the JavaScript object `owner` (a GPUBuffer),
 *  freed by `free()` (optional: the TSL engine removes the attribute from its renderer's table, the WGSL device destroys its buffer) when the session releases it,
 *  read by region through `read(start, stop) -> Uint8Array` (C order; js/core.mjs `nxr.device` serves it from a region its `prepare` read back) */
cl::DeviceBuffer device_buffer_of(const val& spec) {
  cl::DeviceBuffer b;
  b.device = spec["device"].as<std::string>();
  b.executor = text_or(spec["executor"], "javascript");
  b.layout = text_or(spec["layout"], "C");
  b.owner = std::make_shared<val>(spec["owner"].isUndefined() ? val::null() : spec["owner"]);
  if (!spec["free"].isUndefined() && !spec["free"].isNull()) b.free = [free = spec["free"]] { free(); };   // the engine's free step, run once when the session releases it
  b.read = [read = spec["read"]](const std::vector<std::int64_t>& start, const std::vector<std::int64_t>& stop) {
    const val bytes = read(js_ints(start), js_ints(stop));
    std::vector<std::uint8_t> out(bytes["length"].as<std::size_t>());
    if (!out.empty()) val(emscripten::typed_memory_view(out.size(), out.data())).call<void>("set", bytes);
    return out;
  };
  return b;
}

std::shared_ptr<const cl::ArraySource> source_of(const val& spec) {
  if (spec.isUndefined() || spec.isNull()) throw std::invalid_argument("an array is { dtype, shape, bytes | heap | read }");
  const std::string dtype = spec["dtype"].as<std::string>();
  auto shape = ints_of(spec["shape"]);
  if (!spec["device"].isUndefined()) return cl::device_source(device_buffer_of(spec), dtype, std::move(shape));
  if (!spec["heap"].isUndefined()) {   // no copy: the source holds the heap buffer
    auto heap = spec["heap"].as<std::shared_ptr<HeapBuffer>>();
    const void* data = heap->bytes.data();
    return cl::memory_source(std::shared_ptr<const void>(heap, data), data, dtype, std::move(shape));
  }
  const val bytes = spec["bytes"];   // one copy: JavaScript's memory into the heap
  auto heap = std::make_shared<HeapBuffer>(bytes["length"].as<double>());
  if (!heap->bytes.empty()) heap->view().call<void>("set", bytes);
  const void* data = heap->bytes.data();
  return cl::memory_source(std::shared_ptr<const void>(heap, data), data, dtype, std::move(shape));
}

std::size_t item_size(const std::string& dtype) {
  if (dtype == "bool") return 1;
  const auto digits = dtype.find_first_of("0123456789");
  if (digits == std::string::npos) throw std::invalid_argument("an unknown dtype: " + dtype);
  return static_cast<std::size_t>(std::stoi(dtype.substr(digits))) / 8;
}

/** {dtype, shape, bytes, copied}: a memory source's bytes viewed in the heap (no copy), any other's (or a region) read into a new Uint8Array */
val array_js(const std::shared_ptr<const cl::ArraySource>& src, const val& start, const val& stop) {
  val o = val::object();
  const auto shape = src->shape();
  o.set("dtype", src->dtype());
  const bool region = !(start.isUndefined() || start.isNull()) || !(stop.isUndefined() || stop.isNull());
  if (!region && src->data()) {   // a memory source: a view into the heap, no copy
    o.set("shape", js_ints(shape));
    o.set("bytes", val(emscripten::typed_memory_view(static_cast<std::size_t>(src->size()) * item_size(src->dtype()), static_cast<const std::uint8_t*>(src->data()))));
    o.set("copied", false);
    return o;
  }
  std::vector<std::int64_t> a(shape.size(), 0), b = shape;
  auto take = [&](const val& v, std::vector<std::int64_t>& out) {
    if (v.isUndefined() || v.isNull()) return;
    if (v.isNumber()) { if (!shape.empty()) out[0] = static_cast<std::int64_t>(v.as<double>()); return; }
    const auto x = ints_of(v);
    if (x.size() != shape.size()) throw std::invalid_argument("a region names a start and a stop on each of the array's " + std::to_string(shape.size()) + " axes (or a number: along the first)");
    out = x;
  };
  take(start, a);
  take(stop, b);
  for (std::size_t k = 0; k < shape.size(); ++k)
    if (a[k] < 0 || b[k] > shape[k] || a[k] > b[k]) throw std::invalid_argument("the region is outside the array's shape");
  const auto bytes = src->read(a, b);
  std::vector<std::int64_t> out;
  for (std::size_t k = 0; k < shape.size(); ++k) out.push_back(b[k] - a[k]);
  val copy = val::global("Uint8Array").new_(bytes.size());
  if (!bytes.empty()) copy.call<void>("set", val(emscripten::typed_memory_view(bytes.size(), bytes.data())));
  o.set("shape", js_ints(out));
  o.set("bytes", copy);
  o.set("copied", true);
  return o;
}

// ── the instances ──
/** one instance of any class, by its shared pointer (js/core.mjs wraps it in its class) */
struct Instance {
  std::shared_ptr<cl::Instance> p;
  template <class T>
  std::shared_ptr<T> as(const char* what) const {
    auto t = std::dynamic_pointer_cast<T>(p);
    if (!t) throw std::invalid_argument(std::string("not a ") + what + ": " + cl::schema::table_of(p->class_of()) + " " + p->name());
    return t;
  }
};
val js_instance(std::shared_ptr<cl::Instance> p) { return p ? val(Instance{std::move(p)}) : val::null(); }
template <class T>
val js_list(const std::vector<std::shared_ptr<T>>& v) {
  val a = val::array();
  for (const auto& x : v) a.call<void>("push", js_instance(x));
  return a;
}
template <class T>
std::shared_ptr<T> opt(const val& v, const char* what) {   // an Instance or null
  if (v.isUndefined() || v.isNull()) return nullptr;
  return v.as<Instance>().as<T>(what);
}
val related(const cl::Related& r) {
  return std::visit(
      [](const auto& v) -> val {
        using V = std::decay_t<decltype(v)>;
        if constexpr (std::is_same_v<V, std::monostate>) return val::null();
        else if constexpr (std::is_same_v<V, Json>) { val o = val::object(); o.set("row", js_json(v)); return o; }
        else return js_instance(v);
      },
      r);
}
template <class T>
val made_by(const T& m) {
  const auto made = m.made_by();
  if (!made) return val::null();
  val o = val::object();
  o.set("operation", made->operation);
  o.set("of", js_list(made->of));
  if constexpr (std::is_same_v<T, cl::Selection>) {
    val l = val::array();
    for (const auto& x : made->levels) l.call<void>("push", x ? val(static_cast<double>(*x)) : val::null());
    o.set("levels", l);
  }
  return o;
}

val class_names(const std::string& cls, bool relations) {
  const std::map<std::string, cl::Class> by = {{"dataset", cl::Class::dataset}, {"subject", cl::Class::subject}, {"manifold", cl::Class::manifold}, {"field", cl::Class::field},
                                                {"selection", cl::Class::selection}, {"operator", cl::Class::operator_}, {"selection_measurement", cl::Class::measurement}};
  const auto it = by.find(cls);
  if (it == by.end()) throw std::invalid_argument("no class " + cls);
  val a = val::array();
  if (relations) {
    for (const auto& r : cl::schema::relations(it->second)) a.call<void>("push", std::string(r.name));
  } else {
    for (const auto& p : cl::schema::properties(it->second)) a.call<void>("push", std::string(p.name));
    for (const auto& n : cl::Instance::own_property_names(it->second)) a.call<void>("push", n);
  }
  return a;
}

// ── a manifold's grid ──
struct FactorGrid {
  std::shared_ptr<const g::FactorGrid> f;
  std::shared_ptr<const g::LineGrid> line() const {
    auto l = std::dynamic_pointer_cast<const g::LineGrid>(f);
    if (!l) throw std::invalid_argument("a line's grid only");
    return l;
  }
  std::shared_ptr<const g::TreeGrid> tree() const {
    auto t = std::dynamic_pointer_cast<const g::TreeGrid>(f);
    if (!t) throw std::invalid_argument("a surface's or a graph's grid only");
    return t;
  }
};
struct ProductGrid {
  std::shared_ptr<const g::ProductGrid> p;
};
g::JointCell cell_in(const val& c) {
  return g::JointCell{c["space_level"].as<int>(), static_cast<std::int64_t>(c["space_cell"].as<double>()), c["time_level"].as<int>(),
                      static_cast<std::int64_t>(c["time_cell"].as<double>())};
}
val cell_js(const g::JointCell& c) {
  val o = val::object();
  o.set("space_level", c.space_level); o.set("space_cell", static_cast<double>(c.space_cell));
  o.set("time_level", c.time_level); o.set("time_cell", static_cast<double>(c.time_cell));
  return o;
}
val int32_of(const std::vector<std::int64_t>& v) {   // indices as an Int32Array (a copy; refused above 2^31)
  val a = val::global("Int32Array").new_(v.size());
  std::vector<std::int32_t> narrow(v.size());
  for (std::size_t k = 0; k < v.size(); ++k) {
    if (v[k] > INT32_MAX || v[k] < INT32_MIN) throw std::invalid_argument("an index does not fit an Int32Array");
    narrow[k] = static_cast<std::int32_t>(v[k]);
  }
  if (!narrow.empty()) a.call<void>("set", val(emscripten::typed_memory_view(narrow.size(), narrow.data())));
  return a;
}
val grid_js(const g::Grid& grid) { return grid.product ? val(ProductGrid{grid.product}) : val(FactorGrid{grid.factor}); }
val factor_js(const std::shared_ptr<const g::FactorGrid>& f) { return val(FactorGrid{f}); }

// ── a manifold's filterbank ──
struct Filterbank {
  ss::Filterbank b;
};
std::vector<Eigen::VectorXd> coordinates_of(val coordinates) {
  std::vector<Eigen::VectorXd> coords;
  for (unsigned i = 0, n = coordinates["length"].as<unsigned>(); i < n; ++i) {
    const auto v = emscripten::vecFromJSArray<double>(val::global("Array").call<val>("from", coordinates[i]));
    coords.push_back(Eigen::Map<const Eigen::VectorXd>(v.data(), static_cast<Eigen::Index>(v.size())));
  }
  return coords;
}
// a complex block {re, im (optional), shape: [rows, cols]} (row-major Float64Arrays) <-> Eigen
Eigen::MatrixXcd complex_block(val block) {
  const auto shape = emscripten::vecFromJSArray<double>(block["shape"]);
  if (shape.size() != 2) throw std::invalid_argument("a block is {re, im, shape: [rows, cols]}");
  const auto rows = static_cast<Eigen::Index>(shape[0]), cols = static_cast<Eigen::Index>(shape[1]);
  const auto re = emscripten::vecFromJSArray<double>(val::global("Array").call<val>("from", block["re"]));
  const bool hasIm = !block["im"].isUndefined() && !block["im"].isNull();
  const auto im = hasIm ? emscripten::vecFromJSArray<double>(val::global("Array").call<val>("from", block["im"])) : std::vector<double>(re.size(), 0.0);
  if (static_cast<Eigen::Index>(re.size()) != rows * cols || im.size() != re.size()) throw std::invalid_argument("a block's re and im hold rows x cols values");
  Eigen::MatrixXcd M(rows, cols);
  for (Eigen::Index r = 0; r < rows; ++r) for (Eigen::Index c = 0; c < cols; ++c) M(r, c) = {re[static_cast<std::size_t>(r * cols + c)], im[static_cast<std::size_t>(r * cols + c)]};
  return M;
}
val complex_js(const Eigen::MatrixXcd& M) {
  const auto n = static_cast<std::size_t>(M.size());
  std::vector<double> re(n), im(n);
  for (Eigen::Index r = 0; r < M.rows(); ++r) for (Eigen::Index c = 0; c < M.cols(); ++c) {
    re[static_cast<std::size_t>(r * M.cols() + c)] = M(r, c).real(); im[static_cast<std::size_t>(r * M.cols() + c)] = M(r, c).imag();
  }
  val o = val::object();
  val vr = val::global("Float64Array").new_(n), vi = val::global("Float64Array").new_(n);
  if (n) { vr.call<void>("set", val(emscripten::typed_memory_view(n, re.data()))); vi.call<void>("set", val(emscripten::typed_memory_view(n, im.data()))); }
  o.set("re", vr); o.set("im", vi); o.set("shape", js_ints({M.rows(), M.cols()}));
  return o;
}
val bank_factors(const ss::Filterbank& b) {
  val out = val::array();
  for (std::size_t i = 0; i < b.domains.size(); ++i) {
    const ss::FilterDomain& f = b.domains[i];
    val d = val::object(), dom = val::object();
    dom.set("kind", f.kind); dom.set("coordinate", f.coordinate); dom.set("top", f.top); dom.set("count", static_cast<double>(f.count)); dom.set("mode", f.mode);
    dom.set("levels", val::array(f.levels)); dom.set("scales", val::array(f.scales)); dom.set("source", f.source);
    d.set("domain", dom);
    val filters = val::array();
    auto add = [&](int level, double lo, double hi) { val x = val::object(); x.set("level", level); x.set("lo", lo); x.set("hi", hi); filters.call<void>("push", x); };
    if (static_cast<int>(i) == b.graphFactor) {
      d.set("bank", std::string("graph")); d.set("edges", val::array(b.graph->edges)); d.set("half_widths", val::array(b.graph->halfWidths));
      for (std::size_t k = 0; k < b.graph->members.size(); ++k) add(b.levels[i][k], b.graph->members[k].lo, b.graph->members[k].hi);
    } else {
      d.set("bank", std::string("time"));
      for (std::size_t k = 0; k < b.time->members.size(); ++k) add(b.levels[i][k], b.time->members[k].lo, b.time->members[k].hi);
    }
    d.set("filters", filters);
    out.call<void>("push", d);
  }
  return out;
}

// ── the stored eigenmodes ──
struct Eigenmodes {
  std::shared_ptr<cl::Eigenmodes> e;
};

// ── the session ──
ss::Operation operation_of(const std::string& text) {
  const Json j = Json::parse(text);
  ss::Operation op;
  op.sequence = j.value("sequence", std::int64_t(0));
  op.origin = j.value("origin", std::string());
  op.name = j.value("name", std::string());
  op.arguments = j.value("arguments", Json::object());
  op.arrays = j.value("arrays", std::vector<std::string>());
  op.result = j.value("result", std::string());
  op.note = j.value("note", std::string());
  op.gesture = j.value("gesture", std::string());
  return op;
}
struct Session {
  Session(std::string origin, val mode) : s(std::make_unique<ss::Session>(std::move(origin), mode_of(mode))) {}
  std::unique_ptr<ss::Session> s;
  std::map<int, std::function<void()>> unsubscribe;
  int next = 1;
};

// ── THE REPLICA PROTOCOL (nxr/session/replica.h): a message crosses as its structured part (JSON text) and its buffers (Uint8Array copies) ──
struct Transport { std::shared_ptr<ss::Transport> t; };
struct Loopback { std::shared_ptr<ss::Loopback> l; };
struct Replica {
  Replica(Session& s, const std::string& role, bool datasets)
      : r(std::make_unique<ss::Replica>(*s.s, role == "sequencer" ? ss::Replica::Role::sequencer : ss::Replica::Role::follower, datasets)) {
    if (role != "sequencer" && role != "follower") throw std::invalid_argument("a replica is a sequencer or a follower, not '" + role + "'");
  }
  std::unique_ptr<ss::Replica> r;
};
val buffers_js(const ss::Message& m) {
  val out = val::array();
  for (const auto& b : m.buffers) {
    val u = val::global("Uint8Array").new_(b.size());
    if (!b.empty()) u.call<void>("set", val(emscripten::typed_memory_view(b.size(), b.data())));
    out.call<void>("push", u);
  }
  return out;
}
ss::Message message_in(const std::string& structured, val buffers) {
  ss::Message m;
  m.structured = Json::parse(structured);
  if (!buffers.isUndefined() && !buffers.isNull())
    for (unsigned i = 0, n = buffers["length"].as<unsigned>(); i < n; ++i) {
      val b = buffers[i];
      if (b.instanceof(val::global("ArrayBuffer"))) b = val::global("Uint8Array").new_(b);
      m.buffers.push_back(emscripten::convertJSArrayToNumberVector<std::uint8_t>(val::global("Uint8Array").new_(b["buffer"], b["byteOffset"], b["byteLength"])));
    }
  return m;
}
std::function<void(const ss::Message&)> callback_js(val f) {
  return [f](const ss::Message& m) { f(m.structured.dump(), buffers_js(m)); };
}

}  // namespace

// ── THE LINEAR OPERATOR (nxr/linear_algebra/linear_operator.h; the transforms' forms nxr/spectral_geometry/linear_forms.h): built, applied, described for another executor ──
namespace ops = nxr::operators;
/** one operator (a handle to its form: cheap to copy) */
struct LinearOp {
  ops::LinearOperator a;
};
ops::Space space_of(const val& s) {
  if (s.isUndefined() || s.isNull()) throw std::invalid_argument("a space is { manifold, size, cells, value, within }");
  if (!s["of"].isUndefined()) {   // an operator's own space, its metric with it (a Fourier codomain's)
    const auto& a = s["of"].as<LinearOp>().a;
    return s["side"].as<std::string>() == "domain" ? a.domain() : a.codomain();
  }
  ops::Space out;
  out.manifold = s["manifold"].as<std::string>();
  out.size = static_cast<std::int64_t>(s["size"].as<double>());
  out.cells = text_or(s["cells"], "0");
  const std::string v = text_or(s["value"], "real");
  if (v != "real" && v != "complex") throw std::invalid_argument("the value type '" + v + "': real or complex");
  out.value = v == "complex" ? ops::ValueType::complex : ops::ValueType::real;
  if (!s["within"].isUndefined() && !s["within"].isNull()) out.within = s["within"].as<std::string>();
  return out;
}
val js_space(const ops::Space& s) {
  val o = val::object();
  o.set("manifold", s.manifold); o.set("size", static_cast<double>(s.size)); o.set("cells", s.cells);
  o.set("value", s.value == ops::ValueType::complex ? "complex" : "real");
  o.set("within", s.within ? val(*s.within) : val::null());
  return o;
}
/** an array spec (float64 or float32 reals, complex128 or complex64) read whole into a complex matrix [rows x cols] from C order; [n]: a column */
ops::Block block_of(const val& spec) {
  const auto src = source_of(spec);
  const auto shape = src->shape();
  const auto rows = shape.empty() ? 1 : shape[0], cols = shape.size() > 1 ? shape[1] : 1;
  const auto bytes = src->read();
  const std::string d = src->dtype();
  ops::Block out(rows, cols);
  for (std::int64_t i = 0; i < rows; ++i)
    for (std::int64_t j = 0; j < cols; ++j) {
      const std::size_t k = static_cast<std::size_t>(i * cols + j);
      if (d == "float64") { double x; std::memcpy(&x, bytes.data() + 8 * k, 8); out(i, j) = x; }
      else if (d == "float32") { float x; std::memcpy(&x, bytes.data() + 4 * k, 4); out(i, j) = x; }
      else if (d == "complex128") { double x[2]; std::memcpy(x, bytes.data() + 16 * k, 16); out(i, j) = {x[0], x[1]}; }
      else if (d == "complex64") { float x[2]; std::memcpy(x, bytes.data() + 8 * k, 8); out(i, j) = {x[0], x[1]}; }
      else throw std::invalid_argument("an operator's array is float32, float64, complex64 or complex128, not " + d);
    }
  return out;
}
/** a block back to JavaScript, C order: float64 when its space is real, complex128 (interleaved) otherwise */
val js_block(const ops::Block& y, const ops::Space& space) {
  const bool real = space.value == ops::ValueType::real;
  const std::size_t n = static_cast<std::size_t>(y.size());
  std::vector<double> v(real ? n : 2 * n);
  for (Eigen::Index i = 0; i < y.rows(); ++i)
    for (Eigen::Index j = 0; j < y.cols(); ++j) {
      const std::size_t k = static_cast<std::size_t>(i * y.cols() + j);
      if (real) v[k] = y(i, j).real();
      else { v[2 * k] = y(i, j).real(); v[2 * k + 1] = y(i, j).imag(); }
    }
  val o = val::object();
  o.set("dtype", real ? "float64" : "complex128");
  o.set("shape", y.cols() == 1 ? js_ints({y.rows()}) : js_ints({y.rows(), y.cols()}));
  val bytes = val::global("Uint8Array").new_(v.size() * 8);
  if (!v.empty()) bytes.call<void>("set", val(emscripten::typed_memory_view(v.size() * 8, reinterpret_cast<const std::uint8_t*>(v.data()))));
  o.set("bytes", bytes);
  o.set("copied", true);
  return o;
}
std::vector<std::int64_t> members_of(const val& m) { return ints_of(m); }

EMSCRIPTEN_BINDINGS(nxr_neuro_core) {
  using emscripten::class_;
  using emscripten::function;

  class_<HeapBuffer>("HeapBuffer").smart_ptr_constructor("HeapBuffer", &std::make_shared<HeapBuffer, double>).function("view", &HeapBuffer::view);

  class_<Instance>("Instance")
      .function("id", +[](const Instance& i) { return i.p->id(); })
      .function("name", +[](const Instance& i) { return i.p->name(); })
      .function("class_name", +[](const Instance& i) { return std::string(cl::schema::table_of(i.p->class_of())); })
      .function("stored", +[](const Instance& i) { return i.p->stored(); })
      .function("row", +[](const Instance& i) { return guard([&] { return js_json(i.p->row()); }); })
      .function("property", +[](const Instance& i, const std::string& n) { return guard([&] { return js_json(i.p->property(n)); }); })
      .function("properties", +[](const Instance& i) { return guard([&] { return js_json(i.p->properties()); }); })
      .function("relation", +[](const Instance& i, const std::string& n) { return guard([&] { return related(i.p->relation(n)); }); })
      .function("same", +[](const Instance& a, const Instance& b) { return a.p == b.p; })
      // a node's arrays
      .function("array_names", +[](const Instance& i) { return guard([&] { return val::array(i.as<cl::Node>("node")->array_names()); }); })
      .function("array", +[](const Instance& i, const std::string& n, val start, val stop) { return guard([&] { return array_js(i.as<cl::Node>("node")->array(n), start, stop); }); })
      .function("array_source", +[](const Instance& i, const std::string& n) {
        return guard([&] {
          const auto src = i.as<cl::Node>("node")->array(n);
          val o = val::object();
          o.set("shape", js_ints(src->shape())); o.set("dtype", src->dtype()); o.set("in_memory", src->in_memory());
          if (const auto* d = cl::device_buffer(*src)) {   // the GPU source: its device, layout and the executor's own object back
            o.set("device", d->device); o.set("layout", d->layout); o.set("executor", d->executor);
            if (d->executor != "c++") o.set("owner", *std::static_pointer_cast<const val>(d->owner));
          }
          return o;
        });
      })
      // a dataset
      .function("folder", +[](const Instance& i) { return guard([&] { return i.as<cl::Dataset>("dataset")->folder().string(); }); })
      .function("subjects", +[](const Instance& i) { return guard([&] { return js_list(i.as<cl::Dataset>("dataset")->subjects()); }); })
      .function("subject", +[](const Instance& i, const std::string& n) { return guard([&] { return js_instance(i.as<cl::Dataset>("dataset")->subject(n)); }); })
      // a subject
      .function("manifold", +[](const Instance& i, const std::string& n) { return guard([&] { return js_instance(i.as<cl::Subject>("subject")->manifold(n)); }); })
      .function("field", +[](const Instance& i, const std::string& n) { return guard([&] { return js_instance(i.as<cl::Subject>("subject")->field(n)); }); })
      .function("selection", +[](const Instance& i, const std::string& n) { return guard([&] { return js_instance(i.as<cl::Subject>("subject")->selection(n)); }); })
      .function("operator", +[](const Instance& i, const std::string& n) { return guard([&] { return js_instance(i.as<cl::Subject>("subject")->operator_(n)); }); })
      .function("manifolds", +[](const Instance& i) { return guard([&] { return js_list(i.as<cl::Subject>("subject")->manifolds()); }); })
      .function("fields", +[](const Instance& i) { return guard([&] { return js_list(i.as<cl::Subject>("subject")->fields()); }); })
      .function("selections", +[](const Instance& i) { return guard([&] { return js_list(i.as<cl::Subject>("subject")->selections()); }); })
      .function("operators", +[](const Instance& i) { return guard([&] { return js_list(i.as<cl::Subject>("subject")->operators()); }); })
      .function("measurements", +[](const Instance& i, val a, const std::string& measure, val field) {   // subject: (selection, measure, field); selection: (measure, field)
        return guard([&] {
          if (i.p->class_of() == cl::Class::subject)
            return js_instance(i.as<cl::Subject>("subject")->measurements(a.as<Instance>().as<cl::Selection>("selection"), measure, opt<cl::Field>(field, "field")));
          return js_instance(i.as<cl::Selection>("selection")->measurements(a.as<std::string>(), opt<cl::Field>(field, "field")));
        });
      })
      // a manifold
      .function("made_by", +[](const Instance& i) {
        return guard([&] { return i.p->class_of() == cl::Class::selection ? made_by(*i.as<cl::Selection>("selection")) : made_by(*i.as<cl::Manifold>("manifold")); });
      })
      .function("cells", +[](const Instance& i, int rank) {
        return guard([&] { const auto c = i.as<cl::Manifold>("manifold")->cells(rank); return c ? val(static_cast<double>(*c)) : val::null(); });
      })
      .function("eigenmodes", +[](const Instance& i) { return guard([&] { return Eigenmodes{i.as<cl::Manifold>("manifold")->eigenmodes()}; }); })
      .function("grid", +[](const Instance& i, val through, val vertex_channel) {
        return guard([&] {
          std::optional<ss::Through> t;
          if (!through.isUndefined() && !through.isNull()) t = ss::Through{through.as<Instance>().as<cl::Manifold>("manifold"), ints_of(vertex_channel)};
          return grid_js(ss::grid_of(i.as<cl::Manifold>("manifold"), t));
        });
      })
      .function("grid_structure", +[](const Instance& i, val mode) { return guard([&] { return js_json(ss::structure_of(i.as<cl::Manifold>("manifold"), mode_of(mode))); }); })
      .function("filterbank", +[](const Instance& i, val mode, double half_width) {
        return guard([&] { return Filterbank{ss::filterbank_of(i.as<cl::Manifold>("manifold"), mode_of(mode), half_width)}; });
      })
      // a field
      .function("time_line", +[](const Instance& i) { return guard([&] { return js_instance(i.as<cl::Field>("field")->time_line()); }); })
      .function("channels", +[](const Instance& i) { return guard([&] { return js_instance(i.as<cl::Field>("field")->channels()); }); })
      // a selection: the algebra
      .function("combine", +[](const Instance& i, const std::string& how, const Instance& other, const std::string& name) {
        return guard([&] {
          const auto a = i.as<cl::Selection>("selection"), b = other.as<cl::Selection>("selection");
          if (how == "union") return js_instance(ss::union_of(a, b, name));
          if (how == "intersection") return js_instance(ss::intersection_of(a, b, name));
          if (how == "difference") return js_instance(ss::difference_of(a, b, name));
          if (how == "toggle") return js_instance(ss::toggle(a, b, name));
          throw std::invalid_argument("how is union, intersection, difference or toggle (got '" + how + "')");
        });
      })
      // an operator
      .function("apply", +[](const Instance& i, const Instance& field, const std::string& name) {
        static bool warned = false;   // deprecated (2026-12-16): computes on the CPU outside the description; warned once per page
        if (!warned) { warned = true; val::global("console").call<void>("warn", std::string("Operator.apply is deprecated: it computes on the CPU outside the description. A computation is the core's operator, checked on attributes (check_fits), described (describe) and run by an engine.")); }
        return guard([&] { return js_instance(ss::apply(*i.as<cl::Operator>("operator"), *field.as<cl::Field>("field"), name)); });
      });

  // the runtime constructors (classes.h) and the product
  function("open_dataset", +[](const std::string& folder) { return guard([&] { return js_instance(cl::Dataset::open(folder)); }); });
  function("manifold_line", +[](double count, double spacing, const std::string& unit, double origin, const std::string& name, const std::string& dimension) {
    return guard([&] { return js_instance(cl::Manifold::line(static_cast<std::int64_t>(count), spacing, unit, origin, name, dimension)); });
  });
  function("manifold_surface", +[](val positions, val faces, const std::string& name, val tree) {
    return guard([&] {
      if (tree.isUndefined() || tree.isNull()) return js_instance(cl::Manifold::surface(source_of(positions), source_of(faces), name));
      Json record = json_of(tree["record"]);
      return js_instance(cl::Manifold::surface(source_of(positions), source_of(faces), name, source_of(tree["codes"]), std::move(record)));
    });
  });
  function("manifold_volume", +[](val spec) {   // {shape: [i, j, k], voxel_to_mm?: 16 numbers row-major, axes?: [3 names], name?}
    return guard([&] {
      const Json j = json_of(spec);
      std::vector<double> m = j.contains("voxel_to_mm") && !j["voxel_to_mm"].is_null() ? j["voxel_to_mm"].get<std::vector<double>>() : std::vector<double>{};
      std::vector<std::string> axes = j.contains("axes") ? j["axes"].get<std::vector<std::string>>() : std::vector<std::string>{"i", "j", "k"};
      return js_instance(cl::Manifold::volume(j.at("shape").get<std::vector<std::int64_t>>(), m, axes, j.value("name", std::string("volume"))));
    });
  });
  function("manifold_points", +[](val positions, const std::string& name) { return guard([&] { return js_instance(cl::Manifold::points(source_of(positions), name)); }); });
  function("field_made", +[](const Instance& on, val values, const std::string& name, const std::string& value_type, const std::string& unit) {
    return guard([&] { return js_instance(cl::Field::made(on.as<cl::Manifold>("manifold"), source_of(values), name, value_type, unit)); });
  });
  function("selection_cells", +[](const Instance& on, val cells, int rank, const std::string& name) {
    return guard([&] { return js_instance(cl::Selection::cells(on.as<cl::Manifold>("manifold"), source_of(cells), rank, name)); });
  });
  function("selection_labelling", +[](const Instance& on, val codes, val names, int rank, const std::string& name) {
    return guard([&] { return js_instance(cl::Selection::labelling(on.as<cl::Manifold>("manifold"), source_of(codes), emscripten::vecFromJSArray<std::string>(names), rank, name)); });
  });
  function("selection_spans", +[](const Instance& on, val spans, val names, const std::string& name) {
    return guard([&] { return js_instance(cl::Selection::spans(on.as<cl::Manifold>("manifold"), source_of(spans), emscripten::vecFromJSArray<std::string>(names), name)); });
  });
  function("operator_made", +[](const Instance& from, const Instance& to, val matrix, const std::string& name, const std::string& to_value_type) {
    return guard([&] { return js_instance(cl::Operator::made(from.as<cl::Manifold>("manifold"), to.as<cl::Manifold>("manifold"), source_of(matrix), name, "0", "0", to_value_type)); });
  });
  function("operator_csr", +[](const Instance& from, const Instance& to, val data, val indices, val indptr, const std::string& name, const std::string& to_value_type) {
    return guard([&] {
      return js_instance(cl::Operator::csr(from.as<cl::Manifold>("manifold"), to.as<cl::Manifold>("manifold"), source_of(data), source_of(indices), source_of(indptr), name, "0", "0",
                                           to_value_type));
    });
  });
  function("measurements_made", +[](const Instance& of, const std::string& measure, val members, val values, const std::string& unit, val field, const std::string& merge) {
    return guard([&] {
      return js_instance(cl::Measurements::made(of.as<cl::Selection>("selection"), measure, source_of(members), source_of(values), unit, opt<cl::Field>(field, "field"), merge));
    });
  });
  function("product", +[](const Instance& a, const Instance& b) {
    return guard([&] {
      if (a.p->class_of() == cl::Class::selection) return js_instance(cl::product(std::vector{a.as<cl::Selection>("selection"), b.as<cl::Selection>("selection")}));
      return js_instance(cl::product(std::vector{a.as<cl::Manifold>("manifold"), b.as<cl::Manifold>("manifold")}));
    });
  });
  function("factor", +[](const Instance& p) {
    return guard([&] { return p.p->class_of() == cl::Class::selection ? js_list(cl::factor(p.as<cl::Selection>("selection"))) : js_list(cl::factor(p.as<cl::Manifold>("manifold"))); });
  });
  function("class_property_names", +[](const std::string& cls) { return guard([&] { return class_names(cls, false); }); });
  function("class_relation_names", +[](const std::string& cls) { return guard([&] { return class_names(cls, true); }); });

  class_<LinearOp>("LinearOp")
      .function("form", +[](const LinearOp& o) { return o.a.form().name(); })
      .function("domain", +[](const LinearOp& o) { return js_space(o.a.domain()); })
      .function("codomain", +[](const LinearOp& o) { return js_space(o.a.codomain()); })
      .function("structure", +[](const LinearOp& o) { return val::array(ops::structureNames(o.a.structure())); })
      .function("inverse", +[](const LinearOp& o) { const auto i = o.a.inverse(); return i ? val(LinearOp{*i}) : val::null(); })
      .function("adjoint", +[](const LinearOp& o) { return LinearOp{o.a.H()}; })
      .function("apply", +[](const LinearOp& o, val x) { return guard([&] { return js_block(o.a.apply(block_of(x)), o.a.codomain()); }); })
      .function("describe", +[](const LinearOp& o, val options) {
        return guard([&] {
          nxr::session::DescribeOptions d;
          if (!options.isUndefined() && !options.isNull()) {
            if (!options["input"].isUndefined() && !options["input"].isNull()) d.input = options["input"].as<Instance>().as<cl::Field>("field");
            d.result_name = text_or(options["result_name"], d.result_name);
            d.result_id = text_or(options["result_id"], "");
            if (!options["tolerance"].isUndefined()) d.tolerance = options["tolerance"].as<double>();
            d.computed_where = text_or(options["computed_where"], d.computed_where);
            d.precision = text_or(options["precision"], d.precision);
          }
          const auto out = nxr::session::describe(o.a, d);
          val arrays = val::object();
          for (const auto& [id, src] : out.arrays) {   // copied out of the heap: the description's sources are freed when it returns (a view would dangle)
            val a = array_js(src, val::undefined(), val::undefined());
            if (!a["copied"].as<bool>()) { a.set("bytes", val::global("Uint8Array").new_(a["bytes"])); a.set("copied", true); }
            arrays.set(id, a);
          }
          val r = val::object();
          r.set("document", js_json(out.document));
          r.set("arrays", arrays);
          return r;
        });
      });
  // THE COMPUTE GRAPH (nxr/session/describe.h): a composition of declared operations checked on attributes, and described as the document an engine runs
  function("session_check_graph", +[](val composition) { return guard([&] { return js_json(nxr::session::check_fits(json_of(composition))); }); });
  function("session_describe_graph", +[](val composition) { return guard([&] { return js_json(nxr::session::describe(json_of(composition))); }); });
  function("linear_identity", +[](val space) { return guard([&] { return LinearOp{ops::identity(space_of(space))}; }); });
  function("linear_dense", +[](val matrix, val domain, val codomain) {
    return guard([&] {
      const auto m = block_of(matrix);
      if (m.imag().cwiseAbs().maxCoeff() == 0.0) return LinearOp{ops::dense(Eigen::MatrixXd(m.real()), space_of(domain), space_of(codomain))};
      return LinearOp{ops::dense(Eigen::MatrixXcd(m), space_of(domain), space_of(codomain))};
    });
  });
  function("linear_diagonal", +[](val gains, val space) { return guard([&] { return LinearOp{ops::diagonal(Eigen::VectorXcd(block_of(gains).col(0)), space_of(space))}; }); });
  function("linear_filter", +[](val space, val coordinates, const std::string& shape, double centre, double width, double half_width) {
    return guard([&] { return LinearOp{nxr::spectral::filter(space_of(space), Eigen::VectorXd(block_of(coordinates).col(0).real()), shape, centre, width, half_width)}; });
  });
  function("linear_restriction", +[](val space, val members, const std::string& selection) { return guard([&] { return LinearOp{ops::restriction(space_of(space), members_of(members), selection)}; }); });
  function("linear_embedding", +[](val space, val members, const std::string& selection) { return guard([&] { return LinearOp{ops::embedding(space_of(space), members_of(members), selection)}; }); });
  function("linear_restriction_of_codes", +[](val space, val labels, val codes, const std::string& selection) { return guard([&] { return LinearOp{ops::restrictionOfCodes(space_of(space), members_of(labels), members_of(codes), selection)}; }); });
  function("linear_embedding_of_codes", +[](val space, val labels, val codes, const std::string& selection) { return guard([&] { return LinearOp{ops::embeddingOfCodes(space_of(space), members_of(labels), members_of(codes), selection)}; }); });
  function("linear_fourier", +[](val time, const std::string& frequency_line, const std::string& norm) {
    return guard([&] {
      const auto n = norm == "ortho" ? nxr::spectral::Norm::Ortho : norm == "forward" ? nxr::spectral::Norm::Forward : nxr::spectral::Norm::Backward;
      return LinearOp{nxr::spectral::fourier(space_of(time), frequency_line, n)};
    });
  });
  function("linear_compose", +[](val chain) {
    return guard([&] {
      std::vector<ops::LinearOperator> c;
      const auto n = chain["length"].as<std::size_t>();
      for (std::size_t k = 0; k < n; ++k) c.push_back(chain[k].as<LinearOp>().a);
      return LinearOp{ops::compose(c)};
    });
  });
  function("linear_kronecker", +[](const LinearOp& first, const LinearOp& second) { return guard([&] { return LinearOp{ops::kronecker(first.a, second.a)}; }); });
  function("linear_sum", +[](const LinearOp& a, const LinearOp& b) { return guard([&] { return LinearOp{ops::sum(a.a, b.a)}; }); });
  // a sparse matrix [codomain x domain] in compressed rows (indptr [rows + 1], indices, values: real)
  function("linear_sparse", +[](val indptr, val indices, val values, val domain, val codomain) {
    return guard([&] {
      const auto d = space_of(domain), c = space_of(codomain);
      const auto p = ints_of(indptr), j = ints_of(indices);
      const Eigen::VectorXd v = block_of(values).col(0).real();
      if (static_cast<std::int64_t>(p.size()) != c.size + 1 || j.size() != static_cast<std::size_t>(v.size()) || p.back() != v.size())
        throw std::invalid_argument("compressed rows: indptr of " + std::to_string(c.size + 1) + ", indices and values of indptr's last");
      std::vector<Eigen::Triplet<double>> t;
      for (std::int64_t r = 0; r < c.size; ++r) for (auto k = p[r]; k < p[r + 1]; ++k) t.emplace_back(r, j[k], v(k));
      ops::Sparse m(c.size, d.size);
      m.setFromTriplets(t.begin(), t.end());
      return LinearOp{ops::sparse(std::move(m), d, c)};
    });
  });
  // U Vᴴ: U [codomain x rank], V [domain x rank], C order, real or complex
  function("linear_low_rank", +[](val U, val V, val domain, val codomain) {
    return guard([&] { return LinearOp{ops::lowRank(Eigen::MatrixXcd(block_of(U)), Eigen::MatrixXcd(block_of(V)), space_of(domain), space_of(codomain))}; });
  });
  function("linear_stack", +[](const std::string& kind, val parts) {
    return guard([&] {
      std::vector<ops::LinearOperator> c;
      const auto n = parts["length"].as<std::size_t>();
      for (std::size_t k = 0; k < n; ++k) c.push_back(parts[k].as<LinearOp>().a);
      if (kind == "vertical") return LinearOp{ops::verticalStack(c)};
      if (kind == "horizontal") return LinearOp{ops::horizontalStack(c)};
      if (kind == "block_diagonal") return LinearOp{ops::blockDiagonal(c)};
      throw std::invalid_argument("a stack is vertical, horizontal or block_diagonal, not '" + kind + "'");
    });
  });
  function("linear_scaled", +[](double re, double im, const LinearOp& a) { return guard([&] { return LinearOp{ops::scaled({re, im}, a.a)}; }); });
  function("operator_linear", +[](const Instance& i) { return guard([&] { return LinearOp{nxr::session::linear(*i.as<cl::Operator>("operator"))}; }); });

  class_<Eigenmodes>("Eigenmodes")
      .function("stem", +[](const Eigenmodes& e) { return e.e->stem(); })
      .function("of", +[](const Eigenmodes& e) { return js_instance(e.e->of()); })
      .function("eigenvectors", +[](const Eigenmodes& e) { return guard([&] { return js_instance(e.e->eigenvectors()); }); })
      .function("line", +[](const Eigenmodes& e) { return guard([&] { return js_instance(e.e->line()); }); })
      .function("triangulation", +[](const Eigenmodes& e) { return guard([&] { return js_instance(e.e->triangulation()); }); })
      .function("surface", +[](const Eigenmodes& e) { return guard([&] { return js_instance(e.e->surface()); }); })
      .function("eigenvalues", +[](const Eigenmodes& e) { return guard([&] { return js_instance(e.e->eigenvalues()); }); })
      .function("kinds", +[](const Eigenmodes& e) { return guard([&] { return js_instance(e.e->kinds()); }); })
      .function("properties", +[](const Eigenmodes& e) { return guard([&] { return js_json(e.e->properties()); }); })
      .function("largest_eigenvalue", +[](const Eigenmodes& e) { return guard([&] { return e.e->largest_eigenvalue(); }); })
      .function("synthesis", +[](const Eigenmodes& e, const std::string& kinds, const std::string& norm) { return guard([&] { return js_instance(e.e->synthesis(kinds, norm)); }); })
      .function("analysis", +[](const Eigenmodes& e, const std::string& kinds, const std::string& norm) { return guard([&] { return js_instance(e.e->analysis(kinds, norm)); }); });

  class_<FactorGrid>("FactorGrid")
      .function("kind", +[](const FactorGrid& f) { return std::string(f.f->kind() == g::FactorGrid::Kind::time ? "time" : f.f->kind() == g::FactorGrid::Kind::space ? "space" : "point"); })
      .function("name", +[](const FactorGrid& f) { return f.f->name(); })
      .function("elements", +[](const FactorGrid& f) { return static_cast<double>(f.f->elements()); })
      .function("levels_in", +[](const FactorGrid& f, val mode) { return guard([&] { return val::array(f.f->levels(mode_of(mode))); }); })
      .function("has", +[](const FactorGrid& f, int k, val mode) { return f.f->has(k, mode_of(mode)); })
      .function("cells", +[](const FactorGrid& f, int k) { return guard([&] { return static_cast<double>(f.f->cells(k)); }); })
      .function("cell_of", +[](const FactorGrid& f, int k, val element) {
        return guard([&] {
          if (!element.isUndefined() && !element.isNull()) return val(static_cast<double>(f.f->cellOf(k, static_cast<std::int64_t>(element.as<double>()))));
          if (f.f->kind() == g::FactorGrid::Kind::time) throw std::invalid_argument("a line's cell_of takes a sample");
          std::vector<std::int64_t> out(static_cast<std::size_t>(f.f->elements()));
          for (std::int64_t e = 0; e < f.f->elements(); ++e) out[static_cast<std::size_t>(e)] = f.f->cellOf(k, e);
          return int32_of(out);
        });
      })
      .function("order", +[](const FactorGrid& f) {
        return guard([&] {
          const g::Order& o = f.f->order();
          const std::int64_t n = o.identity() ? f.f->elements() : o.count;
          std::vector<std::int64_t> order(static_cast<std::size_t>(n)), rank(static_cast<std::size_t>(n));
          for (std::int64_t k = 0; k < n; ++k) { order[static_cast<std::size_t>(k)] = o.at(k); rank[static_cast<std::size_t>(k)] = o.rankOf(k); }
          val out = val::object();
          out.set("count", static_cast<double>(n)); out.set("identity", o.identity()); out.set("order", int32_of(order)); out.set("rank", int32_of(rank));
          return out;
        });
      })
      .function("range", +[](const FactorGrid& f, int k, double cell) {
        return guard([&] { const auto r = f.f->range(k, static_cast<std::int64_t>(cell)); return js_ints({r.first, r.second}); });
      })
      .function("parent", +[](const FactorGrid& f, int k, double cell, val mode) {
        return guard([&] {
          const auto p = f.f->parent(k, static_cast<std::int64_t>(cell), mode_of(mode));
          return p ? js_ints({p->first, p->second}) : val::null();
        });
      })
      .function("children", +[](const FactorGrid& f, int k, double cell, val mode) {
        return guard([&] {
          const auto c = f.f->children(k, static_cast<std::int64_t>(cell), mode_of(mode));
          val o = val::object();
          o.set("level", c.level); o.set("codes", js_ints(c.codes));
          return o;
        });
      })
      .function("neighbours", +[](const FactorGrid& f, int k, double cell) { return guard([&] { return js_ints(f.f->neighbours(k, static_cast<std::int64_t>(cell))); }); })
      .function("measure", +[](const FactorGrid& f, int k, double cell) { return guard([&] { return f.f->measure(k, static_cast<std::int64_t>(cell)); }); })
      .function("scale", +[](const FactorGrid& f, int k) { return guard([&] { return f.f->scale(k); }); })
      .function("level_for", +[](const FactorGrid& f, double scale, val mode) { return guard([&] { return f.f->levelFor(scale, mode_of(mode)); }); })
      .function("coarser", +[](const FactorGrid& f, int k, val mode) { return guard([&] { const auto c = f.f->coarser(k, mode_of(mode)); return c ? val(*c) : val::null(); }); })
      .function("finer", +[](const FactorGrid& f, int k, val mode) { return guard([&] { const auto c = f.f->finer(k, mode_of(mode)); return c ? val(*c) : val::null(); }); })
      // a line's
      .function("frequency", +[](const FactorGrid& f, int k) { return guard([&] { return f.line()->frequency(k); }); })
      .function("span", +[](const FactorGrid& f, int k, double cell) { return guard([&] { const auto s = f.line()->span(k, static_cast<std::int64_t>(cell)); return js_ints({s.first, s.second}); }); })
      .function("seconds", +[](const FactorGrid& f, int k, double cell) {
        return guard([&] { const auto s = f.line()->seconds(k, static_cast<std::int64_t>(cell)); val a = val::array(); a.call<void>("push", s.first); a.call<void>("push", s.second); return a; });
      })
      .function("chunk_level", +[](const FactorGrid& f, double samples, val mode) { return guard([&] { return f.line()->chunkLevel(static_cast<std::int64_t>(samples), mode_of(mode)); }); })
      // a line's or a tree's band
      .function("band", +[](const FactorGrid& f, int k, val mode) {
        return guard([&] {
          const auto b = std::dynamic_pointer_cast<const g::LineGrid>(f.f) ? f.line()->band(k, mode_of(mode)) : f.tree()->band(k, mode_of(mode));
          val a = val::array(); a.call<void>("push", b.first); a.call<void>("push", b.second); return a;
        });
      })
      // a surface's or a graph's (a tree)
      .function("diameter", +[](const FactorGrid& f, int j) { return guard([&] { return f.tree()->diameter(j); }); })
      .function("occupied", +[](const FactorGrid& f, int j) { return guard([&] { return static_cast<double>(f.tree()->occupied(j)); }); })
      .function("members", +[](const FactorGrid& f, int j, double cell) { return guard([&] { return int32_of(f.tree()->members(j, static_cast<std::int64_t>(cell))); }); })
      .function("centre", +[](const FactorGrid& f, int j, double cell) { return guard([&] { return static_cast<double>(f.tree()->centre(j, static_cast<std::int64_t>(cell))); }); })
      // a surface's tree as Manifold.surface takes it (made here, given to a made surface elsewhere: another copy of the module, a worker's)
      .function("tree", +[](const FactorGrid& f) {
        return guard([&] {
          if (std::dynamic_pointer_cast<const g::GraphGrid>(f.f)) throw std::invalid_argument("a surface's tree only (a graph manifold's tree is made by another method)");
          const auto t = f.tree()->tree();
          val out = val::object();
          out.set("codes", int32_of(std::vector<std::int64_t>(t.codes.begin(), t.codes.end())));
          out.set("record", js_json(Json{{"method", g::kTreeMethod}, {"version", g::kTreeVersion}, {"depth", t.depth}, {"slots", t.slots}}));
          return out;
        });
      });

  class_<ProductGrid>("ProductGrid")
      .function("space", +[](const ProductGrid& p) { return factor_js(p.p->spacePtr()); })
      .function("time", +[](const ProductGrid& p) { return factor_js(p.p->timePtr()); })
      .function("name", +[](const ProductGrid& p) { return p.p->name(); })
      .function("cells", +[](const ProductGrid& p, int sl, int tl) { return guard([&] { return static_cast<double>(p.p->cells(sl, tl)); }); })
      .function("code", +[](const ProductGrid& p, val c) { return guard([&] { return static_cast<double>(p.p->code(cell_in(c))); }); })
      .function("neighbours", +[](const ProductGrid& p, val c) {
        return guard([&] {
          val a = val::array();
          for (const auto& x : p.p->neighbours(cell_in(c))) a.call<void>("push", cell_js(x));
          return a;
        });
      });

  class_<Filterbank>("Filterbank")
      .function("size", +[](const Filterbank& b) { return static_cast<double>(b.b.size()); })
      .function("factors", +[](const Filterbank& b) { return bank_factors(b.b); })
      .function("gains", +[](const Filterbank& b, val coordinates, val members) {   // [points x members], row-major, a Float64Array (a copy)
        return guard([&] {
          std::vector<Eigen::VectorXd> coords;
          for (unsigned i = 0, n = coordinates["length"].as<unsigned>(); i < n; ++i) {
            const auto v = emscripten::vecFromJSArray<double>(val::global("Array").call<val>("from", coordinates[i]));
            coords.push_back(Eigen::Map<const Eigen::VectorXd>(v.data(), static_cast<Eigen::Index>(v.size())));
          }
          std::optional<std::vector<std::int64_t>> chosen;
          if (!members.isUndefined() && !members.isNull()) chosen = ints_of(members);
          const Eigen::MatrixXd G = ss::filterbank_gains(b.b, coords, chosen);
          const Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor> R = G;
          val data = val::global("Float64Array").new_(static_cast<std::size_t>(R.size()));
          if (R.size()) data.call<void>("set", val(emscripten::typed_memory_view(static_cast<std::size_t>(R.size()), R.data())));
          val o = val::object();
          o.set("data", data);
          o.set("shape", js_ints({R.rows(), R.cols()}));
          return o;
        });
      })
      .function("analysis", +[](const Filterbank& b, val coordinates, val coefficients, val members) {   // one {re, im, shape} block a filter wanted
        return guard([&] {
          std::optional<std::vector<std::int64_t>> chosen;
          if (!members.isUndefined() && !members.isNull()) chosen = ints_of(members);
          val out = val::array();
          for (const auto& w : ss::filterbank_analysis(b.b, coordinates_of(coordinates), complex_block(coefficients), chosen)) out.call<void>("push", complex_js(w));
          return out;
        });
      })
      .function("synthesis", +[](const Filterbank& b, val coordinates, val blocks) {   // the sum of every filter's block times its canonical dual
        return guard([&] {
          std::vector<Eigen::MatrixXcd> W;
          for (unsigned i = 0, n = blocks["length"].as<unsigned>(); i < n; ++i) W.push_back(complex_block(blocks[i]));
          return complex_js(ss::filterbank_synthesis(b.b, coordinates_of(coordinates), W));
        });
      })
      .function("coverage", +[](const Filterbank& b, double solved_top) {
        return guard([&] {
          if (!b.b.graph) throw std::invalid_argument("coverage is of an eigenvalue factor's filters");
          return val::array(nxr::spectral::graphfilterbank::coverage(*b.b.graph, b.b.domains[static_cast<std::size_t>(b.b.graphFactor)].top, solved_top));
        });
      })
      .function("filters_of", +[](const Filterbank& b, double atom) { return guard([&] { return val::array(b.b.filtersOf(static_cast<std::int64_t>(atom))); }); })
      .function("levels_of", +[](const Filterbank& b, double atom) { return guard([&] { return val::array(b.b.levelsOf(static_cast<std::int64_t>(atom))); }); })
      .function("atom_of", +[](const Filterbank& b, val filters) { return guard([&] { return static_cast<double>(b.b.atomOf(emscripten::vecFromJSArray<int>(filters))); }); })
      .function("atoms_at", +[](const Filterbank& b, val levels) { return guard([&] { return js_ints(b.b.atomsAt(emscripten::vecFromJSArray<int>(levels))); }); });

  class_<Session>("Session")
      .constructor<std::string, val>()
      .function("origin", +[](const Session& s) { return s.s->origin(); })
      .function("history_limit", +[](const Session& s) { return static_cast<double>(s.s->history_limit()); })
      .function("set_history_limit", +[](Session& s, double limit) { s.s->set_history_limit(static_cast<std::size_t>(limit)); })
      .function("grid_mode", +[](const Session& s) { return js_mode(s.s->grid_mode()); })
      .function("propose", +[](const Session& s, const std::string& name, const std::string& args) { return guard([&] { return s.s->propose(name, Json::parse(args)).to_json().dump(); }); })
      .function("resolve", +[](Session& s, const std::string& op) {
        return guard([&] {
          Json l = Json::array();
          for (const auto& o : s.s->resolve(operation_of(op))) l.push_back(o.to_json());
          return l.dump();
        });
      })
      .function("apply", +[](Session& s, const std::string& op) { return guard([&] { return s.s->apply(operation_of(op)).to_json().dump(); }); })
      .function("put_array", +[](Session& s, const std::string& id, val values) { guard([&] { s.s->put_array(id, ints_of(values)); }); })
      .function("put_made", +[](Session& s, const Instance& made) { guard([&] { s.s->put_made(made.p); }); })
      .function("set_device_budget", +[](Session& s, const std::string& device, double bytes) {   // bytes < 0: no limit
        guard([&] { s.s->set_device_budget(device, bytes < 0 ? std::nullopt : std::optional<std::int64_t>(static_cast<std::int64_t>(bytes))); });
      })
      .function("device_plan", +[](const Session& s) { return guard([&] { return s.s->device_plan().dump(); }); })
      .function("admit_run", +[](const Session& s, const std::string& device, val description) { return guard([&] { return js_json(s.s->admit_run(device, json_of(description))); }); })
      .function("state", +[](const Session& s) { return guard([&] { return s.s->state_json().dump(); }); })
      .function("log", +[](const Session& s) {
        Json l = Json::array();
        for (const auto& op : s.s->log()) l.push_back(op.to_json());
        return l.dump();
      })
      .function("camera", +[](const Session& s) {
        const auto& c = s.s->camera();
        if (!c) return Json().dump();
        auto v = [](const Eigen::Vector3d& x) { return Json::array({x[0], x[1], x[2]}); };
        return Json{{"right", v(c->right)}, {"up", v(c->up)}, {"view", v(c->view)}}.dump();
      })
      .function("subject", +[](const Session& s, const std::string& key) { return guard([&] { return js_instance(s.s->subject(key)); }); })
      .function("object", +[](const Session& s, const std::string& id) { return guard([&] { return js_instance(s.s->object(id)); }); })
      .function("value", +[](const Session& s, const std::string& id) {
        return guard([&] {
          const auto v = s.s->value(id);
          if (!v) return val::null();
          return int32_of(std::vector<std::int64_t>(v->indices.begin(), v->indices.end()));
        });
      })
      .function("grid", +[](Session& s, const std::string& manifold_id, val through, val vertex_channel) {
        return guard([&] {
          std::optional<ss::Through> t;
          if (!through.isUndefined() && !through.isNull()) t = ss::Through{through.as<Instance>().as<cl::Manifold>("manifold"), ints_of(vertex_channel)};
          return val(ProductGrid{s.s->grid(manifold_id, t)});
        });
      })
      .function("cell", +[](const Session& s) { return guard([&] { return cell_js(s.s->cell()); }); })
      .function("chunk", +[](const Session& s, const std::string& field, const std::string& name, val index) {
        return guard([&] { return s.s->chunk(field, name, index.isNull() || index.isUndefined() ? std::nullopt : std::optional<std::int64_t>(static_cast<std::int64_t>(index.as<double>()))).dump(); });
      })
      .function("extent", +[](const Session& s) { return guard([&] { const auto e = s.s->extent(); return e ? Json::array({e->first, e->second}).dump() : std::string("null"); }); })
      .function("cell_record", +[](Session& s, const std::string& m) { return guard([&] { return s.s->cell_record(m).dump(); }); })
      .function("trace_geodesic", +[](Session& s, double length) { return guard([&] { return s.s->trace_geodesic(length).dump(); }); })
      .function("trace_field", +[](Session& s, int steps, int sense) { return guard([&] { return s.s->trace_field(steps, sense).dump(); }); })
      .function("shortest_path", +[](Session& s, double to) { return guard([&] { return s.s->shortest_path(static_cast<std::int64_t>(to)).dump(); }); })
      .function("subscribe", +[](Session& s, val callback) {   // a token; `unsubscribe(token)` stops it
        const int token = s.next++;
        s.unsubscribe[token] = s.s->subscribe([callback](const ss::Operation& op) { callback(op.to_json().dump()); });
        return token;
      })
      .function("unsubscribe", +[](Session& s, int token) {
        const auto it = s.unsubscribe.find(token);
        if (it == s.unsubscribe.end()) return;
        it->second();
        s.unsubscribe.erase(it);
      })
      .function("be_sequencer", +[](Session& s, int handle) { guard([&] { s.s->be_sequencer(nxr_wasm::handle_of(handle)); }); });

  class_<Transport>("Transport")
      .function("receive", +[](Transport& t, const std::string& structured, val buffers) { guard([&] { t.t->receive(message_in(structured, buffers)); }); })
      .function("send", +[](Transport& t, const std::string& structured, val buffers) { guard([&] { t.t->send(message_in(structured, buffers)); }); })
      .function("closed", +[](Transport& t) { guard([&] { t.t->closed(); }); })
      .function("open", +[](const Transport& t) { return t.t->open(); });
  function("transport", +[](val send) { return Transport{std::make_shared<ss::CallbackTransport>(callback_js(send))}; });
  class_<Loopback>("Loopback")
      .function("a", +[](const Loopback& l) { return Transport{l.l->a}; })
      .function("b", +[](const Loopback& l) { return Transport{l.l->b}; })
      .function("pump", +[](Loopback& l) { return guard([&] { return static_cast<double>(l.l->pump()); }); })
      .function("close", +[](Loopback& l) { guard([&] { l.l->close(); }); });
  function("loopback", +[]() { return Loopback{std::make_shared<ss::Loopback>()}; });
  class_<Replica>("Replica")
      .constructor<Session&, std::string, bool>()
      .function("connect", +[](Replica& r, const Transport& t) { guard([&] { r.r->connect(t.t); }); })
      .function("read", +[](Replica& r, const std::string& object, const std::string& name, val start, val stop, val done) {
        guard([&] { r.r->read(object, name, ints_of(start), ints_of(stop), callback_js(done)); });
      })
      .function("read_cells", +[](Replica& r, const std::string& field, int space_level, int time_level, val cells, val done, const std::string& name) {
        guard([&] {
          std::vector<std::pair<std::int64_t, std::int64_t>> c;
          for (unsigned i = 0, n = cells["length"].as<unsigned>(); i < n; ++i)
            c.emplace_back(static_cast<std::int64_t>(cells[i][0].as<double>()), static_cast<std::int64_t>(cells[i][1].as<double>()));
          r.r->read_cells(field, space_level, time_level, c, callback_js(done), name);
        });
      })
      .function("read_chunk", +[](Replica& r, const std::string& field, const std::string& name, double index, val done) {
        guard([&] { r.r->read_chunk(field, name, static_cast<std::int64_t>(index), callback_js(done)); });
      })
      .function("resident_chunks", +[](const Replica& r) { return static_cast<double>(r.r->resident_chunks()); })
      .function("set_resident_chunks", +[](Replica& r, double n) { guard([&] { r.r->set_resident_chunks(static_cast<std::size_t>(n)); }); })
      .function("hold", +[](Replica& r, const std::string& object, const std::string& name, val source) { guard([&] { r.r->hold(object, name, source_of(source)); }); })
      .function("role", +[](const Replica& r) { return std::string(r.r->role() == ss::Replica::Role::sequencer ? "sequencer" : "follower"); })
      .function("connected", +[](const Replica& r) { return r.r->connected(); })
      .function("diverged", +[](const Replica& r) { return r.r->diverged(); })
      .function("refusals", +[](const Replica& r) { return Json(r.r->refusals()).dump(); });

#ifdef NXR_WEB_STORE
  // THE BROWSER MODULE'S CALLS THAT MAY REACH A GRANTED FOLDER (src/web.cpp): the same calls as above, bound `async` (JSPI: each returns a Promise, and the
  // module suspends while the browser's file calls settle). Only these may read or write /granted; a synchronous call that reaches it is refused by the browser.
  function("session_apply_io", +[](Session& s, const std::string& op) { return guard([&] { return s.s->apply(operation_of(op)).to_json().dump(); }); }, emscripten::async());
  function("open_dataset_io", +[](const std::string& folder) { return guard([&] { return js_instance(cl::Dataset::open(folder)); }); }, emscripten::async());
  function("subject_io", +[](const Instance& i, const std::string& n) { return guard([&] { return js_instance(i.as<cl::Dataset>("dataset")->subject(n)); }); }, emscripten::async());
  function("node_io", +[](const Instance& i, const std::string& cls, const std::string& n) {   // a subject's manifold, field, selection or operator, by name or id
    return guard([&] {
      const auto s = i.as<cl::Subject>("subject");
      if (cls == "manifold") return js_instance(s->manifold(n));
      if (cls == "field") return js_instance(s->field(n));
      if (cls == "selection") return js_instance(s->selection(n));
      if (cls == "operator") return js_instance(s->operator_(n));
      throw std::invalid_argument("a node is a manifold, field, selection or operator (got '" + cls + "')");
    });
  }, emscripten::async());
  function("relation_io", +[](const Instance& i, const std::string& n) { return guard([&] { return related(i.p->relation(n)); }); }, emscripten::async());
  function("list_io", +[](const Instance& i, const std::string& what) {   // a dataset's subjects, or a subject's manifolds, fields, selections or operators
    return guard([&] {
      if (what == "subjects") return js_list(i.as<cl::Dataset>("dataset")->subjects());
      const auto s = i.as<cl::Subject>("subject");
      if (what == "manifolds") return js_list(s->manifolds());
      if (what == "fields") return js_list(s->fields());
      if (what == "selections") return js_list(s->selections());
      if (what == "operators") return js_list(s->operators());
      throw std::invalid_argument("a list is of subjects, manifolds, fields, selections or operators (got '" + what + "')");
    });
  }, emscripten::async());
  function("measurements_io", +[](const Instance& subject, const Instance& selection, const std::string& measure) {
    return guard([&] { return js_instance(subject.as<cl::Subject>("subject")->measurements(selection.as<cl::Selection>("selection"), measure, nullptr)); });
  }, emscripten::async());
  // what it holds released inside a call that may wait (a database of a granted folder closed by the last object holding it): js/core.mjs drops a
  // collected object through it before deleting its handle
  function("drop_io", +[](Instance& i) { i.p.reset(); }, emscripten::async());
  function("session_drop_io", +[](Session& s) { s.s.reset(); }, emscripten::async());
  // a message handed in by a transport, where answering it may read the granted folder (a sequencer serving a copy's read, the rows of what comes into play)
  function("transport_receive_io", +[](Transport& t, const std::string& structured, val buffers) { guard([&] { t.t->receive(message_in(structured, buffers)); }); },
           emscripten::async());
  function("array_io", +[](const Instance& i, const std::string& n, val start, val stop) { return guard([&] { return array_js(i.as<cl::Node>("node")->array(n), start, stop); }); },
           emscripten::async());
#endif
}
