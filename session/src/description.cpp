// THE DESCRIPTION (nxr/session/describe.h): a composition of Operators applied to Fields, checked on attributes, composed first and written as the document
// an engine runs; and the composition of two linear Operators into one.
#include <algorithm>
#include <array>
#include <cmath>
#include <complex>
#include <cstring>
#include <functional>
#include <map>
#include <mutex>
#include <set>
#include <stdexcept>
#include <string>
#include <vector>

#include <Eigen/Dense>
#include <Eigen/Sparse>

#include "nxr/core/operation.h"
#include "nxr/linear_algebra/expression.h"
#include "nxr/io/classes/made_objects.h"
#include "nxr/io/templates.h"   // lane route-inputs: vertex blocks
#include "nxr/io/uuid.h"
#include "nxr/linear_algebra/linear_operator.h"
#include "nxr/geometry/surface_barrier.h"
#include "nxr/session/describe.h"
#include "nxr/session/objects.h"
#include "dispatch.h"

namespace nxr::session {

namespace cl = nxr::io::classes;
using io::Json;

namespace {

std::string shape_text(const Json& shape) {
  std::string out;
  for (const auto& d : shape) out += (out.empty() ? "" : ", ") + d.dump();
  return "[" + out + "]";
}

std::int64_t product(const Json& shape) {
  std::int64_t n = 1;
  for (const auto& d : shape) n *= d.get<std::int64_t>();
  return n;
}

// a manifold's count of cells of a rank (0 vertices, 1 edges, 2 faces, 3 volumes): a lattice's voxels are its only cells
std::int64_t cells_on(const Json& m, int rank, const Json& bidegree = Json()) {
  if (bidegree.is_array() && !bidegree.empty()) {   // a product's cells of one bidegree (rank above 3 possible): the manifold's count, from its factors' counts
    std::string key;
    for (const auto& r : bidegree) key += (key.empty() ? "" : ",") + std::to_string(r.get<int>());
    const Json n = m.contains("bidegrees") && m["bidegrees"].is_object() && m["bidegrees"].contains(key) ? m["bidegrees"][key] : Json();
    if (!n.is_number_integer()) throw std::invalid_argument("the manifold '" + m.value("id", std::string()) + "' does not record its count of cells of bidegree (" + key + ")");
    return n.get<std::int64_t>();
  }
  if (m.at("kind") == "lattice") {   // its voxels (rank 0); its edges, faces and cubes when its document counts them (cells)
    if (rank == 0) return product(m.at("shape"));
    const Json n = m.contains("cells") && m["cells"].is_array() && static_cast<int>(m["cells"].size()) > rank ? m["cells"][static_cast<std::size_t>(rank)] : Json();
    if (!n.is_number_integer()) throw std::invalid_argument("a lattice's cells are its voxels (rank 0), not cells of rank " + std::to_string(rank));
    return n.get<std::int64_t>();
  }
  if (rank == 0 && m.contains("count") && m["count"].is_number_integer()) return m["count"].get<std::int64_t>();
  const Json n = m.contains("cells") && m["cells"].is_array() && static_cast<int>(m["cells"].size()) > rank ? m["cells"][static_cast<std::size_t>(rank)] : Json();
  if (!n.is_number_integer()) throw std::invalid_argument("the manifold '" + m.value("id", std::string()) + "' does not record its count of cells of rank " + std::to_string(rank));
  return n.get<std::int64_t>();
}

// a field's rank: -1 for a field on STACKED cells of several ranks (a mixed form: its `ranks`, the blocks in that order)
int rank_of(const Json& field) { return field.value("rank", 0); }

// the ranks of the primal cells a field lies on: its one rank, or its stacked ranks in the order of their blocks
Json ranks_of(const Json& field) { return field.contains("ranks") ? field["ranks"] : Json::array({rank_of(field)}); }

// a manifold's count of the cells of each of `ranks` together (stacked cells: the blocks' counts added)
std::int64_t cells_on_ranks(const Json& m, const Json& ranks) {
  std::int64_t n = 0;
  for (const auto& r : ranks) n += cells_on(m, r.get<int>());
  return n;
}

std::int64_t cells_of(const Json& field) {
  if (field.contains("ranks")) return cells_on_ranks(field.at("manifold"), field["ranks"]);
  return cells_on(field.at("manifold"), rank_of(field), field.value("bidegree", Json()));
}

// a field document's cells: one rank, or stacked ranks (rank -1 and the ranks in the order of their blocks)
void set_cells(Json& doc, const Json& ranks) {
  if (ranks.size() == 1) {
    doc["rank"] = ranks[0];
    doc.erase("ranks");
  } else {
    doc["rank"] = -1;
    doc["ranks"] = ranks;
  }
}

// the ranks of the primal cells a cell key names ({key, parts: [{rank, dual}], stacked}, as an object's `cells`, `from_cells`, `to_cells` give it): one rank, or
// the ranks of a STACKED key ("0+1+2": every cell of those ranks, the blocks in that order); dual cells are refused (a product's bidegree is read by bidegree_in)
Json ranks_in(const Json& cells, const std::string& whose) {
  if (!cells.is_object()) return Json::array({0});
  const Json& parts = cells.value("parts", Json::array());
  if (parts.empty()) return Json::array({0});
  if (!cells.value("stacked", false) && parts.size() != 1)
    throw std::invalid_argument(whose + " lies on the cells '" + cells.value("key", std::string()) + "' of a product: name them by their bidegree");
  Json ranks = Json::array();
  for (const auto& part : parts) {
    if (part.value("dual", false))
      throw std::invalid_argument(whose + " lies on the cells '" + cells.value("key", std::string()) + "': a description holds values on primal cells");
    ranks.push_back(part.value("rank", 0));
  }
  return ranks;
}

// the ranks, one a factor, of the primal cells a cell key names when it names a product's bidegree ("3,1": more than one part), else empty
Json bidegree_in(const Json& cells) {
  if (!cells.is_object()) return Json::array();
  const Json& parts = cells.value("parts", Json::array());
  if (cells.value("stacked", false) || parts.size() < 2) return Json::array();
  Json b = Json::array();
  for (const auto& part : parts) {
    if (part.value("dual", false)) throw std::invalid_argument("the cells '" + cells.value("key", std::string()) + "' are dual: a description holds values on primal cells");
    b.push_back(part.value("rank", 0));
  }
  return b;
}

std::int64_t size_of(const Json& field) { return field.at("channels").get<std::int64_t>() * cells_of(field); }

std::shared_ptr<cl::Manifold> end_of(const cl::Operator& op, const std::string& which) {
  const cl::Related r = op.relation(which + "_manifold");
  const auto* m = std::get_if<std::shared_ptr<cl::Manifold>>(&r);
  if (!m || !*m) throw std::invalid_argument("operator '" + op.id() + "' names no " + which + " manifold");
  return *m;
}

// a manifold's count of cells of each rank (vertices, edges, faces, volumes), null when not recorded
Json cells_doc(const cl::Manifold& m) {
  Json cells = Json::array();
  const Json top = m.kind() ? Json() : m.property("rank");   // a product's cells go up to the sum of its factors' ranks (volume x line: 4)
  const int last = top.is_number_integer() ? std::max(3, top.get<int>()) : 3;
  for (int r = 0; r <= last; ++r) {
    const auto c = m.cells(r);
    cells.push_back(c ? Json(*c) : Json());
  }
  return cells;
}

// a manifold as the document names it, from its attributes: a volume is a lattice [D, H, W]; points, a line or a surface their count of vertices
Json manifold_doc(const cl::Manifold& m) {
  const std::string kind = m.kind().value_or("product");
  // with what it is meshed of and its spectral basis (derived from its attributes: classes.h, Manifold::kind's note), so an engine picks a gain's realisation
  if (cl::is_lattice_volume(m)) return Json{{"id", m.id()}, {"kind", "lattice"}, {"shape", m.property("shape")}, {"cells", cells_doc(m)}, {"cell_type", m.property("cell_type")}, {"signature", m.property("signature")}, {"basis", m.property("basis")}};
  const auto n = m.cells(0);
  if (!n) throw std::invalid_argument("the manifold '" + m.name() + "' does not record its count of vertices");
  Json doc{{"id", m.id()}, {"kind", kind}, {"count", *n}, {"cells", cells_doc(m)}, {"cell_type", m.property("cell_type")}, {"signature", m.property("signature")}, {"basis", m.property("basis")}};
  if (!m.kind()) {   // a product: its cells' counts by bidegree (key "3,1"), from its factors' counts, so a field of one bidegree is counted without a read
    Json by = Json::object();
    const Json fv = m.property("f_vector");
    if (fv.is_object() && fv.contains("by_bidegree"))
      for (const auto& entry : fv["by_bidegree"]) {
        std::string key;
        for (const auto& r : entry.at("bidegree")) key += (key.empty() ? "" : ",") + std::to_string(r.get<int>());
        if (entry.at("count").is_number_integer()) by[key] = entry.at("count");
      }
    doc["bidegrees"] = std::move(by);
  }
  return doc;
}

// an input field's attributes: [cells x channels] from its values' shape (nothing read)
Json field_doc(const cl::Field& f) {
  const auto m = std::get<std::shared_ptr<cl::Manifold>>(f.relation("manifold"));
  const auto shape = f.array("values")->shape();
  std::int64_t channels = 1;
  for (std::size_t k = 1; k < shape.size(); ++k) channels *= shape[k];
  const Json bidegree = bidegree_in(f.property("cells"));   // a product's cells of one bidegree: the rank is their sum (above 3 possible)
  Json doc{{"id", f.id()}, {"name", f.name()}, {"manifold", manifold_doc(*m)}, {"rank", 0},
           {"channels", channels}, {"components", channels}, {"value_type", f.property("value_type")}, {"data_type", f.array("values")->dtype()}};
  if (f.property("unit").is_string()) doc["unit"] = f.property("unit");   // a signature's "{role.unit}" names it
  if (bidegree.empty()) {
    set_cells(doc, ranks_in(f.property("cells"), "the field '" + f.name() + "'"));
  } else {
    int rank = 0;
    for (const auto& r : bidegree) rank += r.get<int>();
    doc["rank"] = rank;
    doc["bidegree"] = bidegree;
  }
  if (shape.empty() || shape[0] != cells_of(doc))
    throw std::invalid_argument("the field '" + f.name() + "' (" + f.id() + ") does not hold one row of values a cell of its manifold");
  return doc;
}

// the axis a dense Operator's matrix acts on: a matrix between manifolds (layout dense, csr) acts on the cells; a dense function on the channels unless it says
std::string over_of(const cl::Operator& op) {
  const std::string layout = op.row().value("layout", std::string());
  if (layout == "dense" || layout == "csr" || layout == "csc" || op.form() == "low_rank") return "cells";
  if (op.form() != "dense") return "";
  const Json p = op.property("params");
  return p.is_object() && p.contains("over") ? p["over"].get<std::string>() : std::string("channels");
}

Json params_of(const cl::Operator& op) {
  Json p = op.row().value("layout", std::string()) == "function" ? op.property("params") : Json::object();
  if (!p.is_object()) p = Json::object();
  const std::string over = over_of(op);
  if (!over.empty()) p["over"] = over;
  return p;
}

bool kind_fits(const std::string& document_kind, const std::string& declared) {
  if (declared == "any") return true;
  if (document_kind == "lattice") return declared == "volume" || declared == "graph";   // a lattice and a line are grid graphs
  if (document_kind == "line" && declared == "graph") return true;
  if (document_kind == "points" || document_kind == "surface") return declared == document_kind || declared == "graph";
  return document_kind == declared;
}

// the value type of a made field of `channels` channels: a field of more than three channels is `features` (a vector2 or vector3 has two or three numbers, a convolution's or
// a channel map's output keeps no such type); a field of at most three keeps the type its operation gives (out of features: a scalar, vector2 or vector3 by its channels)
Json value_type_for(std::int64_t channels, const Json& value_type) {
  if (channels > 3 && (value_type.is_null() || value_type == "scalar" || value_type == "real" || value_type == "vector" || value_type == "vector2" || value_type == "vector3" || value_type == "features"))
    return "features";
  if (channels <= 3 && value_type == "features") return channels == 1 ? "scalar" : channels == 2 ? "vector2" : "vector3";   // fewer channels out of features: no longer features
  return value_type;
}

Json made_field(const std::string& id, const std::string& name, Json manifold, std::int64_t channels, const Json& value_type, int rank = 0) {
  return Json{{"id", id}, {"name", name.empty() ? id : name}, {"manifold", std::move(manifold)}, {"rank", rank}, {"channels", channels}, {"components", channels},
              {"value_type", value_type_for(channels, value_type)}};
}
// a made field on the cells of `ranks` (one rank, or stacked ranks)
Json made_field_on(const std::string& id, const std::string& name, Json manifold, std::int64_t channels, const Json& value_type, const Json& ranks) {
  Json doc = made_field(id, name, std::move(manifold), channels, value_type);
  set_cells(doc, ranks);
  return doc;
}

// the count of a manifold's cells of rank 0, which a formula is evaluated at (a volume's voxels)
std::int64_t points_of(const cl::Manifold& m) {
  if (cl::is_lattice_volume(m)) return product(m.property("shape"));
  const auto n = m.cells(0);
  if (!n) throw std::invalid_argument("the manifold '" + m.name() + "' does not record its count of vertices");
  return *n;
}

// THE COORDINATES a manifold offers an expression (L-P11), from its attributes: a line its dimension's name (time, frequency, ...), origin + k spacing;
// a volume its axes' names (voxel indices, C order over its shape) and x y z (its voxel-to-mm transform); points and a surface x y z (their positions);
// a PRODUCT its factors' coordinates together (a cell of a product is a cell of each factor, the first factor fastest), a name two factors both offer
// refused. `offer_positions` is told which manifold's positions array the formula reads. Each document also states the manifold's kind and its cells
// (what the declared result is checked against), and its count of points.
Json coordinates_of(const cl::Manifold& m, const std::function<void(const cl::Manifold&)>& offer_positions) {
  const std::string kind = m.kind().value_or("product");
  Json doc;
  if (kind == "line") {
    const Json d = m.property("dimensions");
    const std::string name = d.is_array() && !d.empty() ? d[0].value("name", std::string("x")) : std::string("x");
    doc = Json{{"kind", "line"}, {"names", Json::array({name})}, {"origin", m.property("origin")}, {"spacing", m.property("spacing")}};
  } else if (cl::is_lattice_volume(m)) {
    Json names = m.property("axes");
    for (const char* c : {"x", "y", "z"}) names.push_back(c);
    doc = Json{{"kind", "lattice"}, {"names", names}, {"shape", m.property("shape")}, {"voxel_to_mm", m.property("voxel_to_mm")}};
  } else if (kind == "points" || kind == "surface" || kind == "volume") {   // a volume here is a cell complex (a lattice is above): x y z of its positions
    offer_positions(m);
    doc = Json{{"kind", "positions"}, {"names", Json::array({"x", "y", "z"})}};
  } else if (const auto made = m.made_by(); kind == "product" && made) {
    Json factors = Json::array(), names = Json::array();
    std::map<std::string, std::string> offered_by;   // a name -> the factor that offers it
    for (const auto& factor : made->of) {
      Json one = coordinates_of(*factor, [](const cl::Manifold&) {});   // the clash check comes before any positions are offered
      for (const auto& n : one.at("names")) {
        const std::string name = n.get<std::string>();
        const auto [at, fresh] = offered_by.emplace(name, factor->name());
        if (!fresh)
          throw std::invalid_argument("the factors '" + at->second + "' and '" + factor->name() + "' of the product '" + m.name() + "' both offer the coordinate '" + name +
                                      "': a formula on a product reads one coordinate by one name");
        names.push_back(name);
      }
      factors.push_back(std::move(one));
    }
    factors = Json::array();   // again, now that no name clashes, offering the positions
    for (const auto& factor : made->of) factors.push_back(coordinates_of(*factor, offer_positions));
    doc = Json{{"kind", "product"}, {"names", names}, {"factors", factors}};
  } else {
    throw std::invalid_argument("the manifold '" + m.name() + "' (" + kind + ") offers no coordinates to an expression yet");
  }
  doc["count"] = points_of(m);
  doc["manifold"] = Json{{"kind", kind}, {"cells", cells_doc(m)}};
  return doc;
}

// THE PLACEMENT OF A CONVOLUTION'S OUTPUT (describe.h `convolution_grid`): the output voxel's index in the input's lattice is, per axis, `a o + b` (forward: a =
// stride, b = (kernel - 1) / 2 - pad; transposed: a = 1 / stride, b = (pad - (kernel - 1) / 2) / stride), and the output's voxel-to-mm is the input's times it
std::array<double, 16> convolution_transform(const Json& input_voxel_to_mm, std::int64_t kernel, std::int64_t stride, std::int64_t pad, bool transpose) {
  std::array<double, 16> in{}, map{}, out{};
  for (int r = 0; r < 4; ++r)
    for (int c = 0; c < 4; ++c) in[static_cast<std::size_t>(4 * r + c)] = input_voxel_to_mm.at(static_cast<std::size_t>(r)).at(static_cast<std::size_t>(c)).get<double>();
  const double centre = (static_cast<double>(kernel) - 1.0) / 2.0 - static_cast<double>(pad), step = static_cast<double>(stride);
  for (int a = 0; a < 3; ++a) {
    map[static_cast<std::size_t>(5 * a)] = transpose ? 1.0 / step : step;
    map[static_cast<std::size_t>(4 * a + 3)] = transpose ? -centre / step : centre;
  }
  map[15] = 1.0;
  for (int r = 0; r < 4; ++r)
    for (int c = 0; c < 4; ++c)
      for (int k = 0; k < 4; ++k) out[static_cast<std::size_t>(4 * r + c)] += in[static_cast<std::size_t>(4 * r + k)] * map[static_cast<std::size_t>(4 * k + c)];
  return out;
}

// a convolution's output lattice from its input lattice [D, H, W] (torch's conv3d and conv_transpose3d; 0 when it would be empty)
std::int64_t convolution_extent(std::int64_t n, std::int64_t kernel, std::int64_t stride, std::int64_t pad, bool transpose) {
  if (transpose) return (n - 1) * stride - 2 * pad + kernel;
  return n + 2 * pad < kernel ? 0 : (n + 2 * pad - kernel) / stride + 1;
}

// the composition written out from its objects: arrays, input fields, operators (with their two manifolds for the check), held
struct Written {
  Json arrays = Json::array(), fields = Json::array(), operators = Json::array(), held = Json::array();
  std::map<std::string, std::shared_ptr<const cl::ArraySource>> sources;
  std::vector<std::shared_ptr<cl::Operator>> ops;   // the Operator of each step (null: one an earlier step of the composition makes, known by its attributes)
  std::vector<Json> to_docs;
  std::vector<std::string> from_ids;
  std::vector<Json> op_docs;   // each step's matrix over the cells, from attributes: {n_rows, n_cols, from_cells, to_cells, to_value_type} (dense, sparse, low_rank)
};

// an array of an object as the description lists it, once by id, with its source
void list_array(Written& w, const std::string& id, const std::shared_ptr<const cl::ArraySource>& src) {
  if (w.sources.count(id)) return;
  Json shape = Json::array();
  for (const auto d : src->shape()) shape.push_back(d);
  w.arrays.push_back(Json{{"id", id}, {"dtype", src->dtype()}, {"shape", shape}});
  w.sources[id] = src;
}

// a matrix over the cells from its Operator's attributes (the counts of its row; a low-rank pair's from its two arrays' shapes)
Json matrix_doc(const cl::Operator& op) {
  std::int64_t rows = op.row().value("n_rows", std::int64_t{0}), cols = op.row().value("n_cols", std::int64_t{0});
  if (op.form() == "low_rank" && op.array("left") && op.array("right")) {
    rows = op.array("left")->shape().at(0);
    cols = op.array("right")->shape().back();
  }
  return Json{{"n_rows", rows}, {"n_cols", cols}, {"from_cells", ranks_in(op.property("from_cells"), "operator '" + op.name() + "'")},
              {"to_cells", ranks_in(op.property("to_cells"), "operator '" + op.name() + "'")},
              {"to_value_type", op.form() == "low_rank" ? op.property("params").value("value_type", std::string("scalar")) : op.row().value("to_value_type", std::string("scalar"))}};
}

void write_step(Written& w, const Step& s, const std::shared_ptr<cl::Operator>& held_op, const std::string& output);

Written write(const Composition& c) {
  Written w;
  for (const auto& f : c.fields) {
    if (!f) throw std::invalid_argument("a composition's input field is missing");
    w.fields.push_back(field_doc(*f));
    w.sources[f->id()] = f->array("values");
  }
  std::string last;
  for (const auto& s : c.steps) {
    if (!s.op) throw std::invalid_argument("a composition's step has no operator");
    const std::string output = s.output.empty() ? io::uuid7() : s.output;
    last = output;
    write_step(w, s, s.op, output);
  }
  for (const auto& h : c.held) w.held.push_back(h);
  if (w.held.empty() && !last.empty()) w.held.push_back(last);
  return w;
}

// one step applying an Operator given as an object
void write_step(Written& w, const Step& s, const std::shared_ptr<cl::Operator>& held_op, const std::string& output) {
  {
    const cl::Operator& op = *held_op;
    const std::string form = op.form();
    if (form.empty())
      throw std::invalid_argument("operator '" + op.id() + "' (" + op.name() + ", layout " + op.row().value("layout", std::string()) +
                                  ") has no declared form an engine runs");
    if (!op.property("library").is_string()) throw std::invalid_argument("operator '" + op.id() + "': no operation of the library declares the form '" + form + "'");
    Json inputs = Json::object();
    for (const auto& [role, id] : s.inputs) inputs[role] = id;
    for (const auto& role : op.array_names()) {
      if (inputs.contains(role)) throw std::invalid_argument("operator '" + op.id() + "' (" + form + "): '" + role + "' is both its array and a field it reads");
      const auto src = op.array(role);
      const std::string id = op.id() + "/" + role;
      if (!w.sources.count(id)) {
        Json shape = Json::array();
        for (const auto d : src->shape()) shape.push_back(d);
        w.arrays.push_back(Json{{"id", id}, {"dtype", src->dtype()}, {"shape", shape}});
        w.sources[id] = src;
      }
      inputs[role] = id;
    }
    const auto from = end_of(op, "from"), to = end_of(op, "to");
    Json params = params_of(op);
    if (form == "convolution")   // every parameter is stated in the document (an engine defaults none): the kernel alone has no default
      for (const auto& [key, value] : std::vector<std::pair<const char*, Json>>{{"stride", 1}, {"pad", 0}, {"transpose", false}, {"relu", false}})
        if (!params.contains(key)) params[key] = value;
    if (form == "sample_at_points") {   // read at the positions of the to manifold (points or a surface) unless a field gives them, or at a lattice through `affine`
      const std::string to_kind = to->kind().value_or("product");
      const bool own_positions = !inputs.contains("points") && (to_kind == "points" || to_kind == "surface");
      if (own_positions) {   // the positions array, in the frame of the volume, in millimetres
        if (!params.contains("coordinates")) params["coordinates"] = "mm";
        const auto src = to->array("positions");
        const std::string id = to->id() + "/positions";
        if (!w.sources.count(id)) {
          Json shape = Json::array();
          for (const auto d : src->shape()) shape.push_back(d);
          w.arrays.push_back(Json{{"id", id}, {"dtype", src->dtype()}, {"shape", shape}});
          w.sources[id] = src;
        }
        inputs["positions"] = id;
      }
      if (params.value("coordinates", Json()) == Json("mm") && from->property("voxel_to_mm").is_array()) params["voxel_to_mm"] = from->property("voxel_to_mm");
    }
    if (form == "channel_map" && !params.contains("relu")) params["relu"] = false;
    if (form == "barrier_flow") {   // L-M29: the surface's faces as an array of the description, and every option stated (the separation alone has no default)
      if (inputs.contains("faces")) throw std::invalid_argument("operator '" + op.id() + "' (barrier_flow): 'faces' names its surface's faces: give the field '" + inputs["faces"].get<std::string>() + "' another role");
      const auto src = from->array("faces");
      if (!src) throw std::invalid_argument("operator '" + op.id() + "' (barrier_flow): its surface '" + from->name() + "' holds no faces");
      const std::string id = from->id() + "/faces";
      if (!w.sources.count(id)) {
        Json shape = Json::array();
        for (const auto d : src->shape()) shape.push_back(d);
        w.arrays.push_back(Json{{"id", id}, {"dtype", src->dtype()}, {"shape", shape}});
        w.sources[id] = src;
      }
      inputs["faces"] = id;
      const nxr::geometry::surface_barrier::Flow flow;
      for (const auto& [key, value] : std::vector<std::pair<const char*, Json>>{
               {"share", flow.barrier.share}, {"least", flow.barrier.least}, {"reach", flow.barrier.reach}, {"max_rounds", flow.barrier.maxRounds},
               {"max_iterations", flow.barrier.maxIterations}, {"band", flow.barrier.band}, {"resolution", flow.barrier.resolution}, {"step_share", flow.stepShare},
               {"tolerance", flow.tolerance}, {"move_tolerance", flow.moveTolerance}, {"max_steps", flow.maxSteps}, {"stall_steps", flow.stallSteps}})
        if (!params.contains(key)) params[key] = value;
    }
    if (form == "expression") {   // what the formula reads is the from manifold's coordinates, from its attributes (points' positions as an array)
      if (inputs.contains("positions"))
        throw std::invalid_argument("operator '" + op.id() + "' (expression, " + op.property("library").get<std::string>() + "): 'positions' names the manifold's positions array: give the field '" +
                                    inputs["positions"].get<std::string>() + "' another role");
      params["coordinates"] = coordinates_of(*from, [&](const cl::Manifold& m) {
        const auto src = m.array("positions");
        const std::string id = m.id() + "/positions";
        if (!w.sources.count(id)) {
          Json shape = Json::array();
          for (const auto d : src->shape()) shape.push_back(d);
          w.arrays.push_back(Json{{"id", id}, {"dtype", src->dtype()}, {"shape", shape}});
          w.sources[id] = src;
        }
        inputs["positions"] = id;
      });
    }
    if (form == "restriction") {   // a slice of a volume: its to manifold says what it is the slice of, and it must be the slice of this volume at these parameters
      const std::string where = "operator '" + op.id() + "' (restriction, " + op.property("library").get<std::string>() + "): ";
      const Json of = to->property("slice_of");
      if (!of.is_object()) throw std::invalid_argument(where + "its to manifold '" + to->name() + "' is no slice of a volume (make one with the session's slice)");
      if (of.at("volume") != Json(from->id())) throw std::invalid_argument(where + "its to manifold '" + to->name() + "' is a slice of another volume (" + of.at("volume").get<std::string>() + "), not '" + from->name() + "'");
      if (!params.contains("axis_position") || params["axis_position"] != of.at("axis_position") || !params.contains("index") || params["index"] != of.at("index"))
        throw std::invalid_argument(where + "its parameters " + params.dump() + " are not its to manifold's slice (axis " + of.at("axis").get<std::string>() + " at " + of.at("index").dump() + ")");
    }
    w.operators.push_back(Json{{"id", op.id()}, {"name", op.name()}, {"form", form}, {"library", op.property("library")}, {"linear", op.property("linear")},
                               {"stored", op.stored()}, {"from", from->id()}, {"to", to->id()}, {"inputs", inputs}, {"params", params},
                               {"output", output}, {"output_name", s.name}, {"cpu_only", form == "sparse" || form == "chebyshev"}});   // sparse (and a series in a sparse operator): run by the CPU engine only
    w.ops.push_back(held_op);
    w.to_docs.push_back(manifold_doc(*to));
    w.from_ids.push_back(from->id());
    w.op_docs.push_back(form == "dense" || form == "sparse" || form == "low_rank" ? matrix_doc(op) : Json());
  }
}

// THE CHECK, attributes only; returns the fields (inputs, then each output in order)
Json check(const Written& w) {
  std::map<std::string, Json> arrays, fields;
  for (const auto& a : w.arrays) arrays[a.at("id").get<std::string>()] = a;
  Json out = Json::array();
  for (const auto& f : w.fields) {
    const std::string id = f.at("id");
    if (fields.count(id)) throw std::invalid_argument("the field '" + id + "' is given twice");
    fields[id] = f;
    out.push_back(f);
  }
  for (std::size_t i = 0; i < w.operators.size(); ++i) {
    const Json& n = w.operators[i];
    const std::string id = n.at("id"), form = n.at("form");
    const std::string where = "operator '" + id + "' (" + form + ", " + n.at("library").get<std::string>() + "): ";
    auto fail = [&](const std::string& why) { throw std::invalid_argument(where + why); };
    const Json inputs = n.at("inputs"), p = n.at("params");
    auto field = [&](const std::string& role) -> const Json& {
      if (!inputs.contains(role)) fail("it reads no '" + role + "'");
      const std::string ref = inputs[role];
      if (!fields.count(ref)) fail("its '" + role + "' (" + ref + ") is not a field given or made before it");
      return fields.at(ref);
    };
    auto array = [&](const std::string& role) -> const Json& {
      if (!inputs.contains(role) || !arrays.count(inputs[role].get<std::string>())) fail("it holds no array '" + role + "'");
      return arrays.at(inputs[role].get<std::string>());
    };
    const std::string output = n.at("output");
    if (fields.count(output)) fail("its output '" + output + "' is already a field of the composition");
    if (form == "expression") {   // reads no field: the formulas' variables must be coordinates its manifold offers; the declared result is checked against it
      if (n.at("from") != n.at("to")) fail("an expression makes a field on the manifold whose coordinates it reads");
      if (!p.contains("expression")) fail("it has no formula (params.expression)");
      std::vector<std::string> formulas;
      if (p["expression"].is_string()) {
        formulas.push_back(p["expression"].get<std::string>());
      } else if (p["expression"].is_array() && !p["expression"].empty()) {
        for (const auto& f : p["expression"]) {
          if (!f.is_string()) fail("params.expression is a formula or a list of formulas (text), not " + p["expression"].dump());
          formulas.push_back(f.get<std::string>());
        }
      } else {
        fail("params.expression is a formula or a list of formulas (text), not " + p["expression"].dump());
      }
      const Json& names = p.at("coordinates").at("names");
      // THE FIELDS A FORMULA READS (#372): every input of the step but the positions array is a field, bound to the variable of its role's name. It is read at each cell
      // when it lies on the expression's manifold, and broadcast to every cell when its manifold has one cell (a reduction's output: one value). One channel each: a
      // formula's variable is a number. A name both a coordinate and an input is refused (neither shadows the other).
      std::vector<std::string> bound;
      for (const auto& [role, ref] : inputs.items()) {
        if (role == "positions" && arrays.count(ref.get<std::string>())) continue;   // the manifold's positions the document adds, not a field
        if (role == "positions") fail("'positions' names the manifold's positions array: another name for the field '" + ref.get<std::string>() + "'");
        if (std::find(names.begin(), names.end(), Json(role)) != names.end())
          fail("'" + role + "' is both a coordinate its manifold offers (" + names.dump() + ") and an input field: name the input otherwise");
        const Json& read = field(role);
        if (read.at("channels") != Json(1)) fail("the field '" + role + "' (" + read.at("id").get<std::string>() + ") has " + read.at("channels").dump() + " channels: a formula reads one number a cell");
        if (rank_of(read) != 0) fail("the field '" + role + "' lies on cells of rank " + std::to_string(rank_of(read)) + ": a formula is evaluated at rank 0");
        if (read.at("manifold").at("id") != n.at("from") && cells_of(read) != 1)
          fail("the field '" + role + "' lies on " + read.at("manifold").at("id").get<std::string>() + ", neither the manifold the expression is on nor one of one cell (a value broadcast to every cell)");
        bound.push_back(role);
      }
      std::set<std::string> read_by_a_formula;
      for (std::size_t k = 0; k < formulas.size(); ++k) {
        const std::string which = formulas.size() > 1 ? "formula " + std::to_string(k) + " " : std::string();
        std::vector<std::string> variables;
        try {
          variables = nxr::operators::Expression::parse(formulas[k]).variables();
        } catch (const std::invalid_argument& e) {
          fail(which + e.what());
        }
        for (const auto& v : variables) {
          read_by_a_formula.insert(v);
          if (std::find(names.begin(), names.end(), Json(v)) == names.end() && std::find(bound.begin(), bound.end(), v) == bound.end())
            fail(which + "reads '" + v + "', which its manifold does not offer (it offers " + names.dump() + ") and no input field is named (its input fields: " + Json(bound).dump() + ")");
        }
      }
      for (const auto& role : bound)
        if (!read_by_a_formula.count(role)) fail("its input field '" + role + "' is read by no formula");
      // THE DECLARED RESULT: components, value type, frame, unit and rank, each a stated value (none guessed), checked against the manifold's attributes
      const Json& on = p.at("coordinates").at("manifold");
      const std::string kind = on.at("kind");
      const std::int64_t components = static_cast<std::int64_t>(formulas.size());
      auto text_of = [&](const char* key, const std::string& fallback) {
        if (!p.contains(key)) return fallback;
        if (!p[key].is_string()) fail(std::string(key) + " is text, not " + p[key].dump());
        return p[key].get<std::string>();
      };
      if (p.contains("components") && p["components"] != Json(components))
        fail("components is " + p["components"].dump() + " but " + std::to_string(components) + " formula" + (components == 1 ? " is" : "s are") +
             " given (one formula a component)");
      const std::string value_type = text_of("value_type", components == 1 ? "scalar" : "vector");
      std::string stored_type;   // the name the store gives the value type
      if (value_type == "complex") fail("value_type 'complex' is not supported for an expression yet (a complex field would be two formulas, real and imaginary)");
      else if (value_type == "scalar" && components == 1) stored_type = "scalar";
      else if (value_type == "labelling" && components == 1) stored_type = "integer";
      else if (value_type == "vector" && (components == 2 || components == 3)) stored_type = "vector" + std::to_string(components);
      else if (value_type == "scalar" || value_type == "labelling") fail("value_type '" + value_type + "' takes one formula, not " + std::to_string(components));
      else if (value_type == "vector") fail("value_type 'vector' takes 2 or 3 formulas (components), not " + std::to_string(components));
      else fail("value_type is scalar, vector or labelling (complex is not supported yet), not '" + value_type + "'");
      const std::string frame = text_of("frame", "ambient");
      if (frame != "ambient" && frame != "tangent") fail("frame is ambient or tangent, not '" + frame + "'");
      if (frame == "tangent") {
        if (components != 2 && components != 3) fail("frame 'tangent' is for 2 or 3 components, not " + std::to_string(components));
        if (kind != "surface") fail("frame 'tangent' needs a surface (a tangent frame is a surface's); this manifold is a " + kind);
      }
      const std::string unit = text_of("unit", "");
      if (stored_type == "integer" && !unit.empty()) fail("unit '" + unit + "' on a labelling: codes have no unit");
      if (p.contains("rank") && !(p["rank"].is_number_integer() && p["rank"].get<int>() >= 0 && p["rank"].get<int>() <= 3)) fail("rank is 0, 1, 2 or 3, not " + p["rank"].dump());
      const int rank = p.value("rank", 0);
      if (rank > 0) {
        const Json& cells = on.at("cells");
        if (!cells[static_cast<std::size_t>(rank)].is_number_integer() || cells[static_cast<std::size_t>(rank)].get<std::int64_t>() == 0)
          fail("rank " + std::to_string(rank) + ": this " + kind + " has no cells of rank " + std::to_string(rank) + " (its cells: " + cells.dump() + "; null: not recorded)");
        fail("rank " + std::to_string(rank) + ": a formula is evaluated at points, so it gives values on vertices (rank 0); values on cells of rank " + std::to_string(rank) +
             " are integrals over them, made by composition: apply " + (rank == 1 ? "d0" : rank == 2 ? "d1" : "d2") +
             " (the exterior derivative) to the expression of rank " + std::to_string(rank - 1) + " (quadrature over cells is not built yet)");
      }
      Json result = made_field(output, n.at("output_name"), w.to_docs[i], components, stored_type);
      result["unit"] = unit;
      if (components > 1) result["frame"] = frame;
      fields[output] = result;
      out.push_back(result);
      continue;
    }
    const Json& main = field("x");
    const Json& to = w.to_docs[i];
    if (main.at("manifold").at("id") != w.from_ids[i])
      fail("reads '" + main.at("id").get<std::string>() + "' on " + main["manifold"]["id"].get<std::string>() + ", not on its from manifold " + w.from_ids[i]);
    const auto* d = nxr::operators::findOperationOfForm(form);
    if (!kind_fits(main.at("manifold").at("kind"), d->from.manifold))
      fail("reads a " + main.at("manifold").at("kind").get<std::string>() + ", the operation is declared from a " + d->from.manifold);

    Json result;
    if (form == "convolution") {   // the cell form of L-F02 on a lattice: Cin -> Cout channels, a cubic kernel, cross-correlation as torch's conv3d / conv_transpose3d
      const Json& x = main;
      if (x["manifold"]["kind"] != "lattice" || to.at("kind") != "lattice") fail("reads and writes lattices (a volume's voxels)");
      if (rank_of(x) != 0) fail("reads values on the voxels (rank 0), not on cells of rank " + std::to_string(rank_of(x)));
      auto whole = [&](const char* key, std::int64_t least) {
        if (!p.contains(key) || !p[key].is_number_integer() || p[key].get<std::int64_t>() < least)
          fail(std::string("params.") + key + " is a whole number of at least " + std::to_string(least) + ", not " + p.value(key, Json()).dump());
        return p[key].get<std::int64_t>();
      };
      auto flag = [&](const char* key) {
        if (!p.contains(key) || !p[key].is_boolean()) fail(std::string("params.") + key + " is true or false, not " + p.value(key, Json()).dump());
        return p[key].get<bool>();
      };
      const std::int64_t k = whole("kernel", 1), s = whole("stride", 1), pad = whole("pad", 0);
      const bool t = flag("transpose");
      flag("relu");
      const Json& wt = array("weights");
      if (wt.at("dtype") != "float32" && wt.at("dtype") != "float64") fail("its weights are float32 or float64, not " + wt.at("dtype").get<std::string>());
      const Json& ws = wt.at("shape");
      const std::int64_t in = x["channels"], out_c = ws.size() == 5 ? ws[t ? 1 : 0].get<std::int64_t>() : -1;
      if (ws.size() != 5 || ws[t ? 0 : 1] != in || ws[2] != k || ws[3] != k || ws[4] != k)
        fail("weights " + shape_text(ws) + " are not [" + (t ? std::to_string(in) + ", out" : "out, " + std::to_string(in)) + ", " + std::to_string(k) + ", " +
             std::to_string(k) + ", " + std::to_string(k) + "]");
      Json grid = Json::array();
      for (const auto& dj : x["manifold"]["shape"]) {
        const std::int64_t o = convolution_extent(dj.get<std::int64_t>(), k, s, pad, t);
        if (o < 1) fail("the input lattice " + shape_text(x["manifold"]["shape"]) + " is smaller than its kernel");
        grid.push_back(o);
      }
      if (grid != to.at("shape")) fail("makes the lattice " + shape_text(grid) + ", its to manifold is " + shape_text(to.at("shape")));
      if (!w.ops[i]) fail("a convolution is applied as an Operator given to the composition");
      const Json from_transform = end_of(*w.ops[i], "from")->property("voxel_to_mm");
      const Json to_transform = end_of(*w.ops[i], "to")->property("voxel_to_mm");
      if (!from_transform.is_array() || !to_transform.is_array()) fail("its two volumes state no voxel-to-mm transform to place the output by");
      const auto placed = convolution_transform(from_transform, k, s, pad, t);
      for (std::size_t e = 0; e < 16; ++e) {
        const double stated = to_transform.at(e / 4).at(e % 4).get<double>();
        if (std::abs(stated - placed[e]) > 1e-9 * (1.0 + std::abs(placed[e])))
          fail("its to volume is not placed where the output of this kernel, stride and padding lies (voxel-to-mm [" + std::to_string(e / 4) + "][" + std::to_string(e % 4) +
               "] is " + std::to_string(stated) + ", expected " + std::to_string(placed[e]) + "): make it with convolution_grid");
      }
      result = made_field(output, n.at("output_name"), to, out_c, x["value_type"]);
      if (inputs.contains("bias")) {
        const Json& b = array("bias");
        if (b.at("dtype") != "float32" && b.at("dtype") != "float64") fail("its bias is float32 or float64, not " + b.at("dtype").get<std::string>());
        if (b.at("shape").size() != 1 || product(b.at("shape")) != out_c) fail("the bias " + shape_text(b.at("shape")) + " is not one a channel (" + std::to_string(out_c) + ")");
      }
      if (inputs.contains("add")) {   // the epilogue's added field: the output's own cells and channels
        const Json& a = field("add");
        if (a.at("manifold").at("id") != to.at("id") || rank_of(a) != 0 || a.at("channels") != out_c)
          fail("the added field '" + a.at("id").get<std::string>() + "' is not the output's shape (the voxels of its to volume, " + std::to_string(out_c) + " channels)");
      }
    } else if (form == "sample_at_points") {   // L-M25: the volume's values read trilinear, corners aligned, at points or at another lattice's voxels
      if (main["manifold"]["kind"] != "lattice") fail("reads a lattice (a volume's voxels)");
      if (rank_of(main) != 0) fail("reads values on the voxels (rank 0), not on cells of rank " + std::to_string(rank_of(main)));
      if (!p.contains("outside") || (p["outside"] != "clamp" && p["outside"] != "zero"))
        fail("params.outside is 'clamp' (a position beyond the lattice reads the nearest voxel) or 'zero' (a position outside [0, n - 1] on any axis reads 0), not " + p.value("outside", Json()).dump());
      if (to.at("kind") == "lattice") {   // the patch read: every voxel of the to lattice at the voxel the affine map gives
        if (inputs.contains("points")) fail("a read onto a lattice's voxels takes params.affine, not a points field");
        if (p.contains("coordinates")) fail("a read onto a lattice's voxels states no params.coordinates: params.affine maps its voxels to the source's");
        if (!p.contains("affine") || !p["affine"].is_array() || p["affine"].size() != 16)
          fail("params.affine is the 16 numbers of a 4 x 4 map (row-major) from a voxel of the to lattice to a voxel of the source, not " + p.value("affine", Json()).dump());
        for (const auto& v : p["affine"])
          if (!v.is_number() || !std::isfinite(v.get<double>())) fail("params.affine is finite numbers");
        const auto& last = p["affine"];
        if (last[12] != 0 || last[13] != 0 || last[14] != 0 || last[15] != 1) fail("params.affine's last row is 0 0 0 1 (an affine map)");
      } else {
        if (to.at("kind") != "points" && to.at("kind") != "surface") fail("reads at the points of a points manifold or a surface, or at the voxels of a lattice, not at a " + to.at("kind").get<std::string>());
        if (p.contains("affine")) fail("params.affine is for a read onto a lattice's voxels");
        if (!p.contains("coordinates") || (p["coordinates"] != "mm" && p["coordinates"] != "voxel" && p["coordinates"] != "normalised"))
          fail("params.coordinates is 'mm' (through the volume's voxel-to-mm transform), 'voxel' (indices i j k) or 'normalised' ([-1, 1], x along the last axis, as torch's grid_sample with corners aligned), not " + p.value("coordinates", Json()).dump());
        if (p["coordinates"] == "mm" && !p.contains("voxel_to_mm")) fail("it reads in millimetres and its from volume states no voxel-to-mm transform");
        if (inputs.contains("points")) {
          const Json& q = field("points");
          if (q["channels"] != 3 || rank_of(q) != 0) fail("the points field holds three coordinates a point (x y z), not " + q["channels"].dump() + " channels");
          if (q["manifold"] != to) fail("its points field does not lie on its to manifold");
        } else {
          if (p["coordinates"] != "mm") fail("the positions of its to manifold are in millimetres: params.coordinates is 'mm', not " + p["coordinates"].dump());
          const Json& positions = array("positions");
          if (positions.at("shape").size() != 2 || positions["shape"][1] != 3) fail("the positions of its to manifold are not [V, 3]");
        }
      }
      result = made_field(output, n.at("output_name"), to, main["channels"], main["value_type"]);
    } else if (form == "channel_map") {   // L-O02: y(c) = W x(c) + bias [+ add(c)] [then max(., 0)] at every cell c: a dense map on the channels, the identity on the cells
      if (!p.contains("relu") || !p["relu"].is_boolean()) fail("params.relu is true or false, not " + p.value("relu", Json()).dump());
      const Json& wt = array("weights");
      if (wt.at("dtype") != "float32" && wt.at("dtype") != "float64") fail("its weights are float32 or float64, not " + wt.at("dtype").get<std::string>());
      const Json& ws = wt.at("shape");
      if (ws.size() != 2 || ws[1] != main["channels"])
        fail("weights " + shape_text(ws) + " are not [out, " + main["channels"].dump() + "] (one column a channel of the field)");
      const std::int64_t out_c = ws[0].get<std::int64_t>();
      if (out_c < 1) fail("its weights make no channel");
      if (inputs.contains("bias")) {
        const Json& b = array("bias");
        if (b.at("dtype") != "float32" && b.at("dtype") != "float64") fail("its bias is float32 or float64, not " + b.at("dtype").get<std::string>());
        if (b.at("shape").size() != 1 || product(b.at("shape")) != out_c) fail("the bias " + shape_text(b.at("shape")) + " is not one a channel (" + std::to_string(out_c) + ")");
      }
      if (inputs.contains("add")) {
        const Json& a = field("add");
        if (a.at("manifold") != main.at("manifold") || rank_of(a) != rank_of(main) || a.at("channels") != out_c)
          fail("the added field '" + a.at("id").get<std::string>() + "' is not the output's shape (the field's cells, " + std::to_string(out_c) + " channels)");
      }
      result = made_field(output, n.at("output_name"), main["manifold"], out_c, main["value_type"], rank_of(main));
    } else if (form == "barrier_flow") {   // L-M29: the start positions flowed toward the targets under the non-crossing barrier, on the surface's vertices
      if (n.at("from") != n.at("to")) fail("moves the vertices of its surface: its from and to are one surface");
      const Json& target = field("target");
      for (const Json* f : {&main, &target}) {
        if (f->at("manifold").at("id") != n.at("from") || rank_of(*f) != 0 || f->at("channels") != Json(3))
          fail("its '" + std::string(f == &main ? "x" : "target") + "' (" + f->at("id").get<std::string>() + ") is not three coordinates a vertex of its surface");
      }
      const std::int64_t vertices = cells_of(main);
      const Json& faces = array("faces");
      if (faces.at("dtype") != "int32" || faces.at("shape").size() != 2 || faces["shape"][1] != 3) fail("its surface's faces " + shape_text(faces.at("shape")) + " " + faces.at("dtype").get<std::string>() + " are not int32 [faces, 3]");
      if (inputs.contains("surface")) {
        const Json& labels = array("surface");
        if (labels.at("dtype") != "int32" || labels.at("shape") != Json::array({vertices}))
          fail("its array surface (a label a vertex) " + shape_text(labels.at("shape")) + " " + labels.at("dtype").get<std::string>() + " is not int32 [" + std::to_string(vertices) + "]");
      }
      for (const auto& [role, ref] : inputs.items())
        if (role != "x" && role != "target" && role != "faces" && role != "surface") fail("it reads no '" + role + "' (its roles: x, target, faces, surface)");
      const auto number = [&](const char* key) {
        if (!p.contains(key) || !p[key].is_number() || !std::isfinite(p[key].get<double>())) fail(std::string("params.") + key + " is a finite number" + (std::string(key) == "separation" ? " (the separation has no default)" : "") + ", not " + p.value(key, Json()).dump());
        return p[key].get<double>();
      };
      const auto whole = [&](const char* key, std::int64_t least) {
        if (!p.contains(key) || !p[key].is_number_integer() || p[key].get<std::int64_t>() < least) fail(std::string("params.") + key + " is a whole number of at least " + std::to_string(least) + ", not " + p.value(key, Json()).dump());
      };
      const double separation = number("separation"), share = number("share"), band = number("band"), reach = number("reach");
      if (separation < 0) fail("params.separation is 0 or more");
      if (!(share > 0 && share < 1)) fail("params.share is between 0 and 1");
      if (!(band >= 0 && band < 1)) fail("params.band is 0 or more and below 1");
      if (reach < 0 || (reach > 0 && !(reach > 2 * separation))) fail("params.reach is 0 (its default) or above twice the separation");
      for (const char* key : {"least", "resolution"}) if (number(key) < 0) fail(std::string("params.") + key + " is 0 or more");
      for (const char* key : {"step_share", "tolerance", "move_tolerance"}) if (!(number(key) > 0)) fail(std::string("params.") + key + " is above 0");
      whole("max_rounds", 0); whole("max_iterations", 1); whole("max_steps", 0); whole("stall_steps", 0);
      result = made_field(output, n.at("output_name"), to, 3, main["value_type"]);
    } else if (form == "reduce") {   // L-ME01: a field reduced over ALL the cells of its manifold by a rule, one value a channel, on a one-cell manifold
      if (!p.contains("rule") || (p["rule"] != "minimum" && p["rule"] != "maximum"))
        fail("params.rule is 'minimum' or 'maximum' (the rules built so far), not " + p.value("rule", Json()).dump());
      if (main.at("value_type") == "complex") fail("a complex field has no order: reduce its modulus or a part of it");
      if (to.at("kind") != "points" || to.at("count") != 1)
        fail("its result is one value a channel: its to manifold is one point (a points manifold of one), not a " + to.at("kind").get<std::string>() + " of " + to.value("count", Json()).dump() + " cells");
      if (cells_of(main) < 1) fail("the field has no cell to reduce over");
      result = made_field(output, n.at("output_name"), to, main["channels"], main["value_type"]);
    } else if (form == "neighbour_sum") {
      const Json& t = array("table");
      if (t.at("dtype") != "int32" || t.at("shape").size() != 2 || t["shape"][0] != cells_of(main))
        fail("the table " + shape_text(t.at("shape")) + " " + t.at("dtype").get<std::string>() + " is not int32 [" + std::to_string(cells_of(main)) + ", K]");
      result = made_field(output, n.at("output_name"), main["manifold"], main["channels"], main["value_type"], rank_of(main));
    } else if (form == "restriction") {   // the cells of a volume's lattice with one axis at one voxel: [D, H, W] -> the two remaining axes, the later fastest
      if (main["manifold"]["kind"] != "lattice") fail("reads a lattice (a volume's voxels)");
      if (rank_of(main) != 0) fail("reads values on the voxels (rank 0), not on cells of rank " + std::to_string(rank_of(main)));
      if (!p.contains("axis_position") || !p["axis_position"].is_number_integer() || p["axis_position"].get<int>() < 0 || p["axis_position"].get<int>() > 2)
        fail("params.axis_position is 0, 1 or 2 (the lattice's axis held fixed), not " + p.value("axis_position", Json()).dump());
      const Json& lattice = main["manifold"]["shape"];
      const auto fixed = static_cast<std::size_t>(p["axis_position"].get<int>());
      if (!p.contains("index") || !p["index"].is_number_integer() || p["index"].get<std::int64_t>() < 0 || p["index"].get<std::int64_t>() >= lattice[fixed].get<std::int64_t>())
        fail("params.index " + p.value("index", Json()).dump() + " is not a voxel of axis " + std::to_string(fixed) + " of " + shape_text(lattice) + " (0 to " + std::to_string(lattice[fixed].get<std::int64_t>() - 1) + ")");
      std::int64_t remaining = 1;
      for (std::size_t k = 0; k < 3; ++k)
        if (k != fixed) remaining *= lattice[k].get<std::int64_t>();
      if (to.at("kind") != "product" || to.at("count").get<std::int64_t>() != remaining)
        fail("makes " + std::to_string(remaining) + " cells (the two remaining axes of " + shape_text(lattice) + "); its to manifold is a " + to.at("kind").get<std::string>() + " of " + to.value("count", Json()).dump() + " cells");
      result = made_field(output, n.at("output_name"), to, main["channels"], main["value_type"]);
    } else if (form == "threshold") {   // s(c) = 1[f(c) in A]: an interval [low, high) (either end may be open) or a set of codes
      const bool interval = p.contains("low") || p.contains("high"), codes = p.contains("codes");
      if (interval == codes) fail("states either an interval (low, high) or codes, not both nor neither");
      if (codes && !p["codes"].is_array()) fail("its codes are not a list");
      result = made_field(output, n.at("output_name"), main["manifold"], main["channels"], "binary", rank_of(main));
    } else if (form == "chebyshev") {   // L-F02: g(M^-1 S) x by its Chebyshev series on [lower, upper], on the cells x lies on (the endomorphism of one rank)
      if (n.at("from") != n.at("to")) fail("maps the cells of one manifold to themselves: its from and to are one manifold");
      if (main.at("manifold").at("id") != n.at("from")) fail("its x lies on another manifold than its own");
      if (main.at("value_type") == "complex") fail("applies a real series: give the real and imaginary parts apart");
      for (const char* key : {"lower", "upper"})
        if (!p.contains(key) || !p[key].is_number() || !std::isfinite(p[key].get<double>())) fail(std::string("params.") + key + " is a finite number (the series' interval), not " + p.value(key, Json()).dump());
      if (!(p["upper"].get<double>() > p["lower"].get<double>())) fail("params.upper is above params.lower");
      if (!p.contains("order") || !p["order"].is_number_integer() || p["order"].get<std::int64_t>() < 0) fail("params.order is a whole number of at least 0, not " + p.value("order", Json()).dump());
      const std::int64_t rows = cells_of(main);
      const Json& mass = array("mass");
      if ((mass.at("dtype") != "float32" && mass.at("dtype") != "float64") || mass.at("shape") != Json::array({rows}))
        fail("its mass " + shape_text(mass.at("shape")) + " " + mass.at("dtype").get<std::string>() + " is not real [" + std::to_string(rows) + "] (one a cell of the field's rank)");
      const Json& c = array("coefficients");
      if ((c.at("dtype") != "float32" && c.at("dtype") != "float64") || c.at("shape") != Json::array({p["order"].get<std::int64_t>() + 1}))
        fail("its coefficients " + shape_text(c.at("shape")) + " are not real [order + 1 = " + std::to_string(p["order"].get<std::int64_t>() + 1) + "]");
      const Json& indptr = array("indptr");
      const Json& indices = array("indices");
      const Json& data = array("data");
      if ((indptr.at("dtype") != "int32" && indptr.at("dtype") != "int64") || indptr.at("shape") != Json::array({rows + 1}))
        fail("its stiffness' indptr " + shape_text(indptr.at("shape")) + " is not int32 or int64 [" + std::to_string(rows + 1) + "] (compressed rows of the field's cells)");
      if ((indices.at("dtype") != "int32" && indices.at("dtype") != "int64") || (data.at("dtype") != "float32" && data.at("dtype") != "float64") ||
          indices.at("shape").size() != 1 || indices.at("shape") != data.at("shape"))
        fail("its stiffness' indices " + shape_text(indices.at("shape")) + " and data " + shape_text(data.at("shape")) + " are not one entry each (integer indices, real data)");
      for (const auto& [role, ref] : inputs.items())
        if (role != "x" && role != "indptr" && role != "indices" && role != "data" && role != "mass" && role != "coefficients")
          fail("it reads no '" + role + "' (its roles: x, indptr, indices, data, mass, coefficients)");
      result = made_field(output, n.at("output_name"), main["manifold"], main["channels"], main["value_type"], rank_of(main));
    } else if (form == "laplacian") {   // L = D - A of a line's or a lattice's grid graph, from its shape
      const std::string k = main["manifold"]["kind"];
      if (k != "line" && k != "lattice") fail("is the grid Laplacian of a line or a lattice, not of a " + k);
      result = made_field(output, n.at("output_name"), main["manifold"], main["channels"], main["value_type"]);
    } else if (form == "dense" && p.at("over") == "channels") {
      const Json& as = array("values").at("shape");
      if (as.size() != 2 || as[1] != main["channels"]) fail(shape_text(as) + " times the field's " + main["channels"].dump() + " channels is not a product");
      result = made_field(output, n.at("output_name"), main["manifold"], as[0], main["value_type"], rank_of(main));
    } else if (form == "dense" || form == "sparse" || form == "low_rank") {   // over the cells, from one manifold to another (rows and columns from its attributes)
      const Json& m = w.op_docs[i];
      const std::int64_t rows = m.at("n_rows"), cols = m.at("n_cols");
      if (form == "low_rank") {   // left [rows x rank] times right [rank x cols]
        const Json& left = array("left").at("shape");
        const Json& right = array("right").at("shape");
        if (left.size() != 2 || right.size() != 2 || left[1] != right[0] || left[0] != Json(rows) || right[1] != Json(cols))
          fail("its left " + shape_text(left) + " and right " + shape_text(right) + " are not [" + std::to_string(rows) + " x rank] and [rank x " + std::to_string(cols) + "]");
      }
      // its two ends' cells (d0: vertices to edges; d1: edges to faces; a stored basis: a line of modes to the stacked cells 0+1+2): the field must lie on its from
      // cells; the result lies on its to cells
      const Json from_ranks = m.at("from_cells"), to_ranks = m.at("to_cells");
      const auto rank_text = [](const Json& ranks) { return ranks.size() == 1 ? ranks[0].dump() : ranks.dump(); };   // one rank as a number, stacked ranks as their list
      if (from_ranks != ranks_of(main)) fail("it reads values on cells of rank " + rank_text(from_ranks) + "; the field lies on cells of rank " + rank_text(ranks_of(main)));
      if (cols != cells_of(main)) fail("its " + std::to_string(cols) + " columns are not the field's " + std::to_string(cells_of(main)) + " cells");
      const std::int64_t to_cells = cells_on_ranks(to, to_ranks);
      if (to_cells == 0 || rows % to_cells != 0) fail("its " + std::to_string(rows) + " rows are not a whole count a cell of its to manifold (" + std::to_string(to_cells) + " cells of rank " + to_ranks.dump() + ")");
      result = made_field_on(output, n.at("output_name"), to, main["channels"].get<std::int64_t>() * (rows / to_cells), m.at("to_value_type"), to_ranks);
    } else {   // add, multiply, maximum: with a field of x's shape, an array broadcast over channels, cells or every value, or a constant
      const Json& x = main;
      if (inputs.contains("y")) {
        const std::string y = inputs["y"];
        if (fields.count(y)) {
          // x's shape, or a ONE-CELL field (a reduction's result) of x's channels or of one channel, broadcast over every cell (and channel) of x (#372)
          const Json& other = fields.at(y);
          const bool broadcast = cells_of(other) == 1 && (other.at("channels") == x.at("channels") || other.at("channels") == 1);
          if (size_of(other) != size_of(x) && !broadcast) fail("y is not x's shape (nor one cell of x's channels, or of one channel, to broadcast)");
        } else {
          const std::int64_t length = product(array("y").at("shape")), ch = x["channels"], cells = cells_of(x);
          const std::map<std::string, std::int64_t> ways{{"channels", ch}, {"cells", cells}, {"elements", ch * cells}};
          int hits = 0;
          for (const auto& way : ways) hits += way.second == length;
          if (p.contains("over")) {
            const std::string over = p["over"];
            if (!ways.count(over) || ways.at(over) != length) fail("the array y (" + std::to_string(length) + ") is not one a " + over);
          } else if (hits == 0) {
            fail("the array y (" + std::to_string(length) + ") is neither one a channel, one a cell nor one an element");
          } else if (hits > 1) {
            fail("an array of " + std::to_string(length) + " values broadcasts over x more than one way: say params.over");
          }
        }
      } else if (!p.contains("c") || !p["c"].is_number()) {
        fail("neither y nor a constant c");
      }
      result = made_field(output, n.at("output_name"), x["manifold"], x["channels"], x["value_type"], rank_of(x));
    }
    // a result that stays on the input's own cells (a gain, a threshold, a sum with a neighbour: same manifold, same rank) keeps the input's bidegree
    if (main.contains("bidegree") && result["manifold"] == main["manifold"] && rank_of(result) == rank_of(main) && !result.contains("bidegree")) result["bidegree"] = main["bidegree"];
    // and a result made with the input's rank -1 lies on its stacked cells
    if (rank_of(result) == -1 && !result.contains("ranks")) {
      if (!main.contains("ranks") || result["manifold"] != main["manifold"]) fail("makes a field on stacked cells it does not name");
      result["ranks"] = main["ranks"];
    }
    if (result["manifold"] != to) fail("makes a field on " + result["manifold"].dump() + ", its to manifold is " + to.dump());
    fields[output] = result;
    out.push_back(result);
  }
  for (const auto& h : w.held)
    if (!fields.count(h.get<std::string>())) throw std::invalid_argument("the held field '" + h.get<std::string>() + "' is not a field of the composition");
  // PRECISION FOLLOWS THE INPUT: every made field holds the run's precision, float64 when any input field is float64 and float32 when the input fields' real
  // values are all float32 (integer input fields alone, or none: float64, the precision an engine computes in then); an integer labelling holds int32 codes
  bool any_double = false, any_float = false;
  for (std::size_t k = 0; k < w.fields.size(); ++k) {
    const std::string dt = out[k].value("data_type", std::string());
    any_double = any_double || dt == "float64";
    any_float = any_float || dt == "float32";
  }
  const std::string precision = any_float && !any_double ? "float32" : "float64";
  for (std::size_t k = w.fields.size(); k < out.size(); ++k) out[k]["data_type"] = out[k].value("value_type", Json()) == "integer" ? std::string("int32") : precision;
  return out;
}

// the bytes of one value of a data type (float64, int64 and complex64: 8; complex128: 16; float32 and int32: 4; 16-bit: 2; 8-bit: 1); a type not named is
// refused, never guessed
std::int64_t bytes_per_value(const std::string& data_type) {
  if (data_type == "float64" || data_type == "int64" || data_type == "uint64" || data_type == "complex64") return 8;
  if (data_type == "complex128") return 16;
  if (data_type == "float32" || data_type == "int32" || data_type == "uint32") return 4;
  if (data_type == "float16" || data_type == "int16" || data_type == "uint16") return 2;
  if (data_type == "int8" || data_type == "uint8" || data_type == "bool") return 1;
  throw std::invalid_argument("the bytes of a value of data type '" + data_type + "' are not known");
}

// THE BYTES (each value by its data type: an array's dtype, a field's data_type): the arrays, the input fields, the held fields, and the WORKSPACE, the most
// intermediate fields alive at once (each from the operator that makes it to the last that reads it; an upper bound of an engine's pool); peak their sum
Json bytes_of(const Written& w, const Json& fields) {
  std::map<std::string, std::int64_t> size, last;
  std::map<std::string, bool> is_held, made_here;
  for (const auto& h : w.held) is_held[h.get<std::string>()] = true;
  for (const auto& f : fields) {   // bytes; a field whose count of cells only the run knows (a parameter not stated) counts none here, as an array of no shape
    std::int64_t values = 0;
    try { values = size_of(f); } catch (const std::invalid_argument&) {}
    size[f.at("id").get<std::string>()] = values * bytes_per_value(f.at("data_type").get<std::string>());
  }
  for (const auto& n : w.operators) made_here[n.at("output").get<std::string>()] = true;
  std::int64_t arrays = 0, inputs = 0, held = 0;
  for (const auto& a : w.arrays)
    if (a.at("shape").is_array()) arrays += bytes_per_value(a.at("dtype").get<std::string>()) * product(a.at("shape"));   // null: only the run knows it
  for (const auto& f : fields) {
    const std::string id = f.at("id");
    if (!made_here.count(id)) inputs += size[id];
    else if (is_held.count(id)) held += size[id];
  }
  for (std::size_t i = 0; i < w.operators.size(); ++i) {
    const Json reads = w.operators[i].at("inputs");   // a copy: items() of a temporary would dangle
    for (const auto& [role, ref] : reads.items())
      if (size.count(ref.get<std::string>())) last[ref.get<std::string>()] = static_cast<std::int64_t>(i);
  }
  std::int64_t live = 0, workspace = 0;
  std::map<std::string, bool> alive;
  for (std::size_t i = 0; i < w.operators.size(); ++i) {
    const std::string out = w.operators[i].at("output");
    if (!is_held.count(out)) { alive[out] = true; live += size[out]; }
    workspace = std::max(workspace, live);
    for (auto it = alive.begin(); it != alive.end();) {   // a field no later operator reads leaves the workspace
      const auto l = last.find(it->first);
      if (l == last.end() || l->second <= static_cast<std::int64_t>(i)) { live -= size[it->first]; it = alive.erase(it); } else ++it;
    }
  }
  return Json{{"arrays", arrays}, {"inputs", inputs}, {"held", held}, {"workspace", workspace}, {"peak", arrays + inputs + held + workspace}};
}

// ── THE PLAN OF A COMPOSITION WHOSE STEPS GIVE OBJECTS OF ANY CLASS (describe.h, Step::operation, operator_id, form + on): every object's attributes before anything runs ──

// the ranks a cell key names: one rank ("1") or stacked ranks ("0+1+2")
Json ranks_of_key(const std::string& key, const std::string& whose) {
  Json ranks = Json::array();
  std::size_t at = 0;
  while (true) {
    const std::size_t plus = key.find('+', at);
    const std::string part = key.substr(at, plus == std::string::npos ? std::string::npos : plus - at);
    if (part.size() != 1 || part[0] < '0' || part[0] > '3') throw std::invalid_argument(whose + ": the cells '" + key + "' are neither one rank nor stacked ranks (0+1+2)");
    ranks.push_back(part[0] - '0');
    if (plus == std::string::npos) break;
    at = plus + 1;
  }
  return ranks;
}

std::string key_of_ranks(const Json& ranks) {
  std::string key;
  for (const auto& r : ranks) key += (key.empty() ? "" : "+") + std::to_string(r.get<int>());
  return key;
}

// a volume's spacing along its three axes: the lengths of its voxel-to-mm transform's columns
Json spacing_of(const cl::Manifold& m) {
  const Json t = m.property("voxel_to_mm");
  if (!t.is_array() || t.size() < 3) throw std::invalid_argument("the volume '" + m.name() + "' states no voxel-to-mm transform");
  Json spacing = Json::array();
  for (std::size_t a = 0; a < 3; ++a) {
    double sum = 0;
    for (std::size_t r = 0; r < 3; ++r) sum += t[r][a].get<double>() * t[r][a].get<double>();
    spacing.push_back(std::sqrt(sum));
  }
  return spacing;
}

struct Planned {
  Written w;
  std::map<std::string, Json> objects;   // every object by id: {"class", "doc" (its attributes as the check reads them), "name", ...}
  std::map<std::string, std::shared_ptr<cl::Instance>> given;
  std::set<std::string> step_outputs;    // the fields the field steps make
  Json operations = Json::array();       // the implementations run as steps, in order
  Json order = Json::array();            // each step: {"field": id} or {"made": [ids]}
  bool fields_known = true;              // false while field steps are written that no check has read yet
  Json given_fields = Json::array();
  Json held = Json::array();             // every object held: fields and the objects implementations give
};

void know_manifold(Planned& p, const std::shared_ptr<cl::Manifold>& m) {
  if (!m || p.objects.count(m->id())) return;
  p.given[m->id()] = m;
  Json o{{"class", "manifold"}, {"doc", manifold_doc(*m)}, {"name", m->name()}, {"frame", m->property("coordinate_system")}};
  if (cl::is_lattice_volume(*m)) {
    o["spacing"] = spacing_of(*m);
    Json flat = Json::array();   // its transform, sixteen numbers row-major
    for (const auto& row : m->property("voxel_to_mm"))
      for (const auto& v : row) flat.push_back(v);
    o["voxel_to_mm"] = flat;
  }
  if (const Json unit = m->property("unit"); unit.is_string() && !unit.get<std::string>().empty()) o["unit"] = unit;   // a line's unit, a surface's frame's: what "{role.unit}" names
  p.objects[m->id()] = std::move(o);
}

void know_field(Planned& p, const std::shared_ptr<cl::Field>& f) {
  if (!f || p.objects.count(f->id())) return;
  know_manifold(p, std::get<std::shared_ptr<cl::Manifold>>(f->relation("manifold")));
  p.given[f->id()] = f;
  const Json doc = field_doc(*f);
  p.objects[f->id()] = Json{{"class", "field"}, {"doc", doc}, {"name", f->name()}};
  if (const Json unit = f->property("unit"); unit.is_string() && !unit.get<std::string>().empty()) p.objects[f->id()]["unit"] = unit;   // what "{role.unit}" names
  p.w.fields.push_back(doc);
  p.w.sources[f->id()] = f->array("values");
  p.given_fields.push_back(doc);
}

void know_operator(Planned& p, const std::shared_ptr<cl::Operator>& op) {
  if (!op || p.objects.count(op->id())) return;
  const auto from = end_of(*op, "from"), to = end_of(*op, "to");
  know_manifold(p, from);
  know_manifold(p, to);
  p.given[op->id()] = op;
  const std::string form = op->form();
  Json doc{{"id", op->id()}, {"name", op->name()}, {"form", form}, {"from", from->id()}, {"to", to->id()}, {"linear", op->property("linear")}, {"arrays", Json::object()}};
  if (form == "dense" || form == "sparse" || form == "low_rank") doc.update(matrix_doc(*op));
  for (const auto& name : op->array_names()) doc["arrays"][name] = op->id() + "/" + name;
  p.objects[op->id()] = Json{{"class", "operator"}, {"doc", doc}, {"name", op->name()}};
}

// A PARTITION SELECTION a step runs over (Step::over): its pieces in cells, decoded by io (classes::Selection::pieces); any other selection is known by its class
void know_selection(Planned& p, const std::shared_ptr<cl::Selection>& s) {
  if (!s || p.objects.count(s->id())) return;
  p.given[s->id()] = s;
  // its attributes from its row: its type, its count of members, the manifold it selects on and the cells' rank
  const cl::Related related = s->relation("manifold");
  const auto on = std::get_if<std::shared_ptr<cl::Manifold>>(&related);
  if (on && *on) know_manifold(p, *on);
  Json doc{{"id", s->id()}, {"type", s->row().value("type", Json())}, {"count", s->row().value("n_members", Json())}, {"manifold", on && *on ? Json((*on)->id()) : Json()},
           {"cell", s->row().value("cell", Json())}};
  Json o{{"class", "selection"}, {"name", s->name()}, {"doc", doc}};
  if (const auto pieces = s->pieces()) {
    o["pieces"] = Json{{"width", pieces->width}, {"overlap", pieces->overlap}, {"count", pieces->count}, {"cells", pieces->cells}, {"line", pieces->line}};
    // lane loop-wiring: the line's spacing and origin, stated to an implementation run over the pieces (pieces_spacing, pieces_origin)
    o["pieces"]["spacing"] = on && *on ? (*on)->property("spacing") : Json();
    const Json origin = on && *on ? (*on)->property("origin") : Json();
    o["pieces"]["origin"] = origin.is_number() ? origin : Json(0.0);
  }
  p.objects[s->id()] = std::move(o);
}

// the slowest factor of a manifold (the manifold itself when it is no product): a given product's last factor, or a planned product's
std::string slowest_factor(const Planned& p, const std::string& id) {
  if (const auto planned = p.objects.find(id); planned != p.objects.end() && planned->second.contains("factors")) return planned->second.at("factors").back();
  if (const auto g = p.given.find(id); g != p.given.end())
    if (const auto m = std::dynamic_pointer_cast<cl::Manifold>(g->second); m && m->made_by()) return cl::factor(m).back()->id();
  return id;
}
// whether a manifold is the line `line` or has it as a factor
bool has_factor(const Planned& p, const std::string& id, const std::string& line) {
  if (id == line) return true;
  if (const auto planned = p.objects.find(id); planned != p.objects.end() && planned->second.contains("factors"))
    for (const auto& f : planned->second.at("factors"))
      if (f == Json(line)) return true;
  if (const auto g = p.given.find(id); g != p.given.end())
    if (const auto m = std::dynamic_pointer_cast<cl::Manifold>(g->second); m && m->made_by())
      for (const auto& f : cl::factor(m))
        if (f->id() == line) return true;
  return false;
}

// lane loop-wiring: A MANIFOLD'S FACTORS' ATTRIBUTES, one entry a factor (itself when it is no product): {cells, spacing, origin, unit}, each null where the
// factor states none (a line states all four; points their count). A planned made line's from its plan ("line"), a planned product's from its factors.
Json factor_attributes(const Planned& p, const std::string& id) {
  Json out{{"cells", Json::array()}, {"spacing", Json::array()}, {"origin", Json::array()}, {"unit", Json::array()}};
  const auto add_manifold = [&](const std::shared_ptr<cl::Manifold>& m) {
    const Json n = m->property("n_vertices"), spacing = m->property("spacing"), origin = m->property("origin"), unit = m->property("unit");
    const bool line = m->kind() == std::optional<std::string>("line");
    out["cells"].push_back(n.is_number_integer() ? n : Json());
    out["spacing"].push_back(line && spacing.is_number() ? spacing : Json());
    out["origin"].push_back(line ? (origin.is_number() ? origin : Json(0.0)) : Json());
    out["unit"].push_back(unit.is_string() ? unit : Json());
  };
  const auto add_planned = [&](const std::string& factor) {
    if (const auto g = p.given.find(factor); g != p.given.end())
      if (const auto m = std::dynamic_pointer_cast<cl::Manifold>(g->second)) return add_manifold(m);
    const auto planned = p.objects.find(factor);
    const Json line = planned == p.objects.end() ? Json() : planned->second.value("line", Json());
    const Json cells = planned == p.objects.end() ? Json() : planned->second.at("doc").value("cells", Json());
    out["cells"].push_back(cells.is_array() && !cells.empty() ? cells[0] : Json());
    out["spacing"].push_back(line.is_object() ? line.value("spacing", Json()) : Json());
    out["origin"].push_back(line.is_object() ? line.value("origin", Json()) : Json());
    out["unit"].push_back(line.is_object() ? line.value("unit", Json()) : Json());
  };
  if (const auto planned = p.objects.find(id); planned != p.objects.end() && planned->second.contains("factors")) {
    for (const auto& f : planned->second.at("factors")) add_planned(f.get<std::string>());
    return out;
  }
  if (const auto g = p.given.find(id); g != p.given.end())
    if (const auto m = std::dynamic_pointer_cast<cl::Manifold>(g->second); m && m->made_by()) {
      for (const auto& f : cl::factor(m)) add_manifold(f);
      return out;
    }
  add_planned(id);
  return out;
}

// lane loop-wiring: the partition a field was made over, one draw a piece: a field this plan makes (`over` of its planned object), or a given field whose
// factored layout keeps it (io partition_of); empty for none
std::string partition_of_field(const Planned& p, const std::string& id) {
  if (const auto planned = p.objects.find(id); planned != p.objects.end() && planned->second.contains("over")) return planned->second.at("over");
  if (const auto g = p.given.find(id); g != p.given.end())
    if (const auto f = std::dynamic_pointer_cast<cl::Field>(g->second))
      if (const auto values = f->array("values"))
        if (const auto partition = cl::partition_of(*values)) return partition->id();
  return {};
}

// lane loop-wiring-2: THE PARTITION A READ FIELD WAS MADE OVER, stated as numbers (<key>_partition_width, _overlap, _count, _cells, _spacing, _origin): a
// given field's (io partition_of, known here as a selection) or one this plan makes (`over`); nothing stated for a field made over none
void partition_attributes(Planned& p, const std::string& id, const std::string& key, Json& params) {
  std::string partition;
  if (const auto planned = p.objects.find(id); planned != p.objects.end() && planned->second.contains("over")) partition = planned->second.at("over");
  else if (const auto g = p.given.find(id); g != p.given.end())
    if (const auto f = std::dynamic_pointer_cast<cl::Field>(g->second))
      if (const auto values = f->array("values"))
        if (const auto kept = cl::partition_of(*values)) {
          know_selection(p, kept);
          partition = kept->id();
        }
  if (partition.empty() || !p.objects.count(partition) || !p.objects.at(partition).contains("pieces")) return;
  const Json& pieces = p.objects.at(partition).at("pieces");
  for (const char* a : {"width", "overlap", "count", "cells", "spacing", "origin"}) params[key + "_partition_" + a] = pieces.value(a, Json());
}

// the field steps' outputs read by the check so far, as objects
void know_step_outputs(Planned& p) {
  if (p.fields_known) return;
  for (const auto& f : check(p.w)) {
    const std::string id = f.at("id");
    if (!p.objects.count(id)) p.objects[id] = Json{{"class", "field"}, {"doc", f}, {"name", f.value("name", id)}};
  }
  p.fields_known = true;
}

Json counts_of(const Json& manifold);

// a manifold a signature names: a role's manifold, or an end of a role's operator ("role.from", "role.to"), or the manifold a role's field lies on ("role.on")
std::string manifold_named(Planned& p, const std::map<std::string, std::string>& roles, const std::string& spec, const std::string& where) {
  if (const auto bar = spec.find('|'); bar != std::string::npos) {   // alternatives: the first whose role the step reads or makes
    std::size_t at = 0;
    while (true) {
      const std::size_t next = spec.find('|', at);
      const std::string part = spec.substr(at, next == std::string::npos ? std::string::npos : next - at);
      if (roles.count(part.substr(0, part.find('.'))) || next == std::string::npos) return manifold_named(p, roles, part, where);
      at = next + 1;
    }
  }
  if (const auto times = spec.find('*'); times != std::string::npos) {   // the product of manifolds ("a.on*a.on"), each a factor of no product
    std::vector<std::shared_ptr<cl::Manifold>> factors;
    std::vector<std::string> ids;
    bool made = false;   // a factor made in the composition (not given): the product is planned from the factors' attributes, made when the step runs
    std::size_t at = 0;
    while (true) {
      const std::size_t next = spec.find('*', at);
      std::string part = spec.substr(at, next == std::string::npos ? std::string::npos : next - at);
      if (!part.empty() && part.back() == '?') {   // lane loop-wiring-2: an optional factor, left out when the step neither reads nor makes its role
        part.pop_back();
        if (!roles.count(part.substr(0, part.find('.')))) {
          if (next == std::string::npos) break;
          at = next + 1;
          continue;
        }
      }
      const std::string id = manifold_named(p, roles, part, where);
      const auto g = p.given.find(id);
      const auto m = g == p.given.end() ? nullptr : std::dynamic_pointer_cast<cl::Manifold>(g->second);
      if (!m && (!p.objects.count(id) || p.objects.at(id).at("class") != "manifold" || p.objects.at(id).contains("factors")))
        throw std::invalid_argument(where + "the factor '" + id + "' of the product '" + spec + "' is no manifold given or made before it, nor a factor of no product");
      made = made || !m;
      factors.push_back(m);
      ids.push_back(id);
      if (next == std::string::npos) break;
      at = next + 1;
    }
    if (made) {   // A PRODUCT OF MADE MANIFOLDS: its id the one io derives from the factors' ids; its counts of cells from theirs (by rank, the factors' counts convolved), null where one is not known
      const std::string id = cl::product_id(ids);
      if (p.objects.count(id)) return id;
      Json counts = Json::array({1, 0, 0, 0});
      bool known = true;
      std::string name;
      for (const auto& f : ids) {
        const Json own = counts_of(p.objects.at(f).at("doc"));
        name += (name.empty() ? "" : " × ") + p.objects.at(f).value("name", f);
        int top = -1;
        for (int r = 0; r < 4; ++r)
          if (own[static_cast<std::size_t>(r)].is_number_integer()) top = r;
        if (top < 0 || own[0].is_null()) { known = false; continue; }
        Json next = Json::array({0, 0, 0, 0});
        for (int i = 0; i < 4; ++i)
          for (int j = 0; j <= top && i + j < 4; ++j)
            next[static_cast<std::size_t>(i + j)] = next[static_cast<std::size_t>(i + j)].get<std::int64_t>() + counts[static_cast<std::size_t>(i)].get<std::int64_t>() * (own[static_cast<std::size_t>(j)].is_number_integer() ? own[static_cast<std::size_t>(j)].get<std::int64_t>() : 0);
        counts = next;
      }
      if (!known) counts = Json::array({nullptr, nullptr, nullptr, nullptr});
      Json doc{{"id", id}, {"kind", "product"}, {"count", counts[0]}, {"cells", counts}, {"cell_type", nullptr}, {"signature", nullptr}, {"basis", nullptr}, {"bidegrees", Json::object()}};
      p.objects[id] = Json{{"class", "manifold"}, {"doc", doc}, {"name", name}, {"frame", nullptr}, {"arrays", Json::object()}, {"factors", ids}};
      return id;
    }
    std::shared_ptr<cl::Manifold> product;
    try {
      product = cl::product(factors);
    } catch (const std::exception& e) {
      throw std::invalid_argument(where + e.what());
    }
    know_manifold(p, product);
    return product->id();
  }
  const auto dot = spec.find('.');
  const std::string role = spec.substr(0, dot);
  const auto it = roles.find(role);
  if (it == roles.end()) throw std::invalid_argument(where + "its signature names the manifold '" + spec + "' of no object it reads or makes");
  const Json& o = p.objects.at(it->second);
  const std::string kind = o.at("class");
  if (dot == std::string::npos && kind == "manifold") return it->second;
  const std::string end = dot == std::string::npos ? std::string() : spec.substr(dot + 1);
  if (end == "on" && kind == "field") return o.at("doc").at("manifold").at("id");
  if (end == "on" && kind == "selection" && o.at("doc").value("manifold", Json()).is_string()) return o.at("doc").at("manifold");
  if (end.rfind("on.", 0) == 0 && kind == "field") {   // "role.on.N": the factor N of the product the field lies on
    const std::string on = o.at("doc").at("manifold").at("id");
    const std::size_t n = static_cast<std::size_t>(std::stoul(end.substr(3)));
    if (const auto planned = p.objects.find(on); planned != p.objects.end() && planned->second.contains("factors")) {   // a product of made manifolds this plan named
      const Json& ids = planned->second.at("factors");
      if (n >= ids.size()) throw std::invalid_argument(where + "its '" + role + "' does not lie on a product of more than " + std::to_string(n) + " factors (" + spec + ")");
      return ids[n].get<std::string>();
    }
    const auto g = p.given.find(on);
    const auto m = g == p.given.end() ? nullptr : std::dynamic_pointer_cast<cl::Manifold>(g->second);
    const auto factors = m && m->made_by() ? cl::factor(m) : std::vector<std::shared_ptr<cl::Manifold>>{};
    if (n >= factors.size()) throw std::invalid_argument(where + "its '" + role + "' does not lie on a product of more than " + std::to_string(n) + " factors (" + spec + ")");
    know_manifold(p, factors[n]);
    return factors[n]->id();
  }
  if ((end == "from" || end == "to") && kind == "operator") return o.at("doc").at(end);
  throw std::invalid_argument(where + "its signature names '" + spec + "', which is no manifold of its " + kind + " '" + role + "'");
}

// a cell key of a signature with its "{parameter}" replaced by the whole number stated
std::string key_with(const std::string& key, const Json& params, const std::string& where) {
  std::string out = key;
  for (std::size_t open = out.find('{'); open != std::string::npos; open = out.find('{')) {
    const std::size_t close = out.find('}', open);
    const std::string name = out.substr(open + 1, close - open - 1);
    if (!params.contains(name) || !params[name].is_number_integer()) throw std::invalid_argument(where + "its cells name the parameter '" + name + "', which is no whole number stated");
    out.replace(open, close - open + 1, std::to_string(params[name].get<int>()));
  }
  return out;
}

// a manifold's counts of cells of rank 0 to 3 as numbers (null: not recorded), a lattice's voxels as its rank 0
Json counts_of(const Json& manifold) {
  Json counts = Json::array();
  if (manifold.at("kind") == "lattice") {
    Json lattice = Json::array({product(manifold.at("shape")), nullptr, nullptr, nullptr});
    const Json& cells = manifold.value("cells", Json::array());
    for (std::size_t r = 1; r < 4 && r < cells.size(); ++r) lattice[r] = cells[r];
    return lattice;
  }
  const Json& cells = manifold.value("cells", Json::array());
  for (std::size_t r = 0; r < 4; ++r) counts.push_back(r < cells.size() && cells[r].is_number_integer() ? cells[r] : Json());
  if (counts[0].is_null() && manifold.contains("count")) counts[0] = manifold["count"];
  return counts;
}

// a parameter as stated, or its fallback; refused when absent with no fallback, or of another kind. A fallback "null" left unstated is null (the
// implementation's own rule); formulas are stated in their canonical text, so a formula written two ways is one parameter
Json stated(const nxr::operators::OperationParameter& d, const Json& params, const std::string& where) {
  Json v;
  if (params.contains(d.name) && !params[d.name].is_null()) v = params[d.name];   // null: not stated
  else if (d.fallback == "null") return Json();
  else if (!d.fallback.empty()) v = Json::parse(d.fallback);
  else throw std::invalid_argument(where + "the parameter `" + d.name + "` (" + d.meaning + ") is not stated");
  const auto all = [&](auto test) {
    if (!v.is_array()) return false;
    for (const auto& e : v)
      if (!test(e)) return false;
    return true;
  };
  const auto whole = [](const Json& e) { return e.is_number_integer() || (e.is_number() && std::floor(e.get<double>()) == e.get<double>()); };
  bool fits = false;
  std::string kind = d.kind;
  if (d.kind == "number") fits = v.is_number();
  else if (d.kind == "whole") fits = whole(v), kind = "a whole number";
  else if (d.kind == "flag") fits = v.is_boolean(), kind = "true or false";   // lane route-inputs: the refusal says what a flag is
  else if (d.kind == "text" || d.kind == "label") fits = v.is_string();
  else if (d.kind == "texts" || d.kind == "formulas") fits = all([](const Json& e) { return e.is_string(); });
  else if (d.kind == "numbers") fits = all([](const Json& e) { return e.is_number(); });
  else if (d.kind == "flags") fits = all([](const Json& e) { return e.is_boolean(); }), kind = "booleans";
  else if (d.kind == "frame") {
    fits = v.is_string() || (v.is_object() && v.contains("name") && v["name"].is_string());
    kind = "a coordinate system (its name, or {name, unit})";
  } else if (d.kind == "records") {
    fits = all([](const Json& e) {
      if (!e.is_object()) return false;
      for (const auto& [k, x] : e.items()) {
        bool ok = x.is_number() || x.is_boolean() || x.is_string() || (x.is_object() && std::all_of(x.begin(), x.end(), [](const Json& y) { return y.is_number(); })) ||
                  (x.is_array() && std::all_of(x.begin(), x.end(), [](const Json& y) { return y.is_number(); }));
        if (!ok) return false;
      }
      return true;
    });
    kind = "a list of records (objects of numbers, flags, texts, lists of numbers or numbers by name)";
  } else if (d.kind == "named") {
    fits = v.is_object();
    for (const auto& [k, e] : v.items()) fits = fits && e.is_number();
  } else if (d.kind == "intervals") {   // lane loop-wiring: a list of [lo, hi] pairs
    fits = !v.empty() && all([](const Json& e) { return e.is_array() && e.size() == 2 && e[0].is_number() && e[1].is_number(); });
    kind = "a list of [lo, hi] pairs of numbers";
  } else if (d.kind == "whole_or_text") {   // lane loop-wiring: a whole number or a word
    fits = whole(v) || v.is_string();
    kind = "a whole number or a word";
    if (fits && !v.is_string()) v = static_cast<std::int64_t>(v.get<double>());
  }
  if (!fits) throw std::invalid_argument(where + "the parameter `" + d.name + "` is " + kind + ", not " + v.dump());
  if (d.count > 0 && v.size() != static_cast<std::size_t>(d.count)) {
    static const char* words[] = {"no", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine"};
    const std::string many = d.count < 10 ? words[d.count] : std::to_string(d.count);
    const std::string of = d.kind == "flags" ? "booleans" : d.kind == "numbers" ? "numbers" : "texts";
    throw std::invalid_argument(where + "the parameter `" + d.name + "` (" + d.meaning + ") is " + many + " " + of + ", not " + v.dump());
  }
  if (d.kind == "whole") v = static_cast<std::int64_t>(v.get<double>());
  if (d.kind == "frame" && v.is_string()) v = v.get<std::string>().empty() ? Json() : Json{{"name", v}};
  if (d.kind == "formulas")
    for (auto& e : v) e = nxr::operators::Expression::parse(e.get<std::string>()).canonical();
  return v;
}

// A NAME OF A SIGNATURE with its substitutions: "{role}" the name of the object of that role, "{role.unit}" its unit (a field's; a manifold's frame's),
// "{parameter}" a text parameter's value. `empty` is told when a substitution is empty.
std::string named_by(const std::string& pattern, const Planned& p, const std::map<std::string, std::string>& roles, const Json& params, bool* empty = nullptr) {
  std::string out = pattern;
  for (std::size_t open = out.find('{'); open != std::string::npos; open = out.find('{', open)) {
    const std::size_t close = out.find('}', open);
    if (close == std::string::npos) break;
    const std::string key = out.substr(open + 1, close - open - 1), role = key.substr(0, key.find('.'));
    std::string value;
    if (const auto r = roles.find(role); r != roles.end()) {
      const Json& o = p.objects.at(r->second);
      if (key.find('.') == std::string::npos) value = o.value("name", r->second);
      else if (key.substr(key.find('.') + 1) == "unit" || key.substr(key.find('.') + 1) == "root_unit") {
        const Json& doc = o.at("doc");
        if (doc.contains("unit") && doc["unit"].is_string()) value = doc["unit"];
        else if (o.contains("frame") && o["frame"].is_object() && o["frame"].contains("unit") && o["frame"]["unit"].is_string()) value = o["frame"]["unit"];
        else if (o.contains("unit") && o["unit"].is_string()) value = o["unit"];
        // lane loop-wiring: "{role.root_unit}" the unit whose square the role's is ("V^2" gives "V"; a unit that is no square stays as it is)
        if (key.substr(key.find('.') + 1) == "root_unit" && value.size() > 2 && value.compare(value.size() - 2, 2, "^2") == 0) value.erase(value.size() - 2);
      }
    } else if (params.contains(key) && params[key].is_string()) {
      value = params[key];
    } else if (params.contains(key) && params[key].is_number_integer()) {   // a whole parameter's value
      value = std::to_string(params[key].get<std::int64_t>());
    }
    if (value.empty() && empty) *empty = true;
    out.replace(open, close - open + 1, value);
    open += value.size();
  }
  return out;
}

// A MADE FIELD'S UNIT: alternatives joined by '|', the first that holds. An alternative may end in "@parameter=value" (it holds only when the text parameter
// has that value; "@parameter": it is stated), and holds only when every substitution in it is non-empty ("{field.unit}^2" with no unit stated does not hold). No alternative holds: no unit.
std::string unit_by(const std::string& pattern, const Planned& p, const std::map<std::string, std::string>& roles, const Json& params) {
  for (std::size_t at = 0; at <= pattern.size();) {
    const std::size_t bar = std::min(pattern.find('|', at), pattern.size());
    std::string alternative = pattern.substr(at, bar - at);
    at = bar + 1;
    if (const auto condition = alternative.rfind('@'); condition != std::string::npos) {
      const std::string test = alternative.substr(condition + 1);
      alternative.erase(condition);
      const auto eq = test.find('=');
      if (eq == std::string::npos) {   // "@parameter": holds when the parameter is stated
        if (!params.contains(test) || params[test].is_null()) continue;
      } else if (!params.contains(test.substr(0, eq)) || params[test.substr(0, eq)] != Json(test.substr(eq + 1))) {
        continue;
      }
    }
    bool empty = false;
    const std::string unit = named_by(alternative, p, roles, params, &empty);
    if (!empty && !unit.empty()) return unit;
  }
  return std::string();
}

// AN IMPLEMENTATION RUN AS A STEP, planned from its signature and the attributes of what it reads: what it makes, by id, with their attributes
// a made labelling's names of its codes: the signature's, or the texts of a parameter ("@region_names"; none stated: no names)
Json labels_of(const nxr::operators::OperationObject& g, const Json& params) {
  if (g.labels.size() == 1 && !g.labels[0].empty() && g.labels[0][0] == '@') {
    const std::string name = g.labels[0].substr(1);
    return params.contains(name) && params[name].is_array() ? params[name] : Json::array();
  }
  return g.labels;
}

// lane route-inputs: THE NAMES OF A READ OBJECT (OperationObject::names): a given object's (a labelling's or a selection's names of its codes, a manifold's
// names of its cells: io's property "names"), or a made one's as its step planned them (null: given by its implementation, known when that step runs)
Json read_names(const Planned& p, const std::string& id) {
  if (const auto g = p.given.find(id); g != p.given.end()) {
    try {
      return g->second->property("names");
    } catch (const std::exception&) {
      return Json();   // a class with no names (an operator)
    }
  }
  return p.objects.at(id).value("names", Json());
}
// lane route-inputs: AN ATTRIBUTE OF A READ OBJECT ON REQUEST (OperationObject::attributes), from its row or its package's description (null: it states none)
//   name           its name
//   unit           a field's unit
//   vertex_blocks  the blocks of rows its package states for the manifold (a field's: the manifold it lies on): [{mesh, first, count}] (io::vertex_blocks_of)
Json read_attribute(const Planned& p, const std::string& id, const std::string& attribute, const std::string& where) {
  const Json& o = p.objects.at(id);
  if (attribute == "name") return o.value("name", Json());
  if (attribute == "unit") return o.value("doc", Json::object()).value("unit", Json()).is_string() && !o.at("doc").at("unit").get<std::string>().empty() ? o.at("doc").at("unit") : Json();
  if (attribute == "vertex_blocks") {
    const auto g = p.given.find(id);
    if (g == p.given.end()) return Json();   // a made object: no package states its blocks
    std::shared_ptr<cl::Manifold> on = std::dynamic_pointer_cast<cl::Manifold>(g->second);
    if (const auto f = std::dynamic_pointer_cast<cl::Field>(g->second)) on = std::get<std::shared_ptr<cl::Manifold>>(f->relation("manifold"));
    if (!on) return Json();
    const auto subject = on->holder();
    if (!subject) return Json();
    io::PackageRecord record;
    record.description = subject->package_description();
    Json blocks = Json::array();
    for (const auto& b : io::vertex_blocks_of(record, on->name())) blocks.push_back(Json{{"mesh", b.mesh}, {"first", b.first}, {"count", b.count}});
    return blocks.empty() ? Json() : blocks;
  }
  if (attribute == "intrinsic") {   // lane route-inputs-2: a surface's stated flag that it is an intrinsic triangulation (its edges named, not its faces')
    if (const auto g = p.given.find(id); g != p.given.end()) {
      try {
        return g->second->property("intrinsic");
      } catch (const std::exception&) {
        return Json();
      }
    }
    return o.value("doc", Json::object()).value("intrinsic", Json());
  }
  if (attribute == "manifold") {   // lane route-inputs-2: a field's manifold, its id and name (`<role>_manifold`, `<role>_manifold_name`)
    const Json on = o.value("doc", Json::object()).value("manifold", Json::object()).value("id", Json());
    if (!on.is_string() || !p.objects.count(on.get<std::string>())) return Json();
    return Json{{"manifold", on}, {"manifold_name", p.objects.at(on.get<std::string>()).value("name", std::string())}};
  }
  if (attribute == "transition") {   // lane route-inputs-2: A TRANSITION's attributes (an operator from one coordinate system to another): its kind, the
    // manifold it starts from (its id, when it names one), the coordinate systems it starts from and ends in (names) and the unit of the one it ends in
    const auto g = p.given.find(id);
    const auto op = g == p.given.end() ? nullptr : std::dynamic_pointer_cast<cl::Operator>(g->second);
    if (!op) return Json();
    const auto row_of = [](const cl::Related& r) { return std::holds_alternative<Json>(r) ? std::get<Json>(r) : Json(); };
    const Json from = row_of(op->relation("from_coordinate_system")), to = row_of(op->relation("to_coordinate_system"));
    const auto from_related = op->relation("from_manifold");
    const auto from_manifold = std::holds_alternative<std::shared_ptr<cl::Manifold>>(from_related) ? std::get<std::shared_ptr<cl::Manifold>>(from_related) : nullptr;
    const auto text = [](const Json& row, const char* key) { return row.is_object() && row.contains(key) && row[key].is_string() ? row[key].get<std::string>() : std::string(); };
    return Json{{"kind", op->row().value("kind", std::string())}, {"from_manifold", from_manifold ? from_manifold->id() : std::string()},
                {"from_frame", text(from, "name")}, {"to_frame", text(to, "name")}, {"to_frame_unit", text(to, "unit")}};
  }
  throw std::invalid_argument(where + "its signature asks the attribute '" + attribute + "' of a read object, which the route does not state (name, unit, vertex_blocks, intrinsic, manifold, transition)");
}

// lane route-inputs: a made labelling's or selection's names as planned: given by its implementation (`labels` {"&array"}: entry `labels_from`, known when
// the step runs), else its labels
void plan_names(Json& object, Json& entry, const nxr::operators::OperationObject& g) {
  if (g.labels.size() == 1 && !g.labels[0].empty() && g.labels[0][0] == '&') {
    entry["labels"] = Json::array();
    entry["labels_from"] = g.labels[0].substr(1);
    object["names"] = Json();
    object["names_at_run"] = true;
    return;
  }
  if (entry.contains("labels") && entry["labels"].is_array() && !entry["labels"].empty()) object["names"] = entry["labels"];
}

void plan_operation(Planned& p, const Step& s, std::size_t index) {
  namespace ops = nxr::operators;
  const std::string at = "step " + std::to_string(index) + " (" + s.operation + ")";
  const auto* d = ops::findOperation(s.operation);
  if (!d) throw std::invalid_argument(at + ": the operations library has no operation '" + s.operation + "'");
  const ops::OperationSignature* sig = dispatch::signature_named(s);   // its function, the one signature, or the one alone whose reads the step names
  if (!sig) {
    std::string functions;
    for (const auto& g : d->signatures) functions += (functions.empty() ? "" : ", ") + g.function;
    throw std::invalid_argument(at + ": " + (s.function.empty() ? std::string("name its implementation (function): none or several fit the objects it names") : "no implementation '" + s.function + "' runs as a step") +
                                "; the implementations of " + s.operation + " run as steps: " + (functions.empty() ? std::string("none yet") : functions));
  }
  const std::string where = "step " + std::to_string(index) + " (" + s.operation + " " + sig->function + "): ";
  const auto fail = [&](const std::string& why) { throw std::invalid_argument(where + why); };
  // THE PARAMETERS: each stated or its fallback, of its kind; none other
  Json params = Json::object();
  std::string names;
  for (const auto& q : sig->parameters) names += (names.empty() ? "" : ", ") + q.name;
  if (!s.params.is_object()) fail("its parameters are an object, not " + s.params.dump());
  for (const auto& [key, value] : s.params.items()) {
    bool declared = false;
    for (const auto& q : sig->parameters) declared = declared || q.name == key;
    if (!declared) fail("it takes no parameter '" + key + "' (its parameters: " + (names.empty() ? std::string("none") : names) + ")");
  }
  for (const auto& q : sig->parameters) params[q.name] = stated(q, s.params, where);
  // WHAT IT READS: each role an object of its class, given or made before it, on the manifold and cells its signature names; a LIST role's entries role_0,
  // role_1, ... (OperationObject::count), each checked as one object, the list's length stated as <role>_count
  const auto list_entry_of = [&](const std::string& key) -> const ops::OperationObject* {   // the list role a key role_k names
    for (const auto& r : sig->reads) {
      if (r.count.empty() || key.size() <= r.role.size() + 1 || key.compare(0, r.role.size() + 1, r.role + "_") != 0) continue;
      const std::string k = key.substr(r.role.size() + 1);
      if (!k.empty() && std::all_of(k.begin(), k.end(), [](char c) { return c >= '0' && c <= '9'; })) return &r;
    }
    return nullptr;
  };
  std::map<std::string, std::string> roles;
  for (const auto& [role, id] : s.inputs) {
    bool declared = list_entry_of(role) != nullptr;
    for (const auto& r : sig->reads) declared = declared || (r.role == role && r.count.empty());
    if (!declared) fail("it reads no '" + role + "'");
  }
  Json reads = Json::object(), arrays_read = Json::object(), optional_arrays = Json::array();
  Json names_at_run = Json::array();   // lane route-inputs: the reads whose names are known only when the step runs
  Json regions = Json::array();   // lane loop-wiring-2: the arrays read by region (OperationObject::regions)
  std::vector<std::pair<const ops::OperationObject*, std::string>> entries;   // every object it reads: (its role's declaration, its role or list entry)
  const auto derived = [](const nxr::operators::OperationObject& r) { return r.object == "manifold" && !r.on.empty(); };
  const auto take = [&](const ops::OperationObject& r, const std::string& key, const std::string& id) {
    if (!p.objects.count(id)) know_step_outputs(p);
    if (!p.objects.count(id)) fail("its '" + key + "' (" + id + ") is no object given to the composition or made before it");
    const std::string kind = p.objects.at(id).at("class");
    if (kind != r.object) fail("its '" + key + "' is a " + kind + ", not a " + (r.kind.empty() ? r.object : r.kind + " " + r.object));
    if (r.object == "manifold" && !r.kind.empty()) {   // lane route-inputs: a read manifold of a stated kind (OperationObject::kind)
      const Json k = p.objects.at(id).value("doc", Json::object()).value("kind", Json());
      if (k != Json(r.kind)) fail("its '" + key + "' is a " + (k.is_string() ? k.get<std::string>() : std::string("manifold of no kind")) + ", not a " + r.kind + " manifold");
    }
    roles[key] = id;
    reads[key] = id;
    entries.emplace_back(&r, key);
  };
  for (const auto& r : sig->reads) {
    if (derived(r)) continue;
    if (!r.count.empty()) {   // a list: role_0, role_1, ... with no gap
      std::size_t n = 0;
      for (; s.inputs.count(r.role + "_" + std::to_string(n)); ++n) take(r, r.role + "_" + std::to_string(n), s.inputs.at(r.role + "_" + std::to_string(n)));
      for (const auto& [role, id] : s.inputs)
        if (list_entry_of(role) == &r && !roles.count(role)) fail("its list '" + r.role + "' names " + role + " after a gap (its entries are " + r.role + "_0, " + r.role + "_1, ...)");
      if (n == 0 && !r.optional) fail("it reads a list of " + r.object + "s '" + r.role + "' (" + r.role + "_0, " + r.role + "_1, ...), not given");
      if (r.count != "*" && n > 0) {
        double want = 0;
        const auto e = ops::Expression::parse(r.count);
        std::vector<const double*> columns;
        std::map<std::string, double> numbers;
        for (const auto& v : e.variables()) {
          if (!params.contains(v) || !params[v].is_number()) fail("the length of its list '" + r.role + "' (" + r.count + ") reads '" + v + "', which is no number stated");
          numbers[v] = params[v].get<double>();
          columns.push_back(&numbers.at(v));
        }
        e.evaluate(columns, 1, &want);
        if (static_cast<double>(n) != want) fail("its list '" + r.role + "' holds " + std::to_string(n) + " objects; it reads " + r.count + " = " + std::to_string(static_cast<long long>(want)));
      }
      params[r.role + "_count"] = static_cast<std::int64_t>(n);
      continue;
    }
    const auto given = s.inputs.find(r.role);
    if (given == s.inputs.end()) {
      if (r.optional) continue;
      fail("it reads the " + r.object + " `" + r.role + "`, not given (it has no default)");
    }
    take(r, r.role, given->second);
  }
  // A DERIVED READ: a manifold the step is not given but reads through another object it reads (`on`: "role.on", "role.from", "role.to"), e.g. the manifold a field lies on
  for (const auto& r : sig->reads) {
    if (!derived(r)) continue;
    if (s.inputs.count(r.role)) fail("its '" + r.role + "' is the manifold " + r.on + ", not given");
    const std::string id = manifold_named(p, roles, r.on, where);
    roles[r.role] = id;
    reads[r.role] = id;
    entries.emplace_back(&r, r.role);
  }
  for (const auto& [declaration, key] : entries) {
    const ops::OperationObject& r = *declaration;
    const std::string id = roles.at(key);
    const Json& o = p.objects.at(id);
    const Json& doc = o.at("doc");
    if (r.object == "field") {
      if (!r.on.empty() && doc.at("manifold").at("id") != Json(manifold_named(p, roles, r.on, where)))
        fail("its '" + key + "' lies on " + doc.at("manifold").at("id").get<std::string>() + ", not on " + manifold_named(p, roles, r.on, where) + " (" + r.on + ")");
      if (!r.cell.empty() && ranks_of(doc) != ranks_of_key(key_with(r.cell, params, where), where))
        fail("its '" + key + "' lies on cells of rank " + ranks_of(doc).dump() + "; it reads the cells " + r.cell);
    } else if (r.object == "operator") {
      if (!doc.contains("from_cells") && (!r.cell.empty() || !r.to_cell.empty())) fail("its '" + key + "' is no matrix over cells (" + doc.value("form", std::string()) + ")");
      if (!r.on.empty()) {   // the manifold it acts from, when the signature names one
        const std::string from = manifold_named(p, roles, r.on, where);
        if (doc.at("from") != Json(from)) fail("its '" + key + "' acts from another manifold (" + doc.at("from").get<std::string>() + ") than " + r.on + " (" + from + ")");
      }
      if (!r.cell.empty() && doc.value("from_cells", Json()) != ranks_of_key(key_with(r.cell, params, where), where))
        fail("its '" + key + "' acts from cells of rank " + doc.value("from_cells", Json()).dump() + "; it reads one from the cells " + r.cell);
      if (!r.to_cell.empty() && doc.value("to_cells", Json()) != ranks_of_key(key_with(r.to_cell, params, where), where))
        fail("its '" + key + "' acts to cells of rank " + doc.value("to_cells", Json()).dump() + "; it reads one to the cells " + r.to_cell);
    }
    for (const auto& declared : r.arrays) {   // each array it reads, listed once by id (a field's values: the field's own id; "name?": read when the object holds it)
      const bool optional_array = !declared.empty() && declared.back() == '?';
      const std::string name = optional_array ? declared.substr(0, declared.size() - 1) : declared;
      std::string array_id;
      if (r.object == "field" && name == "values") {
        array_id = id;
      } else if (r.object == "field" && !p.given.count(id) && o.contains("parts")) {   // a part of the values of a field an earlier step makes and keeps as its parts
        bool offered = false, maybe = false;
        for (const auto& part : o.at("parts")) {
          const std::string text = part.get<std::string>();
          const bool optional_part = !text.empty() && text.back() == '?';
          if ((optional_part ? text.substr(0, text.size() - 1) : text) == name) offered = true, maybe = optional_part;
        }
        if (!offered) {
          if (optional_array) continue;
          fail("its '" + key + "' is not kept as a part '" + name + "' by the step that makes it");
        }
        array_id = id + "/" + name;
        if (maybe && optional_array) optional_arrays.push_back(key + "/" + name);   // given only when that step's implementation gives it: read when present
      } else if (r.object == "field") {   // a part of a field's values kept as their parts (a factored layout's draws, right draws, weights)
        const auto g = p.given.find(id);
        const auto field = g == p.given.end() ? nullptr : std::dynamic_pointer_cast<cl::Field>(g->second);
        std::shared_ptr<const cl::ArraySource> src;
        if (field)
          for (const auto& [part, source] : field->array("values")->parts())
            if (part == name) src = source;
        if (!src) {
          if (optional_array) continue;
          fail("its '" + key + "' is not held as its parts: it holds no part '" + name + "'");
        }
        array_id = id + "/" + name;
        list_array(p.w, array_id, src);
      } else if (r.object == "manifold" && name == "coordinates") {   // lane route-products-2: a line's points as an array (line_coordinates)
        std::string why;
        array_id = id + "/coordinates";
        if (const auto g = p.given.find(id); g != p.given.end()) {   // a given manifold: its points now
          const auto m = std::dynamic_pointer_cast<cl::Manifold>(g->second);
          const auto src = m ? dispatch::line_coordinates(*m, why) : nullptr;
          if (!src) {
            if (optional_array) continue;
            fail("its '" + key + "' (" + id + ") " + why + ": it offers no coordinates");
          }
          list_array(p.w, array_id, src);
        } else if (const std::string kind = doc.value("kind", std::string()); kind == "line" || kind == "points") {   // made earlier: its points when it is made
          p.w.arrays.push_back(Json{{"id", array_id}, {"dtype", "float64"}, {"shape", Json::array({doc.value("count", Json())})}});
        } else {
          if (optional_array) continue;
          fail("its '" + key + "' (" + id + ") is no line and no points: it offers no coordinates");
        }
      } else if (const auto g = p.given.find(id); g != p.given.end()) {
        const auto node = std::dynamic_pointer_cast<cl::Node>(g->second);
        const auto names = node ? node->array_names() : std::vector<std::string>();
        std::shared_ptr<const cl::ArraySource> src;
        if (std::find(names.begin(), names.end(), name) != names.end()) {
          src = node->array(name);
        } else if (node) {   // lane route-inputs: a stored made object answers arrays its row does not list (a stored derived surface's positions): asked of io by name (rows only)
          try {
            src = node->array(name);
          } catch (const std::exception&) {
          }
        }
        if (!src) {
          if (optional_array) continue;
          fail("its '" + key + "' holds no array '" + name + "'");
        }
        array_id = id + "/" + name;
        list_array(p.w, array_id, src);
      } else {
        const Json& arrays = r.object == "operator" ? doc.at("arrays") : o.at("arrays");
        if (!arrays.contains(name)) {
          if (optional_array) continue;
          fail("its '" + key + "' holds no array '" + name + "'");
        }
        array_id = arrays[name];
      }
      arrays_read[key + "/" + name] = array_id;
      if (std::find(r.regions.begin(), r.regions.end(), name) != r.regions.end()) regions.push_back(key + "/" + name);   // lane loop-wiring-2: read by region
    }
    // ITS ATTRIBUTES, stated to the implementation as parameters: counts of cells, a lattice's shape and spacing, a matrix's ends' counts
    const auto lattice = [&](const Json& manifold_id) {
      const Json& m = p.objects.at(manifold_id.get<std::string>());
      if (m.at("doc").at("kind") != "lattice") return;
      params[key + "_shape"] = m.at("doc").at("shape");
      params[key + "_spacing"] = m.at("spacing");
      params[key + "_voxel_to_mm"] = m.at("voxel_to_mm");
    };
    const auto frame_name = [&](const std::string& manifold_id) {   // the name of the coordinate system the manifold is in, when it states one
      const Json frame = p.objects.at(manifold_id).value("frame", Json());
      if (frame.is_object() && frame.contains("name") && frame["name"].is_string() && !frame["name"].get<std::string>().empty()) params[key + "_frame"] = frame["name"];
      // lane route-inputs: ITS FRAME'S UNIT (`<key>_frame_unit`), when the coordinate system states one: the unit its positions are in
      if (frame.is_object() && frame.contains("unit") && frame["unit"].is_string() && !frame["unit"].get<std::string>().empty()) params[key + "_frame_unit"] = frame["unit"];
    };
    if (r.object == "manifold") {
      params[key + "_cells"] = counts_of(doc);
      params[key + "_kind"] = doc.at("kind");   // its kind (points, line, surface, volume, lattice, product), and a line's spacing: what the cells of a closed form are made from
      if (const auto g = p.given.find(id); g != p.given.end() && doc.at("kind") == "line")
        if (const Json spacing = std::static_pointer_cast<cl::Manifold>(g->second)->property("spacing"); spacing.is_number()) params[key + "_spacing"] = spacing;
      if (const auto g = p.given.find(id); g != p.given.end() && doc.at("kind") == "line")   // lane route-products: a given line's origin, its first point's coordinate
        if (const Json origin = std::static_pointer_cast<cl::Manifold>(g->second)->property("origin"); origin.is_number()) params[key + "_origin"] = origin;
      lattice(Json(id));
      frame_name(id);
    } else if (r.object == "field") {
      params[key + "_cells"] = counts_of(doc.at("manifold"));
      params[key + "_channels"] = doc.at("channels");
      {   // lane loop-wiring: its manifold's factors' counts, spacings, origins and units
        const Json factors = factor_attributes(p, doc.at("manifold").at("id").get<std::string>());
        for (const char* a : {"cells", "spacing", "origin", "unit"}) params[key + "_factor_" + a] = factors.at(a);
      }
      lattice(doc.at("manifold").at("id"));
      frame_name(doc.at("manifold").at("id").get<std::string>());
      partition_attributes(p, id, key, params);   // lane loop-wiring-2: the partition it was made over, one draw a piece
    } else if (r.object == "selection") {   // a selection read: its type, its count of members and its manifold's counts of cells
      params[key + "_type"] = doc.value("type", Json());
      params[key + "_members"] = doc.value("count", Json());
      if (doc.value("manifold", Json()).is_string() && p.objects.count(doc["manifold"].get<std::string>()))
        params[key + "_cells"] = counts_of(p.objects.at(doc["manifold"].get<std::string>()).at("doc"));
      if (!r.on.empty() && doc.value("manifold", Json()) != Json(manifold_named(p, roles, r.on, where)))
        fail("its '" + key + "' selects on " + doc.value("manifold", Json()).dump() + ", not on " + r.on);
    } else {
      params[key + "_from_cells"] = counts_of(p.objects.at(doc.at("from").get<std::string>()).at("doc"));
      params[key + "_to_cells"] = counts_of(p.objects.at(doc.at("to").get<std::string>()).at("doc"));
      params[key + "_rows"] = doc.value("n_rows", Json());
      params[key + "_columns"] = doc.value("n_cols", Json());
    }
    // lane route-inputs: ITS NAMES (OperationObject::names), stated as the texts `<key>_names`; a made object's names its implementation gives are stated when the step runs
    if (r.names) {
      const Json names = read_names(p, id);
      if (names.is_null() && p.objects.at(id).value("names_at_run", false)) names_at_run.push_back(key);
      else if (!names.is_array() || names.empty()) fail("it reads the names of its '" + key + "', which states none");
      else params[key + "_names"] = names;
    }
    // lane route-inputs: ITS ATTRIBUTES ON REQUEST (OperationObject::attributes), each stated only when the object states it
    for (const auto& attribute : r.attributes) {
      const Json value = read_attribute(p, id, attribute, where);
      if (value.is_object()) {   // lane route-inputs-2: an attribute of several entries, each stated as `<key>_<entry>` (an empty text: not stated)
        for (const auto& [entry, v] : value.items())
          if (!(v.is_string() && v.get<std::string>().empty())) params[key + "_" + entry] = v;
      } else if (!value.is_null()) {
        params[key + "_" + attribute] = value;
      }
    }
  }
  // A STEP OVER THE PIECES OF A PARTITION (OperationSignature::pieces, Step::over): the read it cuts lies on the partition's line or on a product whose
  // slowest factor is that line; the pieces' widths and counts are stated to the implementation
  Json over;
  if (!sig->pieces.empty() || !s.over.empty()) {
    if (sig->pieces.empty()) fail("it does not run over pieces (its signature cuts no read), so it runs over no partition (`over` " + s.over + ")");
    if (s.over.empty()) fail("it runs over the pieces of a partition of a line: name the partition (`over`), a selection of pieces given to the composition");
    const auto o = p.objects.find(s.over);
    if (o == p.objects.end() || o->second.at("class") != "selection" || !o->second.contains("pieces"))
      fail("`over` (" + s.over + ") is no partition of a line into pieces given to the composition (classes::Selection::pieces)");
    const Json& pieces = o->second.at("pieces");
    if (!roles.count(sig->pieces) || p.objects.at(roles.at(sig->pieces)).at("class") != "field") fail("it cuts its '" + sig->pieces + "', which is no field it reads");
    // lane loop-wiring: the role named may be a per-piece read ("each"): no line is cut; the field must have been made over this partition
    bool cuts = true;
    for (const auto& r : sig->reads)
      if (r.role == sig->pieces && r.pieces == "each") cuts = false;
    if (cuts) {
      const std::string cut_on = p.objects.at(roles.at(sig->pieces)).at("doc").at("manifold").at("id");
      if (slowest_factor(p, cut_on) != pieces.at("line").get<std::string>())
        fail("its '" + sig->pieces + "' lies on " + cut_on + ", whose slowest axis is not the partition's line " + pieces.at("line").get<std::string>() +
             " (a field run over pieces lies on that line, or on a product whose last factor it is)");
    } else if (const std::string made_over = partition_of_field(p, roles.at(sig->pieces)); made_over != s.over) {
      fail("its per-piece '" + sig->pieces + "' (" + roles.at(sig->pieces) + ") was made " + (made_over.empty() ? std::string("over no partition into pieces") : "over the partition " + made_over) +
           ", not over " + s.over + " (a per-piece read is one draw a piece of the partition the step runs over)");
    }
    params["pieces_width"] = pieces.at("width");
    params["pieces_overlap"] = pieces.at("overlap");
    params["pieces_count"] = pieces.at("count");
    params["pieces_cells"] = pieces.at("cells");
    params["pieces_spacing"] = pieces.value("spacing", Json());
    params["pieces_origin"] = pieces.value("origin", Json());
    over = Json{{"partition", s.over}, {"role", sig->pieces}, {"line", pieces.at("line")}, {"width", pieces.at("width")}, {"overlap", pieces.at("overlap")},
                {"count", pieces.at("count")}, {"cells", pieces.at("cells")}, {"each", Json::array()}, {"cuts", cuts}};
    if (!sig->finish.empty()) over["finish"] = sig->finish;   // lane loop-wiring-2: run once on the summed arrays
    for (const auto& [declaration, key] : entries)
      if (declaration->pieces == "each") over["each"].push_back(key);
  }
  // the numbers a count of cells is a formula in: the whole and number parameters, each attribute's entries (surface_cells0, x_shape2, ...)
  // (a flag 1 or 0); a parameter not stated, or an attribute not recorded, is unknown: a count read from it is known only when the step runs
  std::map<std::string, double> numbers;
  std::set<std::string> unknown;
  const auto number = [&](const std::string& key, const Json& value) {
    if (value.is_number()) numbers[key] = value.get<double>();
    else if (value.is_boolean()) numbers[key] = value.get<bool>() ? 1 : 0;
    else if (value.is_null()) unknown.insert(key);
  };
  for (const auto& [key, value] : params.items()) {
    number(key, value);
    if (value.is_array()) {
      for (std::size_t k = 0; k < value.size(); ++k) number(key + std::to_string(k), value[k]);
      if (!params.contains(key + "_count")) numbers[key + "_count"] = static_cast<double>(value.size());   // a list parameter's length (members_count)
    }
  }
  // THE MEMORY PLAN of a step over pieces: the bytes one piece needs (the signature's formula), the bytes available (the step's, else its engine's), their
  // quotient the pieces of a batch; refused before anything runs when one piece does not fit. Unknown here (no statement yet): sized when the step runs.
  if (!over.is_null()) {
    if (sig->piece_bytes.empty()) fail("it runs over pieces but its signature states no bytes a piece needs (piece_bytes)");
    double bytes = 0;
    const auto e = ops::Expression::parse(sig->piece_bytes);
    std::vector<const double*> columns;
    for (const auto& v : e.variables()) {
      if (!numbers.count(v)) fail("the bytes a piece needs (" + sig->piece_bytes + ") read '" + v + "', which no parameter or attribute states");
      columns.push_back(&numbers.at(v));
    }
    e.evaluate(columns, 1, &bytes);
    if (!(bytes > 0)) fail("one piece would need " + std::to_string(bytes) + " bytes (" + sig->piece_bytes + ")");
    over["piece_bytes"] = static_cast<std::int64_t>(std::ceil(bytes));
    std::int64_t memory = s.memory;
    if (memory <= 0)
      for (const auto& engine : engines())
        if (engine.name == "C++" && engine.memory) memory = engine.memory();
    over["memory"] = memory > 0 ? Json(memory) : Json();
    over["batch"] = Json();
    if (memory > 0) {
      const std::int64_t batch = memory / over["piece_bytes"].get<std::int64_t>();
      if (batch < 1) fail("one piece needs " + std::to_string(over["piece_bytes"].get<std::int64_t>()) + " bytes; the device holds " + std::to_string(memory));
      over["batch"] = std::min(batch, over["count"].get<std::int64_t>());
    }
  }
  // WHAT IT MAKES, each class with its attributes, by the id the step gives it (or a new one)
  const auto made = dispatch::made_roles(*sig, s);   // every role it makes, a list's entries role_0, role_1, ...
  for (const auto& [role, id] : s.outputs) {
    bool declared = false;
    for (const auto& g : sig->gives) declared = declared || (g.role == role && g.count.empty());
    for (const auto& m : made) declared = declared || m.second == role;
    if (!declared) fail("it makes no '" + role + "'");
  }
  const std::string stem = s.name.empty() ? sig->function : s.name;
  Json makes = Json::array(), made_ids = Json::array();
  // lane route-products: THE MADE MANIFOLDS IO DERIVES from the attributes of what the step reads (a volume's slice, a product's factor): made here by io, known
  // whole before anything runs, with io's ids (a step that names another id for one is refused)
  std::map<std::string, std::shared_ptr<cl::Manifold>> derived_by_io;
  for (const auto& [declaration, role] : made)
    if (dispatch::io_derived(*declaration)) {
      derived_by_io = dispatch::io_derived_manifolds(*sig, reads, params, [&](const std::string& id) { return p.given.count(id) ? p.given.at(id) : nullptr; });
      break;
    }
  // lane route-products: A MADE OBJECT'S RECORD ENTRY "key=@role.attribute.key...": an attribute of an object of the step (read, or a manifold io derives), read when planned
  const auto record_attributes = [&](const ops::OperationObject& g) {
    Json out = Json::object();
    for (const auto& text : g.record) {
      const auto at = text.find("=@");
      if (at == std::string::npos) continue;
      const std::string key = text.substr(0, at), path = text.substr(at + 2);
      if (key.find('{') != std::string::npos || path.empty() || path.find('.') == std::string::npos) continue;   // "key=@parameter" and "key{a,b|text}=@" are the stated parameters (lane route-inputs), read when the step runs
      const auto dot = path.find('.');
      const std::string role = path.substr(0, dot);
      if (!roles.count(role) || !p.given.count(roles.at(role))) fail("its record's '" + key + "' reads an attribute of '" + role + "', which is no object known before it runs");
      Json value = p.given.at(roles.at(role))->property(path.substr(dot + 1, path.find('.', dot + 1) - dot - 1));
      for (std::size_t from = path.find('.', dot + 1); from != std::string::npos && !value.is_null(); from = path.find('.', from + 1)) {
        const std::string part = path.substr(from + 1, path.find('.', from + 1) - from - 1);
        value = value.is_object() && value.contains(part) ? value[part] : Json();
      }
      if (value.is_null()) fail("its record's '" + key + "' reads '" + path + "', which that object does not state");
      out[key] = value;
    }
    return out;
  };
  for (const auto& [declaration, role] : made) {
    const ops::OperationObject& g = *declaration;
    if (dispatch::io_derived(g)) {   // lane route-products: io's own object, its id io's
      const auto& m = derived_by_io.at(role);
      if (const auto named = s.outputs.find(role); named != s.outputs.end() && !named->second.empty() && named->second != m->id())
        fail("its '" + role + "' is io's manifold " + m->id() + " (derived from what it reads), not " + named->second);
      if (p.objects.count(m->id()) && !p.given.count(m->id())) fail("its '" + role + "' (" + m->id() + ") is already an object of the composition");
      know_manifold(p, m);
      roles[role] = m->id();
      makes.push_back(Json{{"role", role}, {"class", "manifold"}, {"id", m->id()}, {"name", m->name()}, {"record", Json::array()}, {"homology", ""}, {"kind", g.kind}, {"io", true}});
      made_ids.push_back(m->id());
      continue;
    }
    const auto named = s.outputs.find(role);
    const std::string id = named != s.outputs.end() && !named->second.empty() ? named->second : io::uuid7();
    if (p.objects.count(id)) fail("its '" + role + "' (" + id + ") is already an object of the composition");
    // a made list's entry k names the read list's entry k where its texts say "[]"
    const std::string entry_suffix = g.count.empty() ? std::string() : role.substr(g.role.size());
    const auto per_entry = [&](std::string text) {
      for (std::size_t at = text.find("[]"); at != std::string::npos; at = text.find("[]", at)) text.replace(at, 2, entry_suffix);
      return text;
    };
    const std::string name = !g.name.empty() ? named_by(per_entry(g.name), p, roles, params) : stem + " " + role;
    Json entry{{"role", role}, {"class", g.object}, {"id", id}, {"name", name}, {"record", g.record}, {"homology", g.homology}};
    if (!g.producer.empty()) entry["producer"] = g.producer;   // lane route-inputs-2: what a made transition's numbers mean (its producer record)
    if (g.object == "manifold") {
      Json cells = Json::array();
      for (const auto& formula_text : g.cells) {
        const std::string formula = per_entry(formula_text);
        if (!formula.empty() && formula[0] == '=') {   // lane loop-wiring: a count the implementation gives when the step runs
          cells.push_back(nullptr);
          continue;
        }
        double count = 0;
        bool known = true;
        try {
          const auto e = ops::Expression::parse(formula);
          std::vector<const double*> columns;
          for (const auto& v : e.variables()) {
            if (unknown.count(v)) known = false;
            else if (!numbers.count(v)) fail("the count of its " + role + "'s cells '" + formula + "' reads '" + v + "', which no parameter or attribute states");
            else columns.push_back(&numbers.at(v));
          }
          if (known) e.evaluate(columns, 1, &count);
        } catch (const std::invalid_argument& e) {
          if (std::string(e.what()).rfind(where, 0) == 0) throw;
          fail(e.what());
        }
        if (!known) {
          cells.push_back(nullptr);
          continue;
        }
        if (!(count >= 0) || std::floor(count) != count) fail("its " + role + " would have " + std::to_string(count) + " cells (" + formula + ")");
        cells.push_back(static_cast<std::int64_t>(count));
      }
      while (cells.size() < 4) cells.push_back(nullptr);
      Json frame;
      if (!g.frame.empty() && g.frame[0] == '@') {
        const Json& stated_frame = params.at(g.frame.substr(1));
        if (stated_frame.is_object()) frame = stated_frame;
        else if (stated_frame.is_string() && !stated_frame.get<std::string>().empty()) frame = Json{{"name", stated_frame}};
      } else if (!g.frame.empty() && g.frame[0] == '=') {
        frame = Json{{"name", g.frame.find(':') != std::string::npos ? named_by(g.frame.substr(1), p, roles, params) : g.frame.substr(1) + ":" + id}};
      } else if (const auto semi = g.frame.find(";unit=@"); semi != std::string::npos) {   // lane route-inputs: the frame of a manifold named ("positions.on") with its unit a stated parameter
        const Json f = p.objects.at(manifold_named(p, roles, g.frame.substr(0, semi), where)).value("frame", Json());
        const Json unit = params.value(g.frame.substr(semi + 7), Json());
        if (f.is_object() && f.contains("name")) {
          frame = f;
          if (unit.is_string() && !unit.get<std::string>().empty()) frame["unit"] = unit;
        }
      } else if (!g.frame.empty()) {
        const Json f = p.objects.at(roles.at(per_entry(g.frame))).value("frame", Json());   // lane route-inputs: a made list's entry k in the frame of the read list's entry k ("whites[]")
        if (f.is_object() && f.contains("name")) frame = f;
      }
      bool intrinsic = false;
      if (const auto eq = g.intrinsic.find('='); eq != std::string::npos) intrinsic = params.value(g.intrinsic.substr(0, eq), Json()) == Json(g.intrinsic.substr(eq + 1));
      else intrinsic = g.intrinsic == "true";
      Json arrays = Json::object(), sources = Json::object();
      for (const auto& declared_array : g.arrays) {
        const std::string a = per_entry(declared_array);
        const auto eq = a.find('=');
        if (eq == std::string::npos) {
          arrays[a] = id + "/" + a;
          sources[a] = Json{{"made", role + "/" + a}};
          p.w.arrays.push_back(Json{{"id", id + "/" + a}, {"dtype", nullptr}, {"shape", nullptr}, {"made_by", index}});
        } else {
          const std::string read = a.substr(eq + 1);
          if (!arrays_read.contains(read)) fail("its " + role + " holds the array '" + read + "', which it does not read");
          arrays[a.substr(0, eq)] = arrays_read[read];
          sources[a.substr(0, eq)] = Json{{"read", read}};
        }
      }
      Json doc{{"id", id}, {"kind", g.kind}, {"count", cells[0]}, {"cells", cells}, {"cell_type", nullptr}, {"signature", nullptr}, {"basis", nullptr}};
      entry.update(Json{{"kind", g.kind}, {"frame", frame}, {"intrinsic", intrinsic}, {"arrays", sources}});
      Json object{{"class", "manifold"}, {"name", name}, {"frame", frame}, {"arrays", arrays}};
      if (g.kind == "lattice") {   // its cells formulas are its shape along the three axes; its counts of edges, faces and cubes follow from them
        Json shape = Json::array();
        for (std::size_t a = 0; a < 3; ++a) {
          if (a >= g.cells.size() || !cells[a].is_number_integer()) fail("its lattice '" + role + "' states its shape along three axes, known when planned (" + std::to_string(g.cells.size()) + " formulas)");
          shape.push_back(cells[a]);
        }
        const std::int64_t i = shape[0], j = shape[1], k = shape[2];
        doc = Json{{"id", id}, {"kind", "lattice"}, {"shape", shape}, {"cells", Json::array({i * j * k, (i - 1) * j * k + i * (j - 1) * k + i * j * (k - 1),
                                                                                              (i - 1) * (j - 1) * k + (i - 1) * j * (k - 1) + i * (j - 1) * (k - 1), (i - 1) * (j - 1) * (k - 1)})},
                   {"cell_type", "cubical"}, {"signature", nullptr}, {"basis", nullptr}};
        entry["shape"] = shape;
        object["spacing"] = nullptr;   // its transform is the implementation's: known when the step runs
        object["voxel_to_mm"] = nullptr;
      }
      if (g.kind == "line") {   // lane loop-wiring: A MADE LINE, a closed form: its count (cells[0]), spacing and origin, each known now or given by the implementation
        const auto closed = [&](const std::string& formula, const char* what) -> Json {
          if (formula.empty()) fail("its line '" + role + "' states its " + what + " (a formula, or \"=array\": given when the step runs)");
          if (formula[0] == '=') return Json{{"array", formula.substr(1)}};
          const auto e = ops::Expression::parse(formula);
          std::vector<const double*> columns;
          for (const auto& v : e.variables()) {
            if (unknown.count(v)) return Json{{"unknown", formula}};
            if (!numbers.count(v)) fail("the " + std::string(what) + " of its line '" + role + "' (" + formula + ") reads '" + v + "', which no parameter or attribute states");
            columns.push_back(&numbers.at(v));
          }
          double value = 0;
          e.evaluate(columns, 1, &value);
          return Json(value);
        };
        if (g.cells.empty()) fail("its line '" + role + "' states its count (cells, a formula or \"=array\")");
        const Json count_formula = g.cells[0][0] == '=' ? Json{{"array", g.cells[0].substr(1)}} : cells[0];
        const Json spacing = closed(g.spacing, "spacing"), origin = closed(g.origin.empty() ? std::string("0") : g.origin, "origin");
        if (spacing.is_number() && !(spacing.get<double>() > 0)) fail("its line '" + role + "' would have the spacing " + spacing.dump() + " (" + g.spacing + ")");
        const std::string line_unit = g.unit.empty() ? std::string() : unit_by(g.unit, p, roles, params);
        doc["cells"] = Json::array({cells[0], cells[0].is_number_integer() ? Json(cells[0].get<std::int64_t>() - 1) : Json(), 0, 0});
        doc["spacing"] = spacing.is_number() ? spacing : Json();
        object["line"] = Json{{"count", cells[0]}, {"spacing", spacing.is_number() ? spacing : Json()}, {"origin", origin.is_number() ? origin : Json()}, {"unit", line_unit}};
        entry["line"] = Json{{"count", count_formula}, {"spacing", spacing}, {"origin", origin}, {"unit", line_unit}, {"dimension", g.dimension.empty() ? std::string("time") : g.dimension}};
        if (!line_unit.empty()) object["unit"] = line_unit;
      }
      object["doc"] = doc;
      p.objects[id] = std::move(object);
    } else if (g.object == "field") {
      const std::string on = manifold_named(p, roles, g.on, where);
      const Json& manifold = p.objects.at(on).at("doc");
      if (!over.is_null()) {   // A PIECE AXIS OR NONE: a summed output has none, a per-piece output has one
        const std::string line = over.at("line");
        if (g.pieces == "sum" && has_factor(p, on, line))
          fail("its summed '" + role + "' lies on " + on + ", which has the partition's line as a factor: a summed output has no piece axis");
        if (g.pieces == "cells") {
          const std::string slowest = slowest_factor(p, on);
          if (!p.objects.count(slowest) || p.objects.at(slowest).at("doc").value("kind", std::string()) != "line")
            fail("its per-piece '" + role + "' lies on " + on + ", whose slowest axis is no line: the pieces' own cells are kept along a line");
        }
        if (g.pieces == "each" && g.arrays.size() == 1 && g.arrays[0] == "values")
          fail("its per-piece '" + role + "' is one entry a piece: it is kept as its parts, whose first axis is the piece axis");
        if (g.pieces.empty()) fail("its '" + role + "' states neither per piece (cells, each) nor summed (sum): a step over pieces says which");
        if (g.pieces == "finish" && sig->finish.empty()) fail("its '" + role + "' is made by the finish, and its signature names none");   // lane loop-wiring-2
        if (g.pieces == "finish" && has_factor(p, on, line))
          fail("its '" + role + "' (made by the finish) lies on " + on + ", which has the partition's line as a factor: what the finish makes has no piece axis");
      }
      std::string key;
      if (!g.cell.empty() && g.cell[0] == '=') {   // the cells of a read field: "=labelling" is the ranks the field `labelling` lies on
        if (!roles.count(g.cell.substr(1)) || p.objects.at(roles.at(g.cell.substr(1))).at("class") != "field") fail("its " + role + " lies on the cells of '" + g.cell.substr(1) + "', which is no field it reads");
        key = key_of_ranks(ranks_of(p.objects.at(roles.at(g.cell.substr(1))).at("doc")));
      } else {
        key = key_with(g.cell, params, where);
      }
      const Json ranks = ranks_of_key(key, where);
      try {   // the count of its cells must be recorded; one an earlier step makes and leaves to the run is null here, and waits
        const Json& stated = manifold.contains("cells") && manifold["cells"].is_array() ? manifold["cells"] : Json::array();
        bool left_to_the_run = false;
        for (const auto& r : ranks)
          if (static_cast<std::size_t>(r.get<int>()) < stated.size() && stated[static_cast<std::size_t>(r.get<int>())].is_null() && !p.given.count(on)) left_to_the_run = true;   // only a manifold this plan makes can leave a count to the run
        if (!left_to_the_run) (void)cells_on_ranks(manifold, ranks);
      } catch (const std::invalid_argument& e) {
        fail(std::string("its ") + role + ": " + e.what());
      }
      // its value type: as declared, or "complex?role/array": complex when the step reads that array (a field of two draws, not Hermitian), real otherwise
      std::string value = g.value;
      if (const auto q = value.find('?'); q != std::string::npos) value = arrays_read.contains(value.substr(q + 1)) ? value.substr(0, q) : "scalar";
      const std::string value_type = value == "labelling" ? "integer" : value;
      std::int64_t channels = g.value == "vector3" ? 3 : 1;
      if (!g.channels.empty()) {   // its channels: a formula of the parameters and the reads' attributes
        const auto e = ops::Expression::parse(g.channels);
        std::vector<const double*> columns;
        for (const auto& v : e.variables()) {
          if (!numbers.count(v)) fail("the channels of its " + role + " (" + g.channels + ") read '" + v + "', which no parameter or attribute states");
          columns.push_back(&numbers.at(v));
        }
        double n = 0;
        e.evaluate(columns, 1, &n);
        if (!(n >= 1) || std::floor(n) != n) fail("its " + role + " would have " + std::to_string(n) + " channels (" + g.channels + ")");
        channels = static_cast<std::int64_t>(n);
      }
      Json doc = made_field_on(id, name, manifold, channels, value_type, ranks);
      doc["unit"] = g.unit.empty() ? std::string() : unit_by(g.unit, p, roles, params);
      doc["data_type"] = !g.dtype.empty() && g.dtype[0] == '@' ? params.at(g.dtype.substr(1)).get<std::string>()
                         : !g.dtype.empty()                    ? g.dtype
                         : value == "labelling"                ? "int32"
                         : value == "complex"                  ? "complex128"
                                                               : "float64";
      doc["made_by"] = index;
      entry.update(Json{{"on", on}, {"cell", key}, {"value", value}, {"labels", labels_of(g, params)}, {"arrays", g.arrays}, {"unit", doc["unit"]}, {"channels", channels}});
      if (const auto m = p.given.count(on) ? std::dynamic_pointer_cast<cl::Manifold>(p.given.at(on)) : nullptr; m && m->made_by()) {   // a product: the run makes it again from its factors
        Json factors = Json::array();
        for (const auto& f : cl::factor(m)) factors.push_back(f->id());
        entry["on_factors"] = factors;
      } else if (p.objects.at(on).contains("factors")) {   // a product of made manifolds: made when the step runs, from its factors
        entry["on_factors"] = p.objects.at(on).at("factors");
        entry["on_made"] = true;
      }
      if (const auto q = g.value.find('?'); q != std::string::npos) entry["complex_when"] = g.value.substr(q + 1);   // decided again when the step runs: an optional part may be absent
      p.objects[id] = Json{{"class", "field"}, {"doc", doc}, {"name", name}};
      if (!over.is_null() && g.pieces == "each") {   // lane loop-wiring: one draw a piece: it keeps the partition it was made over
        p.objects[id]["over"] = s.over;
        entry["partition"] = s.over;
      }
      if (!over.is_null() && g.pieces == "cells" && slowest_factor(p, on) != on) entry["fold"] = true;   // lane loop-wiring: the kept cells laid out as the product's
      plan_names(p.objects[id], entry, g);   // lane route-inputs
      if (!(g.arrays.size() == 1 && g.arrays[0] == "values")) {   // VALUES KEPT AS THEIR PARTS: a later step of the composition reads them by name ("name?": given when the implementation gives it)
        p.objects[id]["parts"] = g.arrays;
        for (const auto& part : g.arrays) {
          const std::string bare = !part.empty() && part.back() == '?' ? part.substr(0, part.size() - 1) : part;
          p.w.arrays.push_back(Json{{"id", id + "/" + bare}, {"dtype", nullptr}, {"shape", nullptr}, {"made_by", index}});
        }
      }
      p.w.fields.push_back(doc);
    } else if (g.object == "selection") {   // A MADE SELECTION of a manifold: `kind` indices (cells picked, of the rank `cell`) or spans (on a line; names: `labels`)
      if (g.kind != "indices" && g.kind != "spans") fail("its selection '" + role + "' is of kind indices or spans, not '" + g.kind + "'");
      const std::string on = manifold_named(p, roles, g.on, where);
      const std::string key = g.kind == "spans" ? std::string("0") : key_with(g.cell.empty() ? std::string("0") : g.cell, params, where);
      if (g.kind == "spans" && p.objects.at(on).at("doc").value("kind", std::string()) != "line") fail("its spans '" + role + "' lie on a line; " + on + " is none");
      for (const auto& a : g.arrays) p.w.arrays.push_back(Json{{"id", id + "/" + a}, {"dtype", nullptr}, {"shape", nullptr}, {"made_by", index}});
      entry.update(Json{{"on", on}, {"cell", key}, {"kind", g.kind}, {"labels", labels_of(g, params)}});
      p.objects[id] = Json{{"class", "selection"}, {"name", name},
                           {"doc", Json{{"id", id}, {"type", g.kind}, {"count", nullptr}, {"manifold", on}, {"cell", key}}}, {"arrays", Json{{"values", id + "/values"}}}};
      plan_names(p.objects[id], entry, g);   // lane route-inputs
    } else {
      const std::string from = manifold_named(p, roles, g.on, where), to = manifold_named(p, roles, g.to, where);
      const std::string from_key = key_with(g.cell, params, where), to_key = key_with(g.to_cell, params, where);
      const Json from_ranks = ranks_of_key(from_key, where), to_ranks = ranks_of_key(to_key, where);
      // a count of cells known only when the step runs (a parameter not stated) leaves the matrix's size to the run
      const auto count_on = [&](const std::string& manifold_id, const Json& ranks) {
        try {
          return Json(cells_on_ranks(p.objects.at(manifold_id).at("doc"), ranks));
        } catch (const std::invalid_argument& e) {
          if (std::find(made_ids.begin(), made_ids.end(), Json(manifold_id)) == made_ids.end()) fail(std::string("its ") + role + ": " + e.what());
          return Json();   // a manifold this step makes, its count known when it runs
        }
      };
      const Json cols = count_on(from, from_ranks), rows = count_on(to, to_ranks);
      const std::string form = g.layout == "dense" ? "dense" : g.layout == "function" ? g.form : g.layout == "transition" ? "" : "sparse";   // lane route-inputs-2: a transition has no form
      if (g.layout == "function" && !ops::findOperationOfForm(form)) fail("its " + role + " applies the form '" + form + "', which no operation of the library declares");
      Json doc{{"id", id}, {"name", name}, {"form", form}, {"from", from}, {"to", to}, {"linear", true}, {"n_rows", rows}, {"n_cols", cols}, {"from_cells", from_ranks},
               {"to_cells", to_ranks}, {"to_value_type", "scalar"}, {"arrays", Json::object()}};
      const std::string value_dtype = !g.dtype.empty() && g.dtype[0] == '@' ? params.at(g.dtype.substr(1)).get<std::string>() : "float64";
      for (const auto& a : g.arrays) {
        const Json shape = g.layout == "transition" && a == "values" ? Json::array({3, 4})   // lane route-inputs-2: one affine [3 x 4]
                           : a == "values" && rows.is_number() && cols.is_number() ? Json::array({rows, cols})
                           : a == "indptr" && rows.is_number()                   ? Json::array({rows.get<std::int64_t>() + 1})
                                                                                 : Json();
        const Json dtype = a == "values" || a == "data" ? Json(value_dtype) : Json("int64");
        doc["arrays"][a] = id + "/" + a;
        p.w.arrays.push_back(Json{{"id", id + "/" + a}, {"dtype", dtype}, {"shape", shape}, {"made_by", index}});
      }
      entry.update(Json{{"layout", g.layout}, {"from", from}, {"to", to}, {"from_cell", from_key}, {"to_cell", to_key}});
      if (g.layout == "function") entry["form"] = form;
      if (g.layout == "function") doc["params"] = record_attributes(g);   // lane route-products: a made function's parameters known when planned, for a later step that applies it
      p.objects[id] = Json{{"class", "operator"}, {"doc", doc}, {"name", name}};
    }
    if (!g.pieces.empty()) entry["pieces"] = g.pieces;
    if (const Json attributes = record_attributes(g); !attributes.empty()) entry["record_attributes"] = attributes;   // lane route-products
    roles[role] = id;
    makes.push_back(std::move(entry));
    made_ids.push_back(id);
  }
  p.operations.push_back(Json{{"step", index}, {"operation", s.operation}, {"function", sig->function}, {"engine", "C++"}, {"params", params}, {"reads", reads},
                              {"arrays", arrays_read}, {"gives", makes}});
  if (!optional_arrays.empty()) p.operations.back()["optional_arrays"] = optional_arrays;
  if (!names_at_run.empty()) p.operations.back()["names_at_run"] = names_at_run;   // lane route-inputs
  if (!regions.empty()) p.operations.back()["regions"] = regions;   // lane loop-wiring-2
  if (!over.is_null()) p.operations.back()["over"] = over;
  if (!sig->answer.empty()) {   // entries "key=array" are read from the arrays given; entries "key:=text" are texts of the step (a name's substitutions), stated here
    Json numbers = Json::array(), texts = Json::object();
    for (const auto& entry : sig->answer) {
      const auto text = entry.find(":=");
      if (text == std::string::npos) {
        numbers.push_back(entry);
        continue;
      }
      bool empty = false;
      const std::string value = named_by(entry.substr(text + 2), p, roles, params, &empty);
      if (!empty) texts[entry.substr(0, text)] = value;
    }
    p.operations.back()["answer"] = numbers;
    if (!texts.empty()) p.operations.back()["answer_text"] = texts;
  }
  p.order.push_back(Json{{"made", made_ids}});
}

// a step applying a matrix an earlier step makes (known by its attributes)
void write_made_matrix(Written& w, const Step& s, const Json& doc, const Json& to_doc, const std::string& output) {
  const std::string where = "operator '" + doc.at("id").get<std::string>() + "' (" + doc.at("form").get<std::string>() + "): ";
  Json inputs = Json::object();
  for (const auto& [role, id] : s.inputs) inputs[role] = id;
  for (const auto& [name, id] : doc.at("arrays").items()) {
    if (inputs.contains(name)) throw std::invalid_argument(where + "'" + name + "' is both its array and a field it reads");
    inputs[name] = id;
  }
  const std::string form = doc.at("form");
  const bool function = doc.contains("params");   // lane route-products: a made function operator (a declared form, its parameters planned), not a matrix
  w.operators.push_back(Json{{"id", doc.at("id")}, {"name", doc.at("name")}, {"form", form}, {"library", nxr::operators::findOperationOfForm(form)->id}, {"linear", true},
                             {"stored", false}, {"from", doc.at("from")}, {"to", doc.at("to")}, {"inputs", inputs}, {"params", function ? doc.at("params") : Json{{"over", "cells"}}},
                             {"output", output}, {"output_name", s.name}, {"cpu_only", form == "sparse"}});
  w.ops.push_back(nullptr);
  w.to_docs.push_back(to_doc);
  w.from_ids.push_back(doc.at("from"));
  w.op_docs.push_back(function ? Json()
                               : Json{{"n_rows", doc.at("n_rows")}, {"n_cols", doc.at("n_cols")}, {"from_cells", doc.at("from_cells")}, {"to_cells", doc.at("to_cells")},
                                      {"to_value_type", doc.at("to_value_type")}});
}

// an expression (L-P11) on a surface or points an earlier step makes: the formulas read x y z of its positions
void write_expression_on_made(Planned& p, const Step& s, const std::string& on, const std::string& output) {
  const Json& o = p.objects.at(on);
  const Json& m = o.at("doc");
  const std::string kind = m.at("kind");
  const std::string id = io::uuid7();
  const std::string where = "operator '" + id + "' (expression): ";
  if (kind != "surface" && kind != "points") throw std::invalid_argument(where + "on a manifold made in the composition it reads the positions of a surface or points, not of a " + kind);
  if (!o.at("arrays").contains("positions")) throw std::invalid_argument(where + "the manifold '" + on + "' holds no positions");
  Json inputs = Json::object();
  for (const auto& [role, ref] : s.inputs) inputs[role] = ref;
  if (inputs.contains("positions")) throw std::invalid_argument(where + "'positions' names the manifold's positions array: give the field '" + inputs["positions"].get<std::string>() + "' another role");
  inputs["positions"] = o.at("arrays").at("positions");
  Json params = s.params.is_object() ? s.params : Json::object();
  params["coordinates"] = Json{{"kind", "positions"}, {"names", Json::array({"x", "y", "z"})}, {"count", m.at("count")}, {"manifold", Json{{"kind", kind}, {"cells", m.at("cells")}}}};
  const auto* d = nxr::operators::findOperationOfForm("expression");
  p.w.operators.push_back(Json{{"id", id}, {"name", s.name.empty() ? std::string("expression") : s.name}, {"form", "expression"}, {"library", d->id}, {"linear", d->linear},
                               {"stored", false}, {"from", on}, {"to", on}, {"inputs", inputs}, {"params", params}, {"output", output}, {"output_name", s.name}, {"cpu_only", false}});
  p.w.ops.push_back(nullptr);
  p.w.to_docs.push_back(m);
  p.w.from_ids.push_back(on);
  p.w.op_docs.push_back(Json());
}

Planned plan(const Composition& c) {
  Planned p;
  for (const auto& f : c.fields) {
    if (!f) throw std::invalid_argument("a composition's input field is missing");
    know_field(p, f);
  }
  for (const auto& o : c.objects) {
    if (const auto m = std::dynamic_pointer_cast<cl::Manifold>(o)) know_manifold(p, m);
    else if (const auto f = std::dynamic_pointer_cast<cl::Field>(o)) know_field(p, f);
    else if (const auto op = std::dynamic_pointer_cast<cl::Operator>(o)) know_operator(p, op);
    else if (const auto sel = std::dynamic_pointer_cast<cl::Selection>(o)) know_selection(p, sel);
    else throw std::invalid_argument("a composition's object is missing, or is no manifold, field, operator or selection");
  }
  for (const auto& s : c.steps)
    if (s.op) know_operator(p, s.op);
  for (std::size_t i = 0; i < c.steps.size(); ++i) {
    const Step& s = c.steps[i];
    const int ways = (s.op ? 1 : 0) + (!s.operator_id.empty() ? 1 : 0) + (!s.form.empty() ? 1 : 0) + (!s.operation.empty() ? 1 : 0);
    if (ways != 1) throw std::invalid_argument("step " + std::to_string(i) + ": name one of an Operator (op, or operator_id), a form on a manifold (form, on) or an operation (operation)");
    if (!s.operation.empty()) {
      plan_operation(p, s, i);
      continue;
    }
    const std::string output = s.output.empty() ? io::uuid7() : s.output;
    if (s.op) {
      write_step(p.w, s, s.op, output);
    } else if (!s.operator_id.empty()) {
      const auto given = p.given.find(s.operator_id);
      const auto known = p.objects.find(s.operator_id);
      if (given != p.given.end() && std::dynamic_pointer_cast<cl::Operator>(given->second)) {
        write_step(p.w, s, std::dynamic_pointer_cast<cl::Operator>(given->second), output);
      } else if (known != p.objects.end() && known->second.at("class") == "operator") {
        const Json& doc = known->second.at("doc");
        write_made_matrix(p.w, s, doc, p.objects.at(doc.at("to").get<std::string>()).at("doc"), output);
      } else {
        throw std::invalid_argument("step " + std::to_string(i) + ": the operator '" + s.operator_id + "' is no Operator given to the composition or made before it");
      }
    } else {
      if (s.on.empty()) throw std::invalid_argument("step " + std::to_string(i) + ": the form '" + s.form + "' is applied on a manifold (on)");
      const auto given = p.given.find(s.on);
      const auto known = p.objects.find(s.on);
      if (given != p.given.end() && std::dynamic_pointer_cast<cl::Manifold>(given->second)) {
        const auto m = std::dynamic_pointer_cast<cl::Manifold>(given->second);
        write_step(p.w, s, cl::Operator::function(s.form, m, m, s.params, {}, s.name.empty() ? s.form : s.name, "0", "0"), output);
      } else if (known != p.objects.end() && known->second.at("class") == "manifold") {
        if (s.form != "expression")
          throw std::invalid_argument("step " + std::to_string(i) + ": the form '" + s.form + "' on a manifold made in the composition is not planned yet (an expression is)");
        write_expression_on_made(p, s, s.on, output);
      } else {
        throw std::invalid_argument("step " + std::to_string(i) + ": '" + s.on + "' is no manifold given to the composition or made before it");
      }
    }
    p.step_outputs.insert(output);
    p.order.push_back(Json{{"field", output}});
    p.fields_known = false;
  }
  // WHAT IS HELD: the fields and objects named, or the last step's
  std::vector<std::string> held = c.held;
  if (held.empty() && !p.order.empty()) {
    const Json& last = p.order.back();
    if (last.contains("field")) held.push_back(last["field"]);
    else for (const auto& id : last["made"]) held.push_back(id);
  }
  for (const auto& h : held) {
    p.held.push_back(h);
    if (p.step_outputs.count(h)) p.w.held.push_back(h);
    else if (!p.objects.count(h)) throw std::invalid_argument("the held '" + h + "' is no object of the composition");
  }
  return p;
}

// THE ANSWER OF check_fits for a planned composition: the given fields, then each step's made objects in order, each with its class
Json planned_objects(const Planned& p, const Json& fields) {
  std::map<std::string, Json> by_id;
  for (const auto& f : fields) by_id[f.at("id").get<std::string>()] = f;
  Json out = Json::array();
  for (auto f : p.given_fields) {
    f["class"] = "field";
    out.push_back(std::move(f));
  }
  for (const auto& entry : p.order) {
    if (entry.contains("field")) {
      Json f = by_id.at(entry["field"].get<std::string>());
      f["class"] = "field";
      out.push_back(std::move(f));
      continue;
    }
    for (const auto& id : entry["made"]) {
      const Json& o = p.objects.at(id.get<std::string>());
      Json doc = o.at("class") == "field" ? by_id.count(id.get<std::string>()) ? by_id.at(id.get<std::string>()) : o.at("doc") : o.at("doc");
      doc["class"] = o.at("class");
      doc["name"] = o.at("name");
      out.push_back(std::move(doc));
    }
  }
  return out;
}

// the chains of matrices over the cells the engine composes into one when they are made (describe's compose first: each output read only by the next, not held)
Json planned_chains(const Written& w) {
  std::map<std::string, int> readers;
  for (const auto& n : w.operators)
    for (const auto& [role, ref] : n.at("inputs").items())
      if (ref.is_string()) ++readers[ref.get<std::string>()];
  std::set<std::string> held, arrays;
  for (const auto& h : w.held) held.insert(h.get<std::string>());
  for (const auto& a : w.arrays) arrays.insert(a.at("id").get<std::string>());
  // the step reads one field, x (its other inputs are its own arrays)
  const auto reads_one = [&](const Json& n) {
    for (const auto& [role, ref] : n.at("inputs").items())
      if (role != "x" && !(ref.is_string() && arrays.count(ref.get<std::string>()))) return false;
    return n.at("inputs").contains("x");
  };
  const auto matrix = [](const Json& n) {
    const std::string f = n.at("form");
    return (f == "dense" || f == "sparse" || f == "low_rank") && n.at("params").value("over", std::string()) == "cells";
  };
  Json chains = Json::array();
  Json chain = Json::array();
  for (std::size_t i = 0; i < w.operators.size(); ++i) {
    const Json& b = w.operators[i];
    const bool joins = i > 0 && !chain.empty() && matrix(b) && matrix(w.operators[i - 1]) && reads_one(b) && b.at("inputs").at("x") == w.operators[i - 1].at("output") &&
                       readers[w.operators[i - 1].at("output").get<std::string>()] == 1 && !held.count(w.operators[i - 1].at("output").get<std::string>()) &&
                       !(b.at("form") == "sparse" && w.operators[i - 1].at("form") == "sparse");
    if (!joins) {
      if (chain.size() > 1) chains.push_back(Json{{"operator", nullptr}, {"of", chain}, {"rules", Json::array({"planned: one operator when the matrices are made"})}});
      chain = Json::array();
    }
    if (matrix(b)) chain.push_back(b.at("id"));
  }
  if (chain.size() > 1) chains.push_back(Json{{"operator", nullptr}, {"of", chain}, {"rules", Json::array({"planned: one operator when the matrices are made"})}});
  return chains;
}

// ── compose ──

Eigen::MatrixXcd matrix_of(const cl::ArraySource& src, bool& complex) {
  const auto shape = src.shape();
  if (shape.size() != 2) throw std::invalid_argument("a dense operator's values are [rows x columns]");
  const auto bytes = src.read();
  const std::string dt = src.dtype();
  auto map = [&](auto zero) {
    using T = decltype(zero);
    return Eigen::Map<const Eigen::Matrix<T, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>>(reinterpret_cast<const T*>(bytes.data()), shape[0], shape[1]);
  };
  complex = dt.rfind("complex", 0) == 0;
  if (dt == "complex128") return map(std::complex<double>{});
  if (dt == "complex64") return map(std::complex<float>{}).template cast<std::complex<double>>();
  if (dt == "float32") return map(float{}).template cast<std::complex<double>>();
  if (dt == "float64") return map(double{}).template cast<std::complex<double>>();
  throw std::invalid_argument("a dense operator's values are real or complex, not " + dt);
}

// a product as a memory source, row-major: real (float64) unless it is complex
std::shared_ptr<const cl::ArraySource> source_of(const Eigen::MatrixXcd& m, bool complex) {
  if (complex) {
    auto held = std::make_shared<std::vector<std::complex<double>>>(static_cast<std::size_t>(m.size()));
    Eigen::Map<Eigen::Matrix<std::complex<double>, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>>(held->data(), m.rows(), m.cols()) = m;
    return cl::memory_source(held, held->data(), "complex128", {m.rows(), m.cols()});
  }
  std::vector<double> v(static_cast<std::size_t>(m.size()));
  Eigen::Map<Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>>(v.data(), m.rows(), m.cols()) = m.real();
  return cl::memory_source(std::move(v), {m.rows(), m.cols()});
}

}  // namespace

namespace dispatch {
Json stated_parameters(const nxr::operators::OperationSignature& signature, const Json& params, const std::string& where) {
  Json out = Json::object();
  for (const auto& q : signature.parameters) out[q.name] = stated(q, params.is_object() ? params : Json::object(), where);
  return out;
}
}  // namespace dispatch

namespace {
std::vector<Engine>& engine_list() {
  static std::vector<Engine> list;
  return list;
}
std::mutex& engine_lock() {
  static std::mutex lock;
  return lock;
}
}  // namespace

void register_engine(Engine engine) {
  std::lock_guard<std::mutex> hold(engine_lock());
  for (const auto& e : engine_list())
    if (e.name == engine.name) throw std::invalid_argument("an engine named " + engine.name + " is registered already");
  engine_list().push_back(std::move(engine));
}

const std::vector<Engine>& engines() { return engine_list(); }

const Engine& engine_for(const Json& description) {
  std::lock_guard<std::mutex> hold(engine_lock());
  for (const auto& e : engine_list()) {
    bool every = true;
    for (const auto& op : description.at("operators")) every = every && e.runs(op.at("form").get<std::string>());
    if (every) return e;
  }
  std::string names;
  for (const auto& e : engine_list()) names += (names.empty() ? "" : " or ") + e.name;
  for (const auto& op : description.at("operators")) {
    bool someone = false;
    for (const auto& e : engine_list()) someone = someone || e.runs(op.at("form").get<std::string>());
    if (!someone)
      throw std::invalid_argument("operator '" + op.at("id").get<std::string>() + "' (" + op.at("form").get<std::string>() + "): not realised on the " + (names.empty() ? std::string("C++") : names) + " engine yet");
  }
  throw std::invalid_argument("no one engine runs every form of the description (" + names + ")");
}

bool gives_objects(const Composition& composition) {
  for (const auto& s : composition.steps)
    if (!s.operation.empty() || !s.operator_id.empty() || !s.form.empty() || !s.op) return true;
  return !composition.objects.empty();
}

Json check_fits(const Composition& composition) {
  if (gives_objects(composition)) {
    const Planned p = plan(composition);
    return planned_objects(p, check(p.w));
  }
  return check(write(composition));
}

std::shared_ptr<cl::Manifold> convolution_grid(const std::shared_ptr<cl::Manifold>& input, std::int64_t kernel, std::int64_t stride, std::int64_t pad, bool transpose,
                                               const std::string& name, const std::string& id) {
  if (!input || !cl::is_lattice_volume(*input)) throw std::invalid_argument("convolution_grid: the input is a volume");
  if (kernel < 1 || stride < 1 || pad < 0) throw std::invalid_argument("convolution_grid: the kernel and stride are at least 1 and the padding at least 0");
  const Json shape = input->property("shape"), transform = input->property("voxel_to_mm"), axes = input->property("axes");
  if (!shape.is_array() || !transform.is_array() || !axes.is_array()) throw std::invalid_argument("convolution_grid: '" + input->name() + "' states no shape, axes and voxel-to-mm transform");
  std::vector<std::int64_t> counts;
  for (const auto& n : shape) {
    counts.push_back(convolution_extent(n.get<std::int64_t>(), kernel, stride, pad, transpose));
    if (counts.back() < 1) throw std::invalid_argument("convolution_grid: the lattice " + shape_text(shape) + " is smaller than a kernel of " + std::to_string(kernel));
  }
  const auto placed = convolution_transform(transform, kernel, stride, pad, transpose);
  return cl::Manifold::volume(counts, std::vector<double>(placed.begin(), placed.end()), axes.get<std::vector<std::string>>(),
                              name.empty() ? input->name() + (transpose ? " upsampled" : " convolved") : name, input->property("coordinate_system"), id);
}

std::shared_ptr<cl::Operator> compose(const std::shared_ptr<cl::Operator>& outer, const std::shared_ptr<cl::Operator>& inner, const std::string& name, const std::string& id) {
  if (!outer || !inner) throw std::invalid_argument("compose: two operators");
  for (const auto* op : {outer.get(), inner.get()})
    if (op->property("linear") != Json(true))
      throw std::invalid_argument("'" + op->name() + "' (" + (op->form().empty() ? std::string("no declared form") : op->form()) +
                                  ") is not linear: only linear Operators compose");
  const auto from = end_of(*inner, "from"), meet = end_of(*inner, "to"), to = end_of(*outer, "to");
  if (end_of(*outer, "from")->id() != meet->id())
    throw std::invalid_argument("'" + outer->name() + "' acts from '" + end_of(*outer, "from")->name() + "', not from '" + meet->name() + "' where '" + inner->name() + "' arrives");
  const std::string over_outer = over_of(*outer), over_inner = over_of(*inner);
  const std::string made_name = name.empty() ? outer->name() + " after " + inner->name() : name;
  const std::string from_cell = inner->row().value("from_cell", std::string("0")), to_cell = outer->row().value("to_cell", std::string("0"));
  if (over_outer == "channels" && over_inner == "channels") {   // two products of the channels at every cell: one matrix
    bool c1 = false, c2 = false;
    const Eigen::MatrixXcd a = matrix_of(*outer->array("values"), c1), b = matrix_of(*inner->array("values"), c2);
    if (a.cols() != b.rows())
      throw std::invalid_argument("'" + outer->name() + "' takes " + std::to_string(a.cols()) + " channels, '" + inner->name() + "' makes " + std::to_string(b.rows()));
    return cl::Operator::function("dense", from, to, Json{{"over", "channels"}}, {{"values", source_of(a * b, c1 || c2)}}, made_name, from_cell, to_cell, id);
  }
  if (over_outer == "cells" && over_inner == "cells") {   // two matrices between manifolds, realised by the C++ engine
    std::string value_type = outer->row().value("to_value_type", std::string("scalar"));
    if (outer->form() == "low_rank") value_type = outer->property("params").value("value_type", std::string("scalar"));
    if (value_type == "complex" || value_type == "any") value_type = "scalar";
    const bool sparse_outer = outer->form() == "sparse", sparse_inner = inner->form() == "sparse";
    if (sparse_outer && sparse_inner) {
      const auto L = linear(*outer), K = linear(*inner);
      const nxr::operators::Sparse p = (*L.form().sparseMatrix()) * (*K.form().sparseMatrix());
      Eigen::SparseMatrix<double, Eigen::RowMajor> r = p;
      r.makeCompressed();
      std::vector<double> data(r.valuePtr(), r.valuePtr() + r.nonZeros());
      std::vector<std::int64_t> indices(r.innerIndexPtr(), r.innerIndexPtr() + r.nonZeros()), indptr(r.outerIndexPtr(), r.outerIndexPtr() + r.rows() + 1);
      const auto nnz = static_cast<std::int64_t>(data.size()), rows = static_cast<std::int64_t>(r.rows());
      return cl::Operator::csr(from, to, cl::memory_source(std::move(data), {nnz}), cl::memory_source(std::move(indices), {nnz}),
                               cl::memory_source(std::move(indptr), {rows + 1}), made_name, from_cell, to_cell, value_type, id);
    }
    // each matrix as it is held: a sparse one stays sparse (its product with a dense block is taken as sparse), a low-rank one as its pair
    bool complex = false;
    const auto dense_of = [&](const cl::Operator& o) -> Eigen::MatrixXcd {
      bool c = false;
      Eigen::MatrixXcd m = matrix_of(*o.array("values"), c);
      complex = complex || c;
      return m;
    };
    const auto pair_of = [&](const cl::Operator& o) -> std::pair<Eigen::MatrixXcd, Eigen::MatrixXcd> {
      bool c1 = false, c2 = false;
      std::pair<Eigen::MatrixXcd, Eigen::MatrixXcd> p{matrix_of(*o.array("left"), c1), matrix_of(*o.array("right"), c2)};
      complex = complex || c1 || c2;
      return p;
    };
    // the matrix `o` times a dense block (sparse: a sparse product; low rank: left (right block))
    const auto times = [&](const cl::Operator& o, const Eigen::MatrixXcd& block) -> Eigen::MatrixXcd {
      if (o.form() == "sparse") return linear(o).form().sparseMatrix()->cast<std::complex<double>>() * block;
      if (o.form() == "low_rank") {
        const auto [left, right] = pair_of(o);
        return left * (right * block);
      }
      return dense_of(o) * block;
    };
    const auto low_rank = [&](const Eigen::MatrixXcd& left, const Eigen::MatrixXcd& right) {
      return cl::Operator::function("low_rank", from, to, Json{{"value_type", value_type}}, {{"left", source_of(left, complex)}, {"right", source_of(right, complex)}}, made_name,
                                    from_cell, to_cell, id);
    };
    if (inner->form() == "low_rank") {   // outer (left right) = (outer left) right: the rank stays
      const auto [left, right] = pair_of(*inner);
      return low_rank(times(*outer, left), right);
    }
    if (outer->form() == "low_rank") {   // (left right) inner = left (right inner): the product of right with inner, as inner^T right^T
      const auto [left, right] = pair_of(*outer);
      const Eigen::MatrixXcd right_inner = sparse_inner ? Eigen::MatrixXcd((linear(*inner).form().sparseMatrix()->cast<std::complex<double>>().transpose() * right.transpose()).transpose())
                                                        : Eigen::MatrixXcd(right * dense_of(*inner));
      return low_rank(left, right_inner);
    }
    // two matrices, at most one sparse: [m x k] after [k x n]. THE SMALLEST SIZE: the product [m x n], or the two kept apart when they hold fewer numbers
    // (k (m + n) < m n: a map through fewer coordinates than either end has, an analysis then a synthesis)
    const Eigen::MatrixXcd inner_dense = sparse_inner ? Eigen::MatrixXcd(linear(*inner).form().sparseMatrix()->cast<std::complex<double>>()) : dense_of(*inner);
    const std::int64_t m = outer->row().value("n_rows", std::int64_t{0}), k = inner_dense.rows(), n = inner_dense.cols();
    if (!sparse_outer && k * (m + n) < m * n) return low_rank(dense_of(*outer), inner_dense);
    return cl::Operator::made(from, to, source_of(times(*outer, inner_dense), complex), made_name, from_cell, to_cell, value_type, id);
  }
  throw std::invalid_argument("no declared form for the composition of '" + outer->name() + "' (" + outer->form() + ") after '" + inner->name() + "' (" +
                              inner->form() + ") yet");
}

Description describe(const Composition& composition) {
  if (gives_objects(composition)) {   // STEPS THAT GIVE OBJECTS OF ANY CLASS: the plan, every object's attributes; the chains to compose when their matrices are made
    const Planned p = plan(composition);
    const Json fields = check(p.w);
    Json operators = Json::array(), objects = Json::array();
    for (auto n : p.w.operators) {
      n.erase("output_name");
      operators.push_back(std::move(n));
    }
    for (const auto& [id, o] : p.objects) {
      if (o.at("class") == "field") continue;
      Json doc = o.at("doc");
      doc["class"] = o.at("class");
      doc["name"] = o.at("name");
      if (!p.given.count(id)) doc["made"] = true;
      objects.push_back(std::move(doc));
    }
    const Json& held = p.held;
    Description d;
    d.document = Json{{"kind", "description"}, {"version", 1}, {"arrays", p.w.arrays}, {"objects", objects}, {"operations", p.operations}, {"fields", fields},
                      {"operators", operators}, {"composed", planned_chains(p.w)}, {"held", held}, {"bytes", bytes_of(p.w, fields)}};
    d.arrays = p.w.sources;
    return d;
  }
  // COMPOSE FIRST: consecutive dense steps over one axis, the first's output read only by the second and not held, their matrices in memory
  Composition c = composition;
  Json composed = Json::array();
  for (auto& s : c.steps)
    if (s.output.empty()) s.output = io::uuid7();
  if (c.held.empty() && !c.steps.empty()) c.held.push_back(c.steps.back().output);
  auto readers = [&](const std::string& field) {
    int n = 0;
    for (const auto& s : c.steps)
      for (const auto& [role, ref] : s.inputs) n += ref == field;
    return n;
  };
  auto held = [&](const std::string& field) { return std::find(c.held.begin(), c.held.end(), field) != c.held.end(); };
  for (std::size_t i = 0; i + 1 < c.steps.size();) {
    Step& a = c.steps[i];
    const Step& b = c.steps[i + 1];
    // two matrices: dense ones over one axis, or over the cells a dense, a sparse or a low-rank one (two sparse ones are applied in turn: their product may fill in)
    const auto matrix = [](const Step& st) {
      if (!st.op || st.op->property("linear") != Json(true)) return false;
      const std::string f = st.op->form();
      if (f != "dense" && f != "sparse" && f != "low_rank") return false;
      for (const auto& name : st.op->array_names())
        if (!st.op->array(name)->in_memory()) return false;
      return f == "dense" || over_of(*st.op) == "cells";
    };
    const bool pair = matrix(a) && matrix(b) && over_of(*a.op) == over_of(*b.op) && !(a.op->form() == "sparse" && b.op->form() == "sparse");
    const auto x = b.inputs.find("x");
    if (pair && b.inputs.size() == 1 && x != b.inputs.end() && x->second == a.output && readers(a.output) == 1 && !held(a.output)) {
      const auto one = compose(b.op, a.op);
      const std::string rule = one->form() == "low_rank" ? "low rank (fewer numbers than the product)" : a.op->form() == "dense" && b.op->form() == "dense" ? "dense product" : "product";
      composed.push_back(Json{{"operator", one->id()}, {"of", Json::array({a.op->id(), b.op->id()})}, {"rules", Json::array({rule})}});
      a = Step{one, a.inputs, b.output, b.name};
      c.steps.erase(c.steps.begin() + static_cast<std::ptrdiff_t>(i) + 1);
      continue;   // the composed one may compose with the next
    }
    ++i;
  }
  const Written w = write(c);
  const Json fields = check(w);
  Json operators = Json::array();
  for (auto n : w.operators) {
    n.erase("output_name");
    operators.push_back(std::move(n));
  }
  Description d;
  d.document = Json{{"kind", "description"}, {"version", 1}, {"arrays", w.arrays}, {"fields", fields}, {"operators", operators}, {"composed", composed},
                    {"held", w.held}, {"bytes", bytes_of(w, fields)}};
  d.arrays = w.sources;
  return d;
}

}  // namespace nxr::session
