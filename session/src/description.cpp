// THE DESCRIPTION (nxr/session/describe.h): a composition of Operators applied to Fields, checked on attributes, composed first and written as the document
// an engine runs; and the composition of two linear Operators into one.
#include <algorithm>
#include <array>
#include <cmath>
#include <complex>
#include <cstring>
#include <functional>
#include <map>
#include <set>
#include <stdexcept>
#include <string>
#include <vector>

#include <Eigen/Dense>
#include <Eigen/Sparse>

#include "nxr/core/operation.h"
#include "nxr/linear_algebra/expression.h"
#include "nxr/io/uuid.h"
#include "nxr/linear_algebra/linear_operator.h"
#include "nxr/geometry/surface_barrier.h"
#include "nxr/session/describe.h"
#include "nxr/session/objects.h"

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
  if (m.at("kind") == "lattice") {
    if (rank != 0) throw std::invalid_argument("a lattice's cells are its voxels (rank 0), not cells of rank " + std::to_string(rank));
    return product(m.at("shape"));
  }
  if (rank == 0) return m.at("count").get<std::int64_t>();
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
  if (cl::is_lattice_volume(m)) return Json{{"id", m.id()}, {"kind", "lattice"}, {"shape", m.property("shape")}, {"cell_type", m.property("cell_type")}, {"signature", m.property("signature")}, {"basis", m.property("basis")}};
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
  if (layout == "dense" || layout == "csr" || layout == "csc") return "cells";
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
  std::vector<std::shared_ptr<cl::Operator>> ops;
  std::vector<Json> to_docs;
  std::vector<std::string> from_ids;
};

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
    const cl::Operator& op = *s.op;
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
    const std::string output = s.output.empty() ? io::uuid7() : s.output;
    last = output;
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
    w.ops.push_back(s.op);
    w.to_docs.push_back(manifold_doc(*to));
    w.from_ids.push_back(from->id());
  }
  for (const auto& h : c.held) w.held.push_back(h);
  if (w.held.empty() && !last.empty()) w.held.push_back(last);
  return w;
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
    } else if (form == "dense" || form == "sparse") {   // over the cells, from one manifold to another (rows and columns from the operator's row)
      const cl::Operator& op = *w.ops[i];
      const std::int64_t rows = op.row().value("n_rows", std::int64_t{0}), cols = op.row().value("n_cols", std::int64_t{0});
      // its two ends' cells (d0: vertices to edges; d1: edges to faces; a stored basis: a line of modes to the stacked cells 0+1+2): the field must lie on its from
      // cells; the result lies on its to cells
      const Json from_ranks = ranks_in(op.property("from_cells"), "operator '" + op.name() + "'"), to_ranks = ranks_in(op.property("to_cells"), "operator '" + op.name() + "'");
      if (from_ranks != ranks_of(main)) fail("it reads values on cells of rank " + from_ranks.dump() + "; the field lies on cells of rank " + ranks_of(main).dump());
      if (cols != cells_of(main)) fail("its " + std::to_string(cols) + " columns are not the field's " + std::to_string(cells_of(main)) + " cells");
      const std::int64_t to_cells = cells_on_ranks(to, to_ranks);
      if (to_cells == 0 || rows % to_cells != 0) fail("its " + std::to_string(rows) + " rows are not a whole count a cell of its to manifold (" + std::to_string(to_cells) + " cells of rank " + to_ranks.dump() + ")");
      result = made_field_on(output, n.at("output_name"), to, main["channels"].get<std::int64_t>() * (rows / to_cells), op.row().value("to_value_type", std::string("scalar")), to_ranks);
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
  for (const auto& f : fields) size[f.at("id").get<std::string>()] = size_of(f) * bytes_per_value(f.at("data_type").get<std::string>());   // bytes
  for (const auto& n : w.operators) made_here[n.at("output").get<std::string>()] = true;
  std::int64_t arrays = 0, inputs = 0, held = 0;
  for (const auto& a : w.arrays) arrays += bytes_per_value(a.at("dtype").get<std::string>()) * product(a.at("shape"));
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

Json check_fits(const Composition& composition) { return check(write(composition)); }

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
    const auto L = linear(*outer), K = linear(*inner);
    std::string value_type = outer->row().value("to_value_type", std::string("scalar"));
    if (value_type == "complex") value_type = "scalar";
    if (L.form().sparseMatrix() && K.form().sparseMatrix()) {
      const nxr::operators::Sparse p = (*L.form().sparseMatrix()) * (*K.form().sparseMatrix());
      Eigen::SparseMatrix<double, Eigen::RowMajor> r = p;
      r.makeCompressed();
      std::vector<double> data(r.valuePtr(), r.valuePtr() + r.nonZeros());
      std::vector<std::int64_t> indices(r.innerIndexPtr(), r.innerIndexPtr() + r.nonZeros()), indptr(r.outerIndexPtr(), r.outerIndexPtr() + r.rows() + 1);
      const auto nnz = static_cast<std::int64_t>(data.size()), rows = static_cast<std::int64_t>(r.rows());
      return cl::Operator::csr(from, to, cl::memory_source(std::move(data), {nnz}), cl::memory_source(std::move(indices), {nnz}),
                               cl::memory_source(std::move(indptr), {rows + 1}), made_name, from_cell, to_cell, value_type, id);
    }
    auto dense = [](const nxr::operators::LinearOperator& o, bool& complex) -> Eigen::MatrixXcd {
      complex = false;
      if (const auto* m = o.form().realMatrix()) return m->cast<std::complex<double>>();
      if (const auto* m = o.form().complexMatrix()) { complex = true; return *m; }
      if (const auto* m = o.form().sparseMatrix()) return Eigen::MatrixXd(*m).cast<std::complex<double>>();
      throw std::invalid_argument("compose: the C++ engine holds no matrix for the form " + o.form().name());
    };
    bool c1 = false, c2 = false;
    const Eigen::MatrixXcd a = dense(L, c1), b = dense(K, c2);
    return cl::Operator::made(from, to, source_of(a * b, c1 || c2), made_name, from_cell, to_cell, value_type, id);
  }
  throw std::invalid_argument("no declared form for the composition of '" + outer->name() + "' (" + outer->form() + ") after '" + inner->name() + "' (" +
                              inner->form() + ") yet");
}

Description describe(const Composition& composition) {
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
    const bool dense_pair = a.op && b.op && a.op->form() == "dense" && b.op->form() == "dense";
    const bool in_memory = dense_pair && a.op->array("values")->in_memory() && b.op->array("values")->in_memory();
    const auto x = b.inputs.find("x");
    if (in_memory && over_of(*a.op) == over_of(*b.op) && b.inputs.size() == 1 && x != b.inputs.end() && x->second == a.output && readers(a.output) == 1 &&
        !held(a.output)) {
      const auto one = compose(b.op, a.op);
      composed.push_back(Json{{"operator", one->id()}, {"of", Json::array({a.op->id(), b.op->id()})}, {"rules", Json::array({"dense product"})}});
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
