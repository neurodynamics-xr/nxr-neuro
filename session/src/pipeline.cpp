// nxr::session — a pipeline run by the session: see nxr/session/pipeline.h.
#include "nxr/session/pipeline.h"

#include <algorithm>
#include <filesystem>
#include <cctype>
#include <functional>
#include <mutex>
#include <set>
#include <stdexcept>

#include <cmath>
#include <cstring>

#include "makes.h"
#include "dispatch.h"
#include "nxr/session/stored_composition.h"
#include "nxr/session/session.h"
#include "operation_callables.h"
#include "nxr/geometry/surface_arrays.h"
#include "nxr/pipelines/input.h"
#include "nxr/pipelines/registry.h"
#include "nxr/spectral_geometry/dirac.h"
#include "nxr/io/classes/made_objects.h"
#include "nxr/io/classes/object_file.h"
#include "nxr/io/identity.h"
#include "nxr/io/object_store.h"
#include "nxr/io/task/commands.h"
#include "nxr/io/uuid.h"
#include "nxr/pipelines/definition.h"

namespace nxr::session {

namespace cl = io::classes;
namespace ex = pipelines::expression;
using io::Json;
using PortObjects = std::map<std::string, std::shared_ptr<cl::Instance>>;

namespace {

// A NODE THE SESSION REALISES: the operation (library row) it is, and how the session makes its outputs from its inputs (by port), its parameters and
// the ids its outputs are made under (by output port)
struct Realisation {
  std::string library_id;
  std::function<PortObjects(const PortObjects& in, const Json& with, const std::map<std::string, std::string>& ids)> run;
  // a node whose outputs are its make's roles in order, named by the use's `out` list (positional): (inputs, parameters, [out name, id] in order) -> objects by out name
  std::function<PortObjects(const PortObjects& in, const Json& with, const std::vector<std::pair<std::string, std::string>>& outs)> run_ordered;
};

template <class T>
std::shared_ptr<T> as(const PortObjects& in, const std::string& port, bool required = true) {
  const auto it = in.find(port);
  if (it == in.end() || !it->second) {
    if (required) throw std::invalid_argument("the port '" + port + "' is not given");
    return nullptr;
  }
  auto p = std::dynamic_pointer_cast<T>(it->second);
  if (!p) throw std::invalid_argument("the port '" + port + "' is given an object of another class");
  return p;
}

// a diagonal [n x n] as a CSR operator on the cells of rank `cell` of `on`
std::shared_ptr<cl::Operator> diagonal(const std::shared_ptr<cl::Manifold>& on, const Eigen::VectorXd& d, const std::string& name, const char* cell, const std::string& id) {
  const auto n = static_cast<std::int64_t>(d.size());
  std::vector<double> data(d.data(), d.data() + n);
  std::vector<std::int64_t> indices(static_cast<std::size_t>(n)), pointer(static_cast<std::size_t>(n + 1));
  for (std::int64_t k = 0; k < n; ++k) indices[static_cast<std::size_t>(k)] = pointer[static_cast<std::size_t>(k)] = k;
  pointer[static_cast<std::size_t>(n)] = n;
  return cl::Operator::csr(on, on, cl::memory_source(std::move(data), {n}), cl::memory_source(std::move(indices), {n}), cl::memory_source(std::move(pointer), {n + 1}), name,
                           cell, cell, "scalar", id);
}
std::shared_ptr<cl::Operator> sparse(const std::shared_ptr<cl::Manifold>& on, const Eigen::SparseMatrix<double>& m, const std::string& name, const char* from_cell,
                                     const char* to_cell, const std::string& id) {
  Eigen::SparseMatrix<double, Eigen::RowMajor> r = m;   // [to cells x from cells], CSR
  r.makeCompressed();
  const auto nnz = static_cast<std::int64_t>(r.nonZeros());
  std::vector<double> data(r.valuePtr(), r.valuePtr() + nnz);
  std::vector<std::int64_t> indices(r.innerIndexPtr(), r.innerIndexPtr() + nnz), pointer(r.outerIndexPtr(), r.outerIndexPtr() + r.rows() + 1);
  return cl::Operator::csr(on, on, cl::memory_source(std::move(data), {nnz}), cl::memory_source(std::move(indices), {nnz}),
                           cl::memory_source(std::move(pointer), {static_cast<std::int64_t>(r.rows()) + 1}), name, from_cell, to_cell, "scalar", id);
}

using makes::doubles_of;
using makes::ints_of;

// THE INTRINSIC DELAUNAY TRIANGULATION of a surface of one closed piece (L-M05), with its exterior calculus on the CPU: the one construction the
// Hodge-Dirac solve is built on (hodgedirac::assemble, as pipelines::intrinsic_triangulation and solve_hodge_dirac call it), so its cells are the solve's
PortObjects intrinsic(const PortObjects& in, const Json& with, const std::map<std::string, std::string>& ids) {
  const auto surface = as<cl::Manifold>(in, "surface");
  if (surface->kind() != std::optional<std::string>("surface")) throw std::invalid_argument("geometry.intrinsic: `surface` is a surface manifold");
  const double mollify = with.value("mollify", 1e-6), flip_eps = with.value("flip_eps", 1e-6);
  if (mollify < 0 || flip_eps < 0) throw std::invalid_argument("geometry.intrinsic: mollify and flip_eps are >= 0");
  const auto positions = surface->array("positions");
  const std::vector<double> P = doubles_of(*positions);
  const std::vector<std::int32_t> F = ints_of(*surface->array("faces"));
  const auto V = static_cast<std::int64_t>(P.size() / 3);
  const int pieces = pipelines::connected_pieces(F, V);
  if (pieces != 1)
    throw std::invalid_argument("geometry.intrinsic: " + surface->name() + " is " + std::to_string(pieces) + " pieces: the intrinsic triangulation is made on a surface of one closed piece (glue a cortex's two hemispheres first)");
  geometry::DelaunayOptions options;
  options.mollify = mollify;
  options.flipEps = flip_eps;
  const geometry::SurfaceArrays arrays = geometry::surfaceArrays(P.data(), static_cast<int>(V), F.data(), static_cast<int>(F.size() / 3), geometry::intrinsicOptions(true, options));
  const geometry::hodgedirac::HodgeDirac hd = geometry::hodgedirac::assemble(arrays, 0.0, mollify, flip_eps);
  const auto& cx = hd.complex;
  const auto nE = static_cast<std::int64_t>(cx.length.size()), nF = static_cast<std::int64_t>(cx.faces.size() / 3);
  const Json cs = surface->property("coordinate_system");
  const std::string unit = cs.is_object() && cs.contains("unit") && cs["unit"].is_string() ? cs["unit"].get<std::string>() : std::string();
  const std::string name = surface->name() + "_intrinsic";

  PortObjects out;
  const auto triangulation = cl::Manifold::surface(positions, cl::memory_source(cx.faces, {nF, 3}), name, nullptr, Json(),
                                                   cs.is_object() && cs.contains("name") ? cs : Json(), ids.at("triangulation"), cl::memory_source(cx.edges, {nE, 2}), Json(), true);
  out["triangulation"] = triangulation;
  out["d0"] = sparse(triangulation, hd.d0, name + "_d0", "0", "1", ids.at("d0"));
  out["d1"] = sparse(triangulation, hd.d1, name + "_d1", "1", "2", ids.at("d1"));
  out["star0"] = diagonal(triangulation, hd.star0, name + "_star0", "0", ids.at("star0"));
  out["star1"] = diagonal(triangulation, hd.star1, name + "_star1", "1", ids.at("star1"));
  out["star2"] = diagonal(triangulation, hd.star2, name + "_star2", "2", ids.at("star2"));
  // the signposts per edge: each edge's angle at its tail and at its tip, from each face's signed edges
  std::vector<double> tail(static_cast<std::size_t>(nE), NAN), tip(static_cast<std::size_t>(nE), NAN);
  for (std::int64_t k = 0; k < 3 * nF && !cx.angle.empty(); ++k) {
    const std::int32_t se = cx.faceEdges[static_cast<std::size_t>(k)];
    (se > 0 ? tail : tip)[static_cast<std::size_t>(std::abs(se) - 1)] = cx.angle[static_cast<std::size_t>(k)];
  }
  out["length"] = cl::Field::made(triangulation, cl::memory_source(cx.length, {nE}), name + "_length", "scalar", unit, ids.at("length"), 1);
  out["angle_tail"] = cl::Field::made(triangulation, cl::memory_source(std::move(tail), {nE}), name + "_angle_tail", "scalar", "rad", ids.at("angle_tail"), 1);
  out["angle_tip"] = cl::Field::made(triangulation, cl::memory_source(std::move(tip), {nE}), name + "_angle_tip", "scalar", "rad", ids.at("angle_tip"), 1);
  out["angle_sum"] = cl::Field::made(triangulation, cl::memory_source(cx.angleSum.empty() ? std::vector<double>(static_cast<std::size_t>(V), NAN) : cx.angleSum, {V}),
                                     name + "_angle_sum", "scalar", "rad", ids.at("angle_sum"));
  std::vector<std::int32_t> reference = cx.reference.empty() ? std::vector<std::int32_t>(static_cast<std::size_t>(V), -1) : cx.reference;
  out["reference"] = cl::Field::made(triangulation, cl::memory_source(std::move(reference), {V}), name + "_reference", "integer", "", ids.at("reference"));
  return out;
}

// A NODE THAT IS A LATTICE OPERATION (run by its face's name through the generic route, dispatch.h): the node's inputs and parameters are the operation's arguments (`fixed` adds the ones the node's name states); its outputs are the operation's roles in
// order, named by the use's `out` list and made under the ids the derivation gave those names (a role the use does not name is made under a fresh id, kept beside)
Realisation lattice_node(const std::string& library_id, const std::string& function, const Json& fixed) {
  Realisation r;
  r.library_id = library_id;
  r.run_ordered = [function, fixed](const PortObjects& in, const Json& with, const std::vector<std::pair<std::string, std::string>>& outs) {
    const auto run = library_callable(function);
    if (!run) throw std::invalid_argument(function + ": the library binds no callable for it");
    Json a = with.is_object() ? with : Json::object();
    for (const auto& [key, value] : fixed.items()) a[key] = value;
    std::map<std::string, std::shared_ptr<cl::Instance>> by_id;
    for (const auto& [port, object] : in) {
      if (!object) continue;
      a[port] = object->id();
      by_id[object->id()] = object;
    }
    const std::vector<std::string> roles = run.callable->roles(a);
    if (roles.empty()) run.callable->ids([&](const std::string& id) { return by_id.count(id) ? by_id.at(id) : nullptr; }, a);   // arguments that do not fit: refused with the reason
    Json made = Json::object();
    for (std::size_t k = 0; k < roles.size(); ++k) made[roles[k]] = k < outs.size() ? outs[k].second : io::uuid7();
    a["made"] = made;
    const auto objects = run.callable->call([&](const std::string& id) { return by_id.at(id); }, a);
    PortObjects out;
    for (std::size_t k = 0; k < roles.size() && k < objects.size(); ++k) out[k < outs.size() ? outs[k].first : roles[k]] = objects[k];
    return out;
  };
  return r;
}

// THE SURFACE FIT'S NODE (L-C07, run by the library row's face `surface_fit` on the generic route): its ports are the face's arguments, except the ports
// `white_<i>` and `pial_<i>`, which are gathered into the lists `whites` and `pials` in the order of i (one pair a hemisphere)
Realisation surface_fit_node(const std::string& library_id, const std::string& face) {
  Realisation r;
  r.library_id = library_id;
  r.run_ordered = [face](const PortObjects& in, const Json& with, const std::vector<std::pair<std::string, std::string>>& outs) {
    Json a = with.is_object() ? with : Json::object();
    std::map<std::string, std::shared_ptr<cl::Instance>> by_id;
    std::map<int, std::string> whites, pials;
    for (const auto& [port, object] : in) {
      if (!object) continue;
      by_id[object->id()] = object;
      if (port.rfind("white_", 0) == 0) whites[std::stoi(port.substr(6))] = object->id();
      else if (port.rfind("pial_", 0) == 0) pials[std::stoi(port.substr(5))] = object->id();
      else a[port] = object->id();
    }
    if (!whites.empty() || !pials.empty()) {
      a["whites"] = Json::array();
      a["pials"] = Json::array();
      for (const auto& [i, id] : whites) a["whites"].push_back(id);
      for (const auto& [i, id] : pials) a["pials"].push_back(id);
    }
    const auto run = library_callable(face);
    if (!run) throw std::invalid_argument(face + ": the library binds no callable for it");
    const auto find = [&](const std::string& id) { return by_id.count(id) ? by_id.at(id) : nullptr; };
    const std::vector<std::string> roles = run.callable->roles(a);
    if (roles.empty()) run.callable->ids(find, a);   // arguments that do not fit: refused with the reason
    Json made = Json::object();
    for (std::size_t k = 0; k < roles.size(); ++k) made[roles[k]] = k < outs.size() ? outs[k].second : io::uuid7();
    a["made"] = made;
    const auto objects = run.callable->call(find, a);
    PortObjects out;
    for (std::size_t k = 0; k < roles.size() && k < objects.size(); ++k) out[k < outs.size() ? outs[k].first : roles[k]] = objects[k];
    return out;
  };
  return r;
}

// A NODE THAT IS A PRODUCT MAKE (the library row's callable, operation_callables.h)
Realisation product_node(const std::string& library_id, const std::string& make) {
  Realisation r;
  r.library_id = library_id;
  r.run_ordered = [make](const PortObjects& in, const Json& with, const std::vector<std::pair<std::string, std::string>>& outs) {
    Json a = with.is_object() ? with : Json::object();
    std::map<std::string, std::shared_ptr<cl::Instance>> by_id;
    std::map<std::string, std::map<std::size_t, std::string>> listed;   // a list port's elements, wired `<port>.<index>`, by index
    for (const auto& [port, object] : in) {
      if (!object) continue;
      by_id[object->id()] = object;
      const auto dot = port.rfind('.');
      if (dot != std::string::npos && dot + 1 < port.size() && port.find_first_not_of("0123456789", dot + 1) == std::string::npos)
        listed[port.substr(0, dot)][static_cast<std::size_t>(std::stoul(port.substr(dot + 1)))] = object->id();
      else
        a[port] = object->id();
    }
    for (const auto& [port, elements] : listed) {   // the list, in the order of its indices
      Json ids = Json::array();
      for (const auto& [index, id] : elements) ids.push_back(id);
      a[port] = std::move(ids);
    }
    const auto run = library_callable(make);
    if (!run) throw std::invalid_argument(make + ": the library binds no callable for it");
    const std::vector<std::string> roles = run.callable->roles(a);
    Json made = Json::object();
    for (std::size_t k = 0; k < roles.size(); ++k) made[roles[k]] = k < outs.size() ? outs[k].second : io::uuid7();
    a["made"] = made;
    const auto objects = run.callable->call([&](const std::string& id) { return by_id.at(id); }, a);
    PortObjects out;
    for (std::size_t k = 0; k < roles.size() && k < objects.size(); ++k) out[k < outs.size() ? outs[k].first : roles[k]] = objects[k];
    return out;
  };
  return r;
}

// REGISTER_AFFINE (L-M28): the session's make; the node's inputs and options are its arguments, its outputs the make's roles in order
Realisation register_affine_node() {
  Realisation r;
  r.library_id = "L-M28";
  r.run_ordered = [](const PortObjects& in, const Json& with, const std::vector<std::pair<std::string, std::string>>& outs) {
    Json a = with.is_object() ? with : Json::object();
    const auto moving = detached_field(as<cl::Field>(in, "moving"));
    a["moving"] = as<cl::Field>(in, "moving")->id();   // the ids the make derives are the stored image's
    a["template"] = as<cl::Field>(in, "template")->id();
    a["brain"] = as<cl::Field>(in, "brain")->id();
    const std::vector<std::string> roles = makes::roles("register_affine", a);
    Json made = Json::object();
    for (std::size_t k = 0; k < roles.size(); ++k) made[roles[k]] = k < outs.size() ? outs[k].second : io::uuid7();
    a["made"] = made;
    const makes::Made objects = makes::register_affine(moving, as<cl::Field>(in, "template"), as<cl::Field>(in, "brain"), a);
    PortObjects out;
    for (std::size_t k = 0; k < roles.size() && k < objects.size(); ++k) out[k < outs.size() ? outs[k].first : roles[k]] = objects[k];
    return out;
  };
  return r;
}

// SAMPLE_AT_POINTS (L-M25): the form of that name as an Operator from the field's volume to the target, run by the session's engine
Realisation sample_at_points_node() {
  Realisation r;
  r.library_id = "L-M25";
  r.run = [](const PortObjects& in, const Json& with, const std::map<std::string, std::string>& ids) {
    const auto field = as<cl::Field>(in, "field");
    const auto target = as<cl::Manifold>(in, "target");
    const auto from = std::get<std::shared_ptr<cl::Manifold>>(field->relation("manifold"));
    Json params = Json::object();
    for (const char* key : {"outside", "coordinates", "affine"})
      if (with.contains(key) && !with[key].is_null()) params[key] = with[key];
    Composition c;
    c.fields = {field};
    Step step;
    step.op = cl::Operator::function("sample_at_points", from, target, params);
    step.inputs = {{"x", field->id()}};
    step.output = ids.at("sampled");
    step.name = field->name() + " sampled";
    c.steps = {step};
    c.held = {step.output};
    check_fits(c);
    const auto made = execute(c);
    const auto out = std::dynamic_pointer_cast<cl::Field>(made.at(step.output));
    PortObjects result;
    result["sampled"] = cl::Field::made(target, out->array("values"), step.name, out->property("value_type").get<std::string>(), "", ids.at("sampled"));
    return result;
  };
  return r;
}

// A STORED COMPOSITION RUN BY THE CORE (L-C05): the definition is the field `composition` of a model package (its subject is the field's), the registration's transition and the field the run
// gives as input `moving_input`; the held outputs in order are output_0, output_1, ...
Realisation run_stored_composition_node() {
  Realisation r;
  r.library_id = "L-C05";
  r.run_ordered = [](const PortObjects& in, const Json& with, const std::vector<std::pair<std::string, std::string>>& outs) {
    const auto definition = as<cl::Field>(in, "composition");
    const auto moving = as<cl::Field>(in, "moving");
    const auto transition = as<cl::Operator>(in, "transition");
    if (!with.contains("moving_input") || !with["moving_input"].is_string()) throw std::invalid_argument("operators.run_stored_composition: `moving_input` names the run's input (state it in the definition)");
    const auto package = definition->holder();
    const auto bytes = transition->array("values")->read();
    std::vector<double> affine(12);
    if (transition->array("values")->dtype() == "float64") std::memcpy(affine.data(), bytes.data(), 12 * sizeof(double));
    else { std::vector<float> f32(12); std::memcpy(f32.data(), bytes.data(), 12 * sizeof(float)); std::copy(f32.begin(), f32.end(), affine.begin()); }
    const std::string input = with["moving_input"].get<std::string>();
    const StoredRun run = run_stored_composition(package, definition->name(), {{input, moving}}, input, affine);
    if (run.composition.held.size() != outs.size())
      throw std::invalid_argument("operators.run_stored_composition: the composition holds " + std::to_string(run.composition.held.size()) + " outputs, the step names " + std::to_string(outs.size()));
    PortObjects out;
    for (std::size_t k = 0; k < outs.size(); ++k) {
      const auto f = std::dynamic_pointer_cast<cl::Field>(run.outputs.at(run.composition.held[k]));
      out[outs[k].first] = cl::Field::made(std::get<std::shared_ptr<cl::Manifold>>(f->relation("manifold")), f->array("values"), outs[k].first, f->property("value_type").get<std::string>(), "", outs[k].second);
    }
    return out;
  };
  return r;
}

const std::map<std::string, Realisation>& realisations() {
  static const std::map<std::string, Realisation> r = {
      {"geometry.intrinsic", {"L-M05", intrinsic}},
      // the Hodge-Dirac eigensolve of a surface on its intrinsic triangulation: the library's L-M01, run as a one-step composition (dispatch.h)
      {"geometry.hodge_dirac_eigensolve",
       {"L-M01",
        [](const PortObjects& in, const Json& with, const std::map<std::string, std::string>& ids) {
          const auto surface = as<cl::Manifold>(in, "surface");
          const auto intrinsic = as<cl::Manifold>(in, "intrinsic", false);
          Json a = with;
          a["surface"] = surface->id();
          a["intrinsic"] = intrinsic ? Json(intrinsic->id()) : Json();
          if (intrinsic) {   // the triangulation's construction options, as its record states them (the node `intrinsic` records them)
            Json record = intrinsic->row().value("producer_json", Json());
            if (record.is_string()) record = Json::parse(record.get<std::string>(), nullptr, false);
            if (record.is_object() && record.contains("delaunay"))
              for (const char* option : {"mollify", "flip_eps"})
                if (record["delaunay"].contains(option)) a[option] = record["delaunay"][option];
          }
          // the row's made objects and the node's output ports: the eigenvalue line is the port `modes`
          const std::map<std::string, std::string> port_of_role = {{"line", "modes"}, {"eigenvalues", "eigenvalues"}, {"kinds", "kinds"},
                                                                    {"eigenvectors", "eigenvectors"}, {"triangulation", "triangulation"}};
          Json made = dispatch::face_ids("eigensolve", a);
          for (auto& [role, id] : made.items())
            if (const auto port = ids.find(port_of_role.at(role)); port != ids.end()) id = port->second;
          a["made"] = made;
          std::map<std::string, std::shared_ptr<cl::Instance>> objects;
          objects[surface->id()] = surface;
          if (intrinsic) objects[intrinsic->id()] = intrinsic;
          PortObjects out;
          for (auto& o : dispatch::run_face("eigensolve", a, [&](const std::string& id) { return objects.count(id) ? objects.at(id) : nullptr; }).made)
            for (const auto& [role, id] : made.items())
              if (id == o->id()) out[port_of_role.at(role)] = o;
          return out;
        }}},
      {"geometry.register_affine", register_affine_node()},
      {"geometry.sample_at_points", sample_at_points_node()},
      {"operators.run_stored_composition", run_stored_composition_node()},
      {"geometry.lattice_fourier_forward", lattice_node("L-B01", "lattice_fourier", Json{{"direction", "forward"}})},
      {"geometry.lattice_fourier_read", lattice_node("L-B01", "lattice_fourier", Json{{"direction", "inverse"}})},
      {"geometry.lattice_clip", lattice_node("L-P02", "lattice_clip", Json::object())},
      {"geometry.lattice_bank_monogenic", lattice_node("L-F02", "lattice_bank", Json{{"riesz_order", 1}})},
      {"geometry.lattice_bank_hessian", lattice_node("L-F02", "lattice_bank", Json{{"riesz_order", 2}})},
      {"geometry.lattice_bank_band", lattice_node("L-F02", "lattice_bank", Json{{"riesz_order", 0}})},
      {"geometry.lattice_symmetric_eigen", lattice_node("L-P12", "lattice_symmetric_eigen", Json::object())},
      {"geometry.lattice_argmax_levels", lattice_node("L-P13", "lattice_argmax_levels", Json::object())},
      {"geometry.lattice_monogenic", lattice_node("L-T02", "lattice_monogenic", Json::object())},
      {"geometry.lattice_sheet_position", lattice_node("L-S13", "sheet_position", Json::object())},
      {"geometry.lattice_sheet_width", lattice_node("L-ME20", "sheet_width", Json::object())},
      {"geometry.surface_fit", surface_fit_node("L-C07", "surface_fit")},
      {"geometry.surface_regrow", product_node("L-M36", "surface_regrow")},             // the generic route by the face's name (lane route-inputs)
      {"geometry.surface_noncrossing", product_node("L-M29", "surface_noncrossing")},
      {"geometry.surface_facing_gaps", product_node("L-ME22", "surface_facing_gaps")},
      {"geometry.surface_crossings", product_node("L-M29", "surface_crossings")},
      {"geometry.product_cross_spectrum", product_node("L-M40", "cross_spectrum")},
      {"geometry.product_swap", product_node("L-E14", "product_swap")},
      {"geometry.product_diagonal", product_node("L-M41", "diagonal_pullback")},
      {"geometry.product_phase_current", product_node("L-D12", "phase_current")},
      {"geometry.product_near_diagonal", product_node("L-M42", "near_diagonal")},
      {"geometry.product_gain", product_node("L-E15", "product_gain")},
      {"geometry.product_laplacian", product_node("L-E13", "product_laplacian")},
      {"geometry.product_complex", product_node("L-M40", "product_complex")},
  };
  return r;
}

// `$name` (a whole value) is the parameter's value; `${name}` inside a text is its text
Json substitute(const Json& v, const Json& params) {
  if (v.is_string()) {
    const std::string s = v.get<std::string>();
    if (s.size() > 1 && s[0] == '$' && s[1] != '{' && params.contains(s.substr(1))) return params[s.substr(1)];
    std::string o;
    for (std::size_t i = 0; i < s.size();) {
      if (s.compare(i, 2, "${") == 0) {
        const auto e = s.find('}', i);
        if (e != std::string::npos && params.contains(s.substr(i + 2, e - i - 2))) {
          const Json& p = params[s.substr(i + 2, e - i - 2)];
          o += p.is_string() ? p.get<std::string>() : p.dump();
          i = e + 1;
          continue;
        }
      }
      o += s[i++];
    }
    return o;
  }
  if (v.is_object()) {
    Json o = Json::object();
    for (const auto& [k, x] : v.items()) o[k] = substitute(x, params);
    return o;
  }
  if (v.is_array()) {
    Json o = Json::array();
    for (const auto& x : v) o.push_back(substitute(x, params));
    return o;
  }
  return v;
}

const char* const kClasses[] = {"manifold", "field", "selection", "operator"};

std::string class_of(const Json& spec) {
  for (const char* c : kClasses)
    if (spec.contains(c)) return c;
  throw std::invalid_argument("an input names its class: manifold, field, selection or operator");
}

std::string kind_of(const std::shared_ptr<cl::Instance>& o) {
  if (const auto m = std::dynamic_pointer_cast<cl::Manifold>(o)) return m->kind().value_or("");
  try {
    const Json k = o->property("kind");
    return k.is_string() ? k.get<std::string>() : std::string();
  } catch (const std::exception&) {
    return {};
  }
}

std::shared_ptr<cl::Instance> named(const cl::Subject& s, const std::string& cls, const std::string& name) {
  try {
    if (cls == "manifold") return s.manifold(name);
    if (cls == "field") return s.field(name);
    if (cls == "selection") return s.selection(name);
    return s.operator_(name);
  } catch (const io::Error& e) {
    if (e.code() == io::code::not_found) return nullptr;
    throw;
  }
}

std::vector<std::shared_ptr<cl::Instance>> every(const cl::Subject& s, const std::string& cls) {
  std::vector<std::shared_ptr<cl::Instance>> out;
  if (cls == "manifold") for (auto& x : s.manifolds()) out.push_back(x);
  else if (cls == "field") for (auto& x : s.fields()) out.push_back(x);
  else if (cls == "selection") for (auto& x : s.selections()) out.push_back(x);
  else for (auto& x : s.operators()) out.push_back(x);
  return out;
}

// the bytes a writer takes for an array (a complex value as its two real parts, the last axis)
io::task::ArrayInput bytes_of(const cl::ArraySource& src, const std::string& part) {
  const std::string dt = src.dtype();
  if (dt == "complex64" || dt == "complex128") {
    auto shape = src.shape();
    shape.push_back(2);
    return io::task::ArrayInput::memory(part + ".npy", dt == "complex64" ? "float32" : "float64", shape, src.read());
  }
  return io::task::ArrayInput::memory(part + ".npy", dt, src.shape(), src.read());
}

std::shared_ptr<const cl::ArraySource> array_of(const cl::Node& n, const std::string& part) {
  static const std::map<std::string, std::string> named_as = {{"cells_1", "edges"}, {"cells_2", "faces"}, {"cells_3", "volumes"}};
  try {
    return n.array(part);
  } catch (const io::Error&) {
    const auto it = named_as.find(part);
    if (it == named_as.end()) throw;
    return n.array(it->second);
  }
}

int class_rank(const std::shared_ptr<cl::Instance>& o) {
  if (std::dynamic_pointer_cast<cl::Manifold>(o)) return 0;
  if (std::dynamic_pointer_cast<cl::Operator>(o)) return 2;
  return 1;
}

}  // namespace

// THE DERIVATIONS OF THE OBJECTS A SESSION'S PIPELINES MADE, by the made object's id (owned by the session, released with it)
void Derivations::remember(const std::string& id, const io::Derivation& derivation, const std::string& output, const std::string& node) {
  std::lock_guard<std::mutex> l(lock_);
  by_id_[id] = Made{derivation, output, node};
}

std::optional<Derivations::Made> Derivations::made(const std::string& id) const {
  std::lock_guard<std::mutex> l(lock_);
  const auto it = by_id_.find(id);
  if (it == by_id_.end()) return std::nullopt;
  return it->second;
}

std::size_t Derivations::size() const {
  std::lock_guard<std::mutex> l(lock_);
  return by_id_.size();
}

void keep_made_with_derivation(const std::shared_ptr<cl::Subject>& subject, const std::string& kept_as, const std::shared_ptr<cl::Instance>& object, const std::string& created_by,
                               const Derivations& derivations, io::StoredState state) {
  const std::string folder = subject->dataset_instance()->folder().string();
  std::vector<io::ObjectRecord> records = cl::records_for(object->id());
  for (auto& rec : records)
    if (const auto dv = derivations.made(rec.id())) {
      rec.source.reset();
      rec.derivation = dv->derivation;
      rec.output = dv->output;
      rec.node = dv->node;
    }
  io::task::KeepObjectRequest rq;
  rq.dataset = folder;
  rq.subject = subject->name();
  rq.name = kept_as;
  rq.id = object->id();
  rq.records = std::move(records);
  rq.created_by = created_by;
  rq.state = state;
  if (state == io::StoredState::recipe) {   // A RECIPE: its rows and derivation, no array read (its values may be on a device) or written
    io::task::keep_object(rq);
    return;
  }
  const auto node = std::dynamic_pointer_cast<cl::Node>(object);
  for (const auto& a : rq.records.back().arrays) {
    if (a.value("layout", std::string()) == "analytic") continue;
    const std::string part = a.value("part", std::string());
    rq.arrays[part] = bytes_of(*array_of(*node, part), part);
  }
  io::task::keep_object(rq);
  if (const auto manifold = std::dynamic_pointer_cast<cl::Manifold>(object); manifold && (cl::is_lattice_volume(*manifold) || manifold->kind() == std::optional<std::string>("surface") ||
                                                                                        manifold->kind() == std::optional<std::string>("points"))) {
    // a made volume is kept with its placement (its axes and voxel-to-mm transform), which its properties are read from; a made surface or points with
    // theirs, the torsor field of their positions (its values are the manifold's positions, written with it)
    std::vector<io::ObjectRecord> placed = cl::placement_records(object->id());
    if (!placed.empty()) {
      for (auto& rec : placed)
        if (rec.id() == object->id())
          if (const auto dv = derivations.made(object->id())) {
            rec.source.reset();
            rec.derivation = dv->derivation;
            rec.output = dv->output;
            rec.node = dv->node;
          }
      io::task::KeepObjectRequest pq;
      pq.dataset = folder;
      pq.subject = subject->name();
      pq.name = kept_as + " placement";
      pq.id = placed.back().id();
      pq.records = std::move(placed);
      pq.created_by = created_by;
      for (const auto& a : pq.records.back().arrays)   // the positions' values held in memory: the manifold's positions
        if (a.value("layout", std::string()) != "analytic") pq.arrays[a.value("part", std::string())] = bytes_of(*manifold->array("positions"), "positions");
      io::task::keep_object(pq);
    }
  }
}

std::map<std::string, std::string> realised_nodes() {
  std::map<std::string, std::string> out;
  for (const auto& [node, r] : realisations()) out[node] = r.library_id;
  return out;
}

std::shared_ptr<cl::Instance> remake_recipe(const std::shared_ptr<cl::Subject>& subject, const std::string& id, const std::string& what, io::Missing missing,
                                           Derivations& derivations, Json* recomputed) {
  if (!subject) throw std::invalid_argument(what + ": no subject is given to make it again in");
  const std::filesystem::path store_file = std::filesystem::path(subject->dataset_instance()->folder()) / (subject->name() + ".nxr.zarr") / "store.sqlite";
  if (!std::filesystem::exists(store_file)) throw std::invalid_argument(what + ": subject " + subject->name() + " has no object store");
  const auto instance_of = [&](const std::string& cls, const std::string& object_id) -> std::shared_ptr<cl::Instance> {
    if (cls == "manifold") return subject->manifold(object_id);
    if (cls == "field") return subject->field(object_id);
    if (cls == "selection") return subject->selection(object_id);
    return subject->operator_(object_id);
  };
  auto st = io::ObjectStore::open(store_file, true);
  const auto kept = st.object(id);
  const auto der = io::derivation_of(st.database(), id);
  std::map<std::string, std::pair<std::string, io::StoredState>> input_class;   // an input id -> its class and stored state
  if (der)
    for (const auto& [slot, ids] : der->inputs)
      for (const auto& in_id : ids)
        if (const auto k = st.object(in_id)) input_class[in_id] = {k->cls, k->state};
  st.close();
  if (!kept || !der || !kept->output) throw std::invalid_argument(what + " was not written and records no derivation to make it again from");
  // what it would make: its arrays' bytes, from its array rows (shape and data type), no array read
  const std::int64_t bytes = io::kept_bytes(*kept);
  // THE NODE THAT MAKES IT AGAIN: the one recorded with it (the store's made_by_node), when the session realises it; the step of the pipeline its code names whose
  // node realises the derivation's operation (the recorded node, when there is one) and whose `out` names its output; else the recorded node, or the one node the
  // session realises for the operation taking those inputs, when it makes one output (so the output is it)
  const std::string& code = der->code_version;
  const std::string pipeline_name = code.rfind("pipeline ", 0) == 0 ? code.substr(9, code.find(" version ") - 9) : std::string();
  const std::string recorded = !kept->node.empty() && realisations().count(kept->node) ? kept->node : std::string();
  std::optional<ex::StepUse> maker_use;
  if (!pipeline_name.empty())
    try {
      for (const auto& u : ex::load(pipeline_name).uses()) {
        if (!recorded.empty() && u.step != recorded) continue;
        const auto r = realisations().find(u.step);
        if (r == realisations().end() || io::library_operator(r->second.library_id).id() != der->operator_id) continue;
        if (std::find(u.outs.begin(), u.outs.end(), *kept->output) != u.outs.end()) { maker_use = u; break; }
      }
    } catch (const std::exception&) {}
  std::vector<std::string> realising;
  if (!recorded.empty()) realising.push_back(recorded);
  else
    for (const auto& [node, r] : realisations()) {                     // the nodes of the operation whose ports take the derivation's inputs
      if (io::library_operator(r.library_id).id() != der->operator_id) continue;
      bool takes = true;
      try {
        const auto& ports = ex::step_signature(node).inputs;
        for (const auto& [slot, ids] : der->inputs) takes = takes && std::find(ports.begin(), ports.end(), slot) != ports.end();
      } catch (const std::exception&) {}
      if (takes) realising.push_back(node);
    }
  if (!maker_use && realising.size() == 1) {
    try {
      if (ex::step_signature(realising.front()).outputs.size() == 1) { maker_use = ex::StepUse{}; maker_use->step = realising.front(); maker_use->outs = {*kept->output}; }
    } catch (const std::exception&) {}
  }
  Json with = der->parameters;
  std::string inputs_text;
  for (const auto& [slot, ids] : der->inputs) inputs_text += (inputs_text.empty() ? "" : ", ") + slot + "=" + (ids.empty() ? std::string("?") : ids.front());
  std::string realising_text;
  for (const auto& n : realising) realising_text += (realising_text.empty() ? "" : " or ") + n;
  const std::string recipe = (maker_use ? maker_use->step : realising.empty() ? std::string("the operation ") + der->operator_id : realising_text) + " of " + (pipeline_name.empty() ? code : "pipeline " + pipeline_name) +
                             " on {" + inputs_text + "} with " + with.dump() + ", making '" + *kept->output + "' (" + std::to_string(bytes) + " bytes)";
  if (missing == io::Missing::refuse)
    throw std::invalid_argument(what + " (" + kept->cls + ", " + std::to_string(bytes) + " bytes) was not written: its recipe is " + recipe +
                                "; run with missing recompute, or write it");
  if (!maker_use)
    throw std::invalid_argument(what + " was not written, and no node the session realises makes it again" +
                                std::string(!recorded.empty() ? " (its node " + recorded + " makes several outputs and the pipeline " + (pipeline_name.empty() ? code : pipeline_name) + " is not found by name)" : "") +
                                " (its recipe: " + recipe + ")");
  // its inputs: written ones read, recipes made again (recursively); a stored volume named in the parameters read as itself
  PortObjects in;
  for (const auto& [slot, ids] : der->inputs) {
    if (ids.empty()) continue;
    const auto c = input_class.find(ids.front());
    if (c == input_class.end()) throw std::invalid_argument(what + ": its recipe reads " + ids.front() + ", which the subject's store does not hold");
    in[slot] = c->second.second == io::StoredState::recipe ? remake_recipe(subject, ids.front(), what + "'s input " + slot, missing, derivations, recomputed)
                                                           : instance_of(c->second.first, ids.front());
  }
  for (const auto& [key, value] : der->parameters.items()) {
    const auto cut = key.find(" (a stored volume)");
    if (cut != std::string::npos && value.is_string()) { in[key.substr(0, cut)] = subject->manifold(value.get<std::string>()); with.erase(key); }
    else if (key.find(" (of the package ") != std::string::npos) throw std::invalid_argument(what + ": its recipe reads an object of another package (" + key + "): make it with that package opened");
  }
  const Realisation& r = realisations().at(maker_use->step);
  const std::string did = der->id();
  PortObjects outs;
  if (r.run_ordered) {
    std::vector<std::pair<std::string, std::string>> named_outs;
    for (const auto& port : maker_use->outs) named_outs.emplace_back(port, io::made_id(did, port));
    outs = r.run_ordered(in, with, named_outs);
  } else {
    std::map<std::string, std::string> ids;
    for (const auto& port : maker_use->outs) ids[port] = io::made_id(did, port);
    outs = r.run(in, with, ids);
  }
  const auto made = outs.find(*kept->output);
  if (made == outs.end() || !made->second) throw std::invalid_argument(what + ": its recipe (" + recipe + ") made no '" + *kept->output + "'");
  derivations.remember(made->second->id(), *der, *kept->output, maker_use->step);
  if (recomputed) recomputed->push_back(Json{{"input", what}, {"id", made->second->id()}, {"recipe", recipe}, {"bytes", bytes}});
  return made->second;
}

PipelineRun run_pipeline(const std::shared_ptr<cl::Subject>& subject, const std::string& name_or_path, const Json& given, const std::string& preset,
                       const std::vector<std::shared_ptr<cl::Subject>>& references, const io::StoreOptions& store, Session* session, io::Missing missing) {
  if (!subject) throw std::invalid_argument("run a pipeline on a subject: none is given");
  const ex::Definition declared = ex::load(name_or_path);
  if (declared.scope != "subject") throw std::invalid_argument(declared.name + ": a pipeline of scope '" + declared.scope + "': the session runs subject pipelines in this step");

  // the parameters: the defaults, then the preset's, then the ones given
  Json params = Json::object();
  for (const auto& [k, v] : declared.parameters.items()) params[k] = v;
  if (!preset.empty()) {
    if (!declared.presets.contains(preset)) throw std::invalid_argument(declared.name + ": no preset '" + preset + "'");
    for (const auto& [k, v] : declared.presets[preset].items()) params[k] = v;
  }
  if (!given.is_null())
    for (const auto& [k, v] : given.items()) {
      if (!declared.parameters.contains(k)) throw std::invalid_argument(declared.name + ": it has no parameter '" + k + "'");
      params[k] = v;
    }
  const ex::Definition d = ex::expand(declared, params);
  if (!d.do_.empty() || d.over)
    throw std::invalid_argument(d.name + ": it has a chunk loop over a recording: the session's time loop is not built yet (the runner runs it)");

  // every step realised before anything is read or computed
  for (const auto& u : d.uses())
    if (!realisations().count(u.step))
      throw std::invalid_argument(d.name + ": the step '" + u.step + "' is not yet an operation the session runs (the runner runs this pipeline)");

  // THE CALLER'S STORE OPTIONS, checked before anything is read: every name one the definition makes; an object file only by name; `session` only with a session
  {
    std::vector<std::string> made;
    for (const auto& [o, _] : d.outputs.items()) made.push_back(o);
    for (const auto& u : d.uses()) for (const auto& port : u.outs) made.push_back(port);
    if (const auto unknown = store.unknown(made); !unknown.empty()) {
      std::string names, list;
      for (const auto& n : unknown) names += (names.empty() ? "" : ", ") + n;
      for (const auto& n : made) list += (list.empty() ? "" : ", ") + n;
      throw std::invalid_argument(d.name + ": the store option names " + names + ", which the definition does not make (it makes: " + list + ")");
    }
    std::vector<std::pair<std::string, io::StoreOption>> given_options{{"default", store.outputs}, {"intermediates", store.intermediates}};
    for (const auto& [n, o] : store.by_name) given_options.emplace_back(n, o);
    for (const auto& [n, o] : given_options) {
      if (o.target == io::StoreTarget::file && (n == "default" || n == "intermediates"))   // an object file holds one object: named, never a default for several
        throw std::invalid_argument(d.name + ": the store option " + n + "=" + o.text() + ": an object file holds one object; name it (NAME=file:<path>)");
      if (o.target == io::StoreTarget::session && !session) throw std::invalid_argument(d.name + ": the store option " + n + "=session: no session is given to hold it (subject or run)");
    }
  }
  // what this run made is recorded with its derivation in the session's record (released with the session), else in this run's own
  Derivations run_derivations;
  Derivations& derivations = session ? session->derivations() : run_derivations;

  PipelineRun run;
  run.pipeline = d.name;
  run.parameters = params;
  const std::string code_version = "pipeline " + d.name + " version " + std::to_string(d.version);

  // AN INPUT NOT WRITTEN (a RECIPE: its rows and derivation, no arrays): made again by remake_recipe (`missing: recompute`) or refused (`refuse`), held for this run
  const std::filesystem::path store_file = std::filesystem::path(subject->dataset_instance()->folder()) / (subject->name() + ".nxr.zarr") / "store.sqlite";
  const auto state_of_object = [&](const std::string& id) -> std::optional<io::StoredState> {
    if (!std::filesystem::exists(store_file)) return std::nullopt;
    auto st = io::ObjectStore::open(store_file, true);
    const auto state = st.stored_state(id);
    st.close();
    return state;
  };

  const auto remake = [&](const std::string& id, const std::string& what) {
    return remake_recipe(subject, id, d.name + ": " + what, missing, derivations, &run.recomputed);
  };

  // the inputs, found through the subject's objects
  PortObjects things;
  for (const auto& item : d.inputs.items()) {
    const std::string name = item.key();
    const Json& spec = item.value();
    if (spec.contains("when") && !ex::when_holds(spec["when"], params)) continue;
    const std::string cls = class_of(spec);
    const std::string kind = spec[cls].is_string() ? spec[cls].get<std::string>() : std::string("any");
    const Json where = substitute(spec.value("where", Json::object()), params);
    // an OPTIONAL input named by a parameter that is null (or `none`) is absent: a null name matches nothing, never "any object" (the finder's rule for a null filter of an optional input)
    if (spec.value("required", true) == false && spec.contains("where") && spec["where"].contains("name") && spec["where"]["name"].is_string() &&
        spec["where"]["name"].get<std::string>().size() > 1 && spec["where"]["name"].get<std::string>()[0] == '$' &&
        (where["name"].is_null() || (where["name"].is_string() && where["name"].get<std::string>() == "none")))
      continue;
    const Json wanted = where.value("name", Json());
    std::shared_ptr<cl::Instance> found;
    auto look = [&] {
      if (wanted.is_string()) return named(*subject, cls, wanted.get<std::string>());
      std::vector<std::shared_ptr<cl::Instance>> of_kind;
      for (auto& o : every(*subject, cls))
        if (kind == "any" || kind_of(o) == kind) of_kind.push_back(o);
      if (of_kind.size() > 1) throw std::invalid_argument(d.name + ": the input '" + name + "': the subject has " + std::to_string(of_kind.size()) + " " + cls + "s of kind " + kind + ": name one");
      return of_kind.empty() ? std::shared_ptr<cl::Instance>() : of_kind.front();
    };
    found = look();
    if (!found && spec.value("reference", false) && wanted.is_string())   // an input of a model package opened by reference
      for (const auto& other : references) {
        found = named(*other, cls, wanted.get<std::string>());
        if (found) break;
      }
    if (!found && spec.contains("made_by")) {   // made first by its own pipeline, with the parameters it names
      const Json by = substitute(spec["made_by"], params);
      if (missing == io::Missing::refuse)
        throw std::invalid_argument(d.name + ": the input '" + name + "' is not in subject " + subject->name() + ": it is made by the pipeline " + by.at("pipeline").get<std::string>() +
                                    " with " + by.value("with", Json::object()).dump() + "; run with missing recompute, or run that pipeline first");
      run_pipeline(subject, by.at("pipeline").get<std::string>(), by.value("with", Json::object()), "", references, {}, session, missing);   // the packages opened by reference are the nested run's too
      found = look();
    }
    if (!found) {
      if (spec.contains("required") && spec["required"] == false) continue;
      throw std::invalid_argument(d.name + ": the input '" + name + "' (" + cls + (wanted.is_string() ? " '" + wanted.get<std::string>() + "'" : " of kind " + kind) +
                                  ") is not in subject " + subject->name() + (spec.contains("hint") ? ": " + spec["hint"].get<std::string>() : std::string()));
    }
    if (wanted.is_string() && kind != "any" && cls == "manifold" && kind_of(found) != kind)
      throw std::invalid_argument(d.name + ": the input '" + name + "' (" + wanted.get<std::string>() + ") is a " + kind_of(found) + ", not a " + kind);
    if (state_of_object(found->id()) == io::StoredState::recipe) found = remake(found->id(), "the input '" + name + "'");   // not written: made again, or refused
    things[name] = found;
  }

  // the steps, LAZILY: a step is run when what it makes is needed (a definition's output, or an input of a step that is computed). Each is looked up by its derived ids
  // (this run's held objects, the session's objects in play, the subject's store: written objects only), else computed under the ids its derivation gives, what it
  // reads made first
  const std::vector<ex::StepUse> uses = d.uses();
  std::map<std::string, std::size_t> maker;                // a thing's name -> the step that makes it
  for (std::size_t i = 0; i < uses.size(); ++i)
    for (const auto& port : uses[i].outs) maker[port] = i;
  std::map<std::string, io::Derivation> derivation_of;   // made object id -> its derivation (to keep it with)
  std::map<std::string, std::string> output_of;          // made object id -> its derivation's output port
  std::map<std::string, std::shared_ptr<cl::Instance>> made_here;   // made object id -> the object, those this run made (not found)
  std::map<std::string, std::string> thing_of;           // made object id -> the name the definition gives it (its `out`)
  std::map<std::string, std::size_t> step_of;            // made object id -> the index of the step that made it
  const auto is_object_of_store = [&](const std::string& id) {   // whether the subject's store holds the object (a stored volume, a product of lines, is no object)
    auto store = io::ObjectStore::open(std::filesystem::path(subject->dataset_instance()->folder()) / (subject->name() + ".nxr.zarr") / "store.sqlite");
    const bool held = store.object(id).has_value();
    store.close();
    return held;
  };
  struct Derived { io::Derivation der; Json run_with; std::string did; PortObjects in; };
  std::map<std::size_t, std::string> planned_did;          // a step not yet run -> the derivation id its inputs' ids give (for the look up only)
  std::function<std::optional<std::string>(const std::string&)> id_of_thing;
  // a step's derivation from its inputs: the objects where this run holds them, else (a step not yet run) the id its own derivation gives them
  const std::function<Derived(std::size_t)> derive = [&](std::size_t index) {
    const ex::StepUse& u = uses[index];
    const Realisation& r = realisations().at(u.step);
    Derived out;
    io::Derivation& der = out.der;
    Json stored_volumes = Json::object();
    der.operator_id = io::library_operator(r.library_id).id();
    der.code_version = code_version;
    der.parameters = substitute(u.with, params);
    for (const auto& [port, thing] : u.ins.items()) {
      if (!thing.is_string()) throw std::invalid_argument(d.name + ": " + u.step + ": the port '" + port + "' names a thing by its name");
      const auto it = things.find(thing.get<std::string>());
      if (it == things.end()) {
        if (const auto planned = id_of_thing(thing.get<std::string>())) der.inputs[port] = {*planned};   // made by a step not yet run: the id it will have
        continue;   // else an input this run has none of (left out by its `when`)
      }
      out.in[port] = it->second;
      der.inputs[port] = {it->second->id()};
      // a stored volume is a product of its three axis lines, which is no object of the store: a derivation cannot name it as an input, so it names it in its parameters (the id is part of
      // the derivation's identity all the same: the same volume gives the same ids)
      const auto other_subject = [&](const std::shared_ptr<cl::Instance>& object) {   // an object of a package opened by reference, or a transition between a package's volume and the subject's
        const auto node = std::dynamic_pointer_cast<cl::Node>(object);
        if (node && node->holder() && node->holder() != subject) return node->holder()->name();
        if (const auto op = std::dynamic_pointer_cast<cl::Operator>(object))
          for (const char* end : {"from_manifold", "to_manifold"}) {
            const auto related = op->relation(end);
            const auto* held = std::get_if<std::shared_ptr<cl::Manifold>>(&related);
            const auto m = held ? *held : nullptr;
            if (m && m->holder() && m->holder() != subject) return m->holder()->name();
          }
        return std::string();
      };
      if (const std::string package = other_subject(it->second); !package.empty()) {   // read there, never copied: a derivation names it by its id in its parameters (the store holds no object of another subject)
        der.inputs.erase(port);
        stored_volumes[port + " (of the package " + package + ")"] = it->second->id();
      } else if (const auto manifold = std::dynamic_pointer_cast<cl::Manifold>(it->second); manifold && cl::is_lattice_volume(*manifold) && !made_here.count(it->second->id()) && !is_object_of_store(it->second->id())) {
        der.inputs.erase(port);
        stored_volumes[port + " (a stored volume)"] = it->second->id();
      }
    }
    out.run_with = der.parameters;
    for (const auto& [key, id] : stored_volumes.items()) der.parameters[key] = id;
    out.did = der.id();
    return out;
  };
  id_of_thing = [&](const std::string& name) -> std::optional<std::string> {
    const auto m = maker.find(name);
    if (m == maker.end()) return std::nullopt;
    if (!planned_did.count(m->second)) planned_did[m->second] = derive(m->second).did;
    return io::made_id(planned_did.at(m->second), name);
  };
  std::vector<bool> visited(uses.size(), false);
  std::function<void(std::size_t)> run_step = [&](std::size_t step_index) {
    if (visited[step_index]) return;
    visited[step_index] = true;
    const ex::StepUse& u = uses[step_index];
    const Realisation& r = realisations().at(u.step);
    PortObjects outs;
    // LOOKED UP by the ids its derivation gives: the session's objects in play, then the subject's store (a recipe is never a hit)
    bool all_found = !u.outs.empty();
    {
      const Derived planned = derive(step_index);
      for (const auto& port : u.outs) {
        std::shared_ptr<cl::Instance> o = session ? session->in_play(io::made_id(planned.did, port)) : nullptr;
        if (!o) o = subject->made_by(planned.did, port);
        if (!o) { all_found = false; break; }
        outs[port] = o;
      }
    }
    if (all_found) {
      run.found.push_back(u.step);
    } else {
      outs.clear();
      for (const auto& [port, thing] : u.ins.items())   // what it reads, made first (only what is needed is made)
        if (thing.is_string() && !things.count(thing.get<std::string>()))
          if (const auto m = maker.find(thing.get<std::string>()); m != maker.end() && m->second != step_index) run_step(m->second);
      const Derived dv = derive(step_index);
      const io::Derivation& der = dv.der;
      const std::string& did = dv.did;
      std::map<std::string, std::string> ids;
      for (const auto& port : u.outs) ids[port] = io::made_id(did, port);
      if (r.run_ordered) {
        std::vector<std::pair<std::string, std::string>> named;
        for (const auto& port : u.outs) named.emplace_back(port, ids.at(port));
        outs = r.run_ordered(dv.in, dv.run_with, named);
      } else {
        outs = r.run(dv.in, dv.run_with, ids);
      }
      for (const auto& [port, o] : outs) {
        if (!o || o->id() != io::made_id(did, port)) continue;   // an object the step makes beside its outputs keeps the id it was made with
        derivation_of[o->id()] = der;
        output_of[o->id()] = port;
        derivations.remember(o->id(), der, port, u.step);
        made_here[o->id()] = o;
        thing_of[o->id()] = port;
        step_of[o->id()] = step_index;
      }
      run.computed.push_back(u.step);
    }
    for (const auto& port : u.outs) {
      const auto it = outs.find(port);
      if (it == outs.end() || !it->second) throw std::invalid_argument(d.name + ": " + u.step + " made no '" + port + "'");
      things[port] = it->second;
    }
  };
  for (std::size_t i = 0; i < uses.size(); ++i)   // a step that makes nothing named (it writes or says something) runs as it always did
    if (uses[i].outs.empty()) run_step(i);
  for (const auto& [name, spec] : d.outputs.items()) {   // what the definition gives back, each made when it is not held
    if (spec.contains("when") && !ex::when_holds(spec["when"], params)) continue;
    if (things.count(name)) continue;
    if (const auto m = maker.find(name); m != maker.end()) run_step(m->second);
  }

  // THE OUTPUTS AND WHAT THEY WERE DERIVED THROUGH, BY THE CALLER'S STORE OPTION. An output: `subject` written with its derivation; `session` put in the session's objects in play;
  // `run` returned only. What a written object's derivation names (through any number of steps) and this run made is kept before it: written when its own option says so (an
  // intermediate by the intermediates' option, an output by its own), else as a RECIPE (its rows and derivation, no arrays): the store holds no derivation whose inputs it
  // lacks. A manifold a written object names is written with it (a field on a manifold whose positions are not on disk cannot be read). What one step makes is written whole
  // once any of it is (a step is found when every output it names is), unless the caller names it held.
  std::vector<std::pair<std::string, std::shared_ptr<cl::Instance>>> outputs;
  for (const auto& [name, spec] : d.outputs.items()) {
    if (spec.contains("when") && !ex::when_holds(spec["when"], params)) continue;
    const auto it = things.find(name);
    if (it == things.end()) throw std::invalid_argument(d.name + ": the output '" + name + "' is made by no step");
    outputs.emplace_back(name, it->second);
  }
  std::map<std::string, io::StoredState> state_of;      // made object id -> how it is kept (absent: not kept)
  std::map<std::string, std::string> implicit_name;     // made object id -> the name it is kept under
  std::vector<std::string> pending;
  const auto keep_as = [&](const std::string& id, io::StoredState state) {   // returns whether this changed how it is kept (a recipe raised to written)
    const auto had = state_of.find(id);
    if (had != state_of.end() && (had->second == io::StoredState::written || state == io::StoredState::recipe)) return false;
    state_of[id] = state;
    pending.push_back(id);
    return true;
  };
  std::vector<std::pair<std::string, std::shared_ptr<cl::Instance>>> kept;   // what is kept, by its name in the definition (outputs, then what they name)
  // written to the SUBJECT: what the option sends to the subject package (an object file is written after, by save_object, and needs nothing kept here)
  const auto to_subject = [](const io::StoreOption& o) { return o.target == io::StoreTarget::subject; };
  for (const auto& [name, object] : outputs)
    if (to_subject(store.for_output(name))) {
      keep_as(object->id(), io::StoredState::written);
      kept.emplace_back(name, object);
    }
  const auto own_state = [&](const std::string& id, io::StoredState at_least) {   // an object this run made, named by what is kept: its own option, never below what integrity asks
    const std::string& name = thing_of.at(id);
    const bool output = d.outputs.contains(name);
    io::StoredState s = to_subject(output ? store.for_output(name) : store.for_intermediate(name)) ? io::StoredState::written : io::StoredState::recipe;
    if (at_least == io::StoredState::written) s = io::StoredState::written;
    return s;
  };
  while (!pending.empty()) {
    const std::string id = pending.back();
    pending.pop_back();
    const io::StoredState state = state_of.at(id);
    const auto add = [&](const std::string& other, io::StoredState s) {
      if (!made_here.count(other)) return;
      const bool new_here = !state_of.count(other);
      if (keep_as(other, s) && new_here) {
        implicit_name[other] = d.name + ": " + thing_of.at(other);
        kept.emplace_back(thing_of.at(other), made_here.at(other));
      }
    };
    if (made_here.count(id) && state == io::StoredState::written)   // the step's other outputs: written with it, unless the caller names one held
      for (const auto& [other, index] : step_of)
        if (index == step_of.at(id) && other != id) {
          const std::string& name = thing_of.at(other);
          const bool named = store.by_name.count(name) > 0;
          add(other, !named || to_subject(store.by_name.at(name)) ? io::StoredState::written : io::StoredState::recipe);
        }
    const auto dv = derivation_of.find(id);
    if (dv == derivation_of.end()) continue;
    for (const auto& [port, ids] : dv->second.inputs)
      for (const auto& input : ids) {
        if (!made_here.count(input)) continue;
        const bool manifold_of_written = state == io::StoredState::written && std::dynamic_pointer_cast<cl::Manifold>(made_here.at(input)) != nullptr;
        add(input, own_state(input, manifold_of_written ? io::StoredState::written : io::StoredState::recipe));
      }
  }
  std::stable_sort(kept.begin(), kept.end(), [&](const auto& a, const auto& b) {   // what a step made before what a later step made from it; within a step, its manifolds first
    const auto sa = step_of.find(a.second->id()), sb = step_of.find(b.second->id());
    const std::size_t ia = sa == step_of.end() ? 0 : sa->second, ib = sb == step_of.end() ? 0 : sb->second;
    return ia != ib ? ia < ib : class_rank(a.second) < class_rank(b.second);
  });
  const auto name_of = [&](const std::string& name, const std::shared_ptr<cl::Instance>& object) {
    // its name: `$parameter`, `{parameter}` or `{input}` filled; a `{…}` nothing fills takes the made object's own name
    const auto kept_implicitly = implicit_name.find(object->id());
    std::string kept_as = kept_implicitly != implicit_name.end() ? kept_implicitly->second : substitute(Json(d.outputs[name].value("name", name)), params).get<std::string>();
    for (std::size_t a; (a = kept_as.find('{')) != std::string::npos;) {
      const auto e = kept_as.find('}', a);
      if (e == std::string::npos) break;
      const std::string k = kept_as.substr(a + 1, e - a - 1);
      std::string with;
      if (params.contains(k) && params[k].is_string()) with = params[k].get<std::string>();
      else if (const auto t = things.find(k); t != things.end()) with = t->second->name();
      else { kept_as = object->name(); break; }
      kept_as.replace(a, e - a + 1, with);
    }
    return kept_as;
  };
  for (const auto& [name, object] : outputs) {
    run.outputs[name] = object;
    run.names[name] = name_of(name, object);
  }
  for (const auto& [name, object] : kept) {
    if (!derivation_of.count(object->id())) continue;   // found by its derivation: kept already
    const io::StoredState state = state_of.at(object->id());
    const std::string kept_as = implicit_name.count(object->id()) ? implicit_name.at(object->id()) : name_of(name, object);
    keep_made_with_derivation(subject, kept_as, object, "nxr-neuro session: pipeline " + d.name, derivations, state);
    run.stored.push_back(Json{{"name", kept_as}, {"id", object->id()}, {"state", io::text(state)}});
  }
  for (const auto& [name, object] : outputs) {   // the outputs held: in the session's objects in play (`session`), or returned only (`run`)
    const io::StoreOption& option = store.for_output(name);
    if (option.stored()) continue;   // written: to the subject (above) or to its object file (below)
    if (option.target == io::StoreTarget::session && !object->stored() && !session->in_play(object->id())) session->put_made(object);
    run.stored.push_back(Json{{"name", name}, {"id", object->id()}, {"state", "held"}, {"option", option.text()}});
  }
  // AN OBJECT FILE (`NAME=file:<path>`, an output or an intermediate by name): written by save_object at the path (its rows, its derivation's record among them, and its
  // arrays; its manifolds embedded), never into the subject package; an intermediate the outputs did not need is made for it
  for (const auto& [name, option] : store.by_name) {
    if (option.target != io::StoreTarget::file) continue;
    if (!things.count(name))
      if (const auto m = maker.find(name); m != maker.end()) run_step(m->second);
    const auto it = things.find(name);
    if (it == things.end() || !it->second) throw std::invalid_argument(d.name + ": the store option " + name + "=" + option.text() + ": no step made '" + name + "'");
    const auto node = std::dynamic_pointer_cast<cl::Node>(it->second);
    if (!node) throw std::invalid_argument(d.name + ": the store option " + name + "=" + option.text() + ": '" + name + "' is not an object an object file holds");
    io::classes::save_object(*node, option.path);
    run.stored.push_back(Json{{"name", name}, {"id", it->second->id()}, {"state", "file"}, {"path", option.path}});
  }
  return run;
}

}  // namespace nxr::session
