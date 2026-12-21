// nxr::session — the session, first cut (nxr/session/session.h): ported from the Python prototype's behaviour.
#include "nxr/session/session.h"
#include "nxr/io/templates.h"
#include "makes.h"
#include "makes_lattice.h"
#include "nxr/session/stored_composition.h"
#include "nxr/session/objects.h"
#include "nxr/session/pipeline.h"
#include "makes_views.h"
#include "makes_product.h"
#include "operation_callables.h"
#include "makes_volume.h"
#include "makes_surface_fit.h"

#include <set>
#include <algorithm>
#include <cmath>
#include <cstring>
#include <regex>
#include <stdexcept>

#include "nxr/io/errors.h"
#include "nxr/io/classes/made_objects.h"
#include "nxr/io/classes/object_file.h"
#include "nxr/io/task/commands.h"
#include "nxr/io/task/handle.h"
#include "nxr/io/uuid.h"
#include "distance_selection.h"
#include "nxr/geometry/geodesics.h"
#include "nxr/geometry/surface_arrays.h"
#include "nxr/expression/type_json.h"
#include "nxr/pipelines/face.h"
#include "nxr/grids/combine.h"

namespace nxr::session {

namespace cl = nxr::io::classes;
namespace g = nxr::grid;

namespace {
// the bytes a node's arrays hold on each device (its device sources; host sources are not counted)
std::map<std::string, std::int64_t> on_devices(const nxr::io::classes::Node& node) {
  std::map<std::string, std::int64_t> out;
  for (const auto& name : node.array_names()) {
    const auto src = node.array(name);
    if (const auto d = src->device(); !d.empty()) out[d] += src->bytes();
  }
  return out;
}

/** an operation refused as given: the state stays as it was, the reason is the result */
struct Refused : std::runtime_error {
  using std::runtime_error::runtime_error;
};

std::string text_of(const Json& args, const char* key) {
  if (!args.contains(key) || !args[key].is_string()) throw Refused(std::string("`") + key + "` (text) is required");
  return args[key].get<std::string>();
}
std::optional<std::int64_t> whole_of(const Json& args, const char* key) {
  if (!args.contains(key) || args[key].is_null()) return std::nullopt;
  if (!args[key].is_number_integer()) throw Refused(std::string("`") + key + "` is a whole number");
  return args[key].get<std::int64_t>();
}
constexpr const char* kNoTimeCell = "no time cell: the clock's time is outside the address's line";
/** the sample of a line that holds time t (absolute s): the line's origin honoured; outside [0, count) when t is outside the line */
std::int64_t sample_at(const g::LineGrid& line, double t) { return static_cast<std::int64_t>(std::floor((t - line.origin()) / line.spacing() + 1e-9)); }
/** the time cell holding a sample at a level; -1 (none) for a sample outside the line */
std::int64_t time_cell_of(const g::FactorGrid& time, int level, std::int64_t sample) { return sample >= 0 && sample < time.elements() ? time.cellOf(level, sample) : -1; }
/** a time line's [start, stop) (s) from its properties, no grid built (a product: its time factor's); none for anything else */
std::optional<std::pair<double, double>> line_extent(const std::shared_ptr<cl::Manifold>& m) {
  if (!m) return std::nullopt;
  if (const auto made = m->made_by(); made && made->operation == "product") {
    for (const auto& f : made->of) if (auto e = line_extent(f)) return e;
    return std::nullopt;
  }
  if (m->kind().value_or("") != "line") return std::nullopt;
  const Json dims = m->property("dimensions"), n = m->property("n_vertices"), spacing = m->property("spacing"), origin = m->property("origin");
  const bool time = !dims.is_array() || dims.empty() || dims[0].value("name", std::string("time")) == "time";   // a frequency line is no time line
  if (!time || !n.is_number_integer() || !spacing.is_number()) return std::nullopt;
  const double o = origin.is_number() ? origin.get<double>() : 0.0;
  return std::make_pair(o, o + static_cast<double>(n.get<std::int64_t>()) * spacing.get<double>());
}
std::optional<std::pair<double, double>> span_of(const Json& args) {
  if (!args.contains("span") || args["span"].is_null()) return std::nullopt;
  const Json& s = args["span"];
  if (!s.is_array() || s.size() != 2 || !s[0].is_number() || !s[1].is_number() || !(s[0].get<double>() <= s[1].get<double>()))
    throw Refused("a span is [start, stop] with start <= stop (s)");
  return std::make_pair(s[0].get<double>(), s[1].get<double>());
}
const g::FactorGrid& part_of(const g::ProductGrid& j, const std::string& part) {
  if (part == "space") return j.space();
  if (part == "time") return j.time();
  throw Refused("the part is space or time, not '" + part + "'");
}
std::optional<double> number_of(const Json& args, const char* key) {
  if (!args.contains(key) || args[key].is_null()) return std::nullopt;
  if (!args[key].is_number() || !std::isfinite(args[key].get<double>())) throw Refused(std::string("`") + key + "` is a number");
  return args[key].get<double>();
}
Eigen::Vector3d vector_of(const Json& args, const char* key) {
  if (!args.contains(key) || !args[key].is_array() || args[key].size() != 3 || !args[key][0].is_number() || !args[key][1].is_number() || !args[key][2].is_number())
    throw Refused(std::string("`") + key + "` is [x, y, z]");
  const Eigen::Vector3d v(args[key][0].get<double>(), args[key][1].get<double>(), args[key][2].get<double>());
  if (!v.allFinite() || !(v.norm() > 0)) throw Refused(std::string("`") + key + "` is a nonzero vector");
  return v;
}
Json path_json(const nxr::geometry::query::GeodesicPath& p) {
  Json positions = Json::array(), vertices = Json::array(), weights = Json::array();
  for (Eigen::Index i = 0; i < p.positions.rows(); ++i) {
    positions.push_back(Json::array({p.positions(i, 0), p.positions(i, 1), p.positions(i, 2)}));
    vertices.push_back(Json::array({p.vertices(i, 0), p.vertices(i, 1), p.vertices(i, 2)}));
    weights.push_back(Json::array({p.weights(i, 0), p.weights(i, 1), p.weights(i, 2)}));
  }
  return Json{{"positions", positions}, {"vertices", vertices}, {"weights", weights}, {"length", p.length}, {"hit_boundary", p.hitBoundary}};
}
std::string stored_name(std::string n) {   // a made name as a stored node's name: no spaces, the set operations in words
  for (const auto& [from, to] : std::vector<std::pair<std::string, std::string>>{{" ", "_"}, {"∪", "or"}, {"∩", "and"}, {"−", "minus"}}) {
    for (std::size_t at = n.find(from); at != std::string::npos; at = n.find(from, at + to.size())) n.replace(at, from.size(), to);
  }
  return n;
}

}  // namespace

Json Operation::to_json() const {
  return Json{{"sequence", sequence}, {"origin", origin}, {"name", name}, {"arguments", arguments}, {"arrays", arrays}, {"result", result}, {"note", note}, {"gesture", gesture}};
}

Operation Operation::from_json(const Json& j) {
  Operation op;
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

Session::Session(std::string origin, grid::GridMode grid_mode) : origin_(origin.empty() ? io::uuid7() : std::move(origin)), grid_mode_(std::move(grid_mode)) {
  g::check(grid_mode_);
}

Operation Session::propose(std::string name, Json arguments) const {
  Operation op;
  op.origin = origin_;
  op.name = std::move(name);
  op.arguments = arguments.is_object() ? std::move(arguments) : Json::object();
  if ((op.name == "make_selection" || op.name == "combine_selections" || op.name == "add_display_layer") && !op.arguments.contains("id")) op.arguments["id"] = io::uuid7();
  if (op.name == "make_selection" && !op.arguments.contains("distance")) op.arrays = {op.arguments["id"].is_string() ? op.arguments["id"].get<std::string>() : std::string()};
  // an operation the library runs by the callable bound into its row (operation_callables.h): its objects' ids from the derivation (the same inputs and options,
  // the same ids in every copy); arguments that do not fit keep fresh ids and are refused when applied, with the reason
  if (const auto run = library_callable(op.name)) {
    if (!op.arguments.contains("made")) {
      op.arguments["made"] = Json::object();
      for (const auto& r : run.callable->roles(op.arguments)) op.arguments["made"][r] = io::uuid7();
      try { Json given = op.arguments; given.erase("made"); op.arguments["made"] = run.callable->ids(given); } catch (const std::invalid_argument&) {}
    }
    return op;
  }
  // an operation that makes operators (makes.h): its made objects' ids, made here so every copy uses the same ones
  if (const auto roles = makes::roles(op.name, op.arguments, [this](const std::string& id) { return object(id); }); !roles.empty() && !op.arguments.contains("made")) {
    op.arguments["made"] = Json::object();
    for (const auto& r : roles) op.arguments["made"][r] = io::uuid7();
    if (op.name == "slice") {   // the same volume, axis and index make the same slice: its ids are derived from them (the volume's attributes only)
      try { op.arguments["made"] = makes::slice_ids(std::dynamic_pointer_cast<cl::Manifold>(object(op.arguments.value("volume", std::string()))), op.arguments); }
      catch (const std::invalid_argument&) {}   // refused when applied, with the reason
    }
    if (op.name == "register_affine") {   // the same inputs and options make the same objects: ids from the derivation (the inputs' ids and the options with their defaults stated)
      try { Json given = op.arguments; given.erase("made"); op.arguments["made"] = makes::register_affine_ids(given); } catch (const std::invalid_argument&) {}   // refused when applied, with the reason
    }
    if (op.name == "carry_by_transition") {
      try { op.arguments["made"] = makes::carry_by_transition_ids(op.arguments); } catch (const std::invalid_argument&) {}   // refused when applied, with the reason
    }
    if (op.name == "run_stored_composition") {
      try { op.arguments["made"] = makes::run_stored_composition_ids(op.arguments); } catch (const std::invalid_argument&) {}   // refused when applied, with the reason
    }
    if (op.name == "repair_white_pial") {
      try { op.arguments["made"] = makes::repair_white_pial_ids(op.arguments); } catch (const std::invalid_argument&) {}   // refused when applied, with the reason
    }
    if (op.name == "repair_shells") {
      try { op.arguments["made"] = makes::repair_shells_ids(op.arguments); } catch (const std::invalid_argument&) {}   // refused when applied, with the reason
    }
    if (op.name == "check_shells") {
      try { op.arguments["made"] = makes::check_shells_ids(op.arguments); } catch (const std::invalid_argument&) {}   // refused when applied, with the reason
    }
    if (op.name == "thickness") {
      try { op.arguments["made"] = makes::thickness_ids(op.arguments); } catch (const std::invalid_argument&) {}   // refused when applied, with the reason
    }
    if (op.name == "interpolate_sensors") {   // the same sensors, target and options make the same operator
      try { op.arguments["made"] = makes::interpolate_sensors_ids(op.arguments); } catch (const std::invalid_argument&) {}   // refused when applied, with the reason
    }
    if (makes::is_lattice_make(op.name)) {   // a volume's spectrum (makes_lattice.h): the same inputs and options make the same objects
      try { Json given = op.arguments; given.erase("made"); op.arguments["made"] = makes::lattice_ids(op.name, given); } catch (const std::invalid_argument&) {}   // refused when applied, with the reason
    }
    if (makes::is_view_make(op.name)) {   // the space-time views (makes_views.h): the same inputs and options make the same objects
      try { Json given = op.arguments; given.erase("made"); op.arguments["made"] = makes::view_ids(op.name, given); } catch (const std::invalid_argument&) {}   // refused when applied, with the reason
    }
    if (makes::is_product_make(op.name)) {   // a field on a product M x M (makes_product.h): the same inputs make the same objects
      try { Json given = op.arguments; given.erase("made"); op.arguments["made"] = makes::product_ids(op.name, given); } catch (const std::invalid_argument&) {}   // refused when applied, with the reason
    }
    if (makes::is_volume_make(op.name)) {   // a volume complex's calculus (makes_volume.h): the same mesh, conductivity and metric make the same objects
      try { Json given = op.arguments; given.erase("made"); op.arguments["made"] = makes::volume_ids(op.name, given); } catch (const std::invalid_argument&) {}   // refused when applied, with the reason
    }
    if (makes::is_surface_fit_make(op.name)) {   // the generative surface fit and its steps (makes_surface_fit.h): the same inputs and options make the same objects
      try { Json given = op.arguments; given.erase("made"); op.arguments["made"] = makes::surface_fit_ids(op.name, given); } catch (const std::invalid_argument&) {}   // refused when applied, with the reason
    }
    if (op.name == "homology") {   // the same field and threshold make the same record
      try { op.arguments["made"] = makes::homology_ids(op.arguments); } catch (const std::invalid_argument&) {}   // refused when applied, with the reason
    }
    if (op.name == "parametric") {   // no inputs: the same domain and formulas make the same surface, with the same id in every copy and run
      try { op.arguments["made"]["surface"] = makes::parametric_id(op.arguments); } catch (const std::invalid_argument&) {}   // refused when applied, with the reason
    }
  }
  return op;
}

std::vector<Operation> Session::resolve(Operation op) {
  static const std::set<std::string> moves{"set_address", "address_coarser", "address_finer", "address_move", "address_level", "set_navigation_preset", "step_forward", "step_backward"};
  const auto camera_free = [](Operation o) {   // what is sent carries no screen directions (but the preset's change, below): every copy applies the same operations
    for (const char* key : {"right", "up", "view"}) o.arguments.erase(key);
    return o;
  };
  const Operation sent = camera_free(op);
  if (!moves.count(op.name)) return {sent};   // (a turn reads no preset: it is sent as it is)
  State next = state_;   // a dry run on a copy: what the screen directions given make of it
  note_.clear();
  try { dispatch(op, next); } catch (const std::exception&) { return {op}; }   // refused: sent as it is, so the refusal is logged with its reason
  if (!next.address || next.address->preset != "screen") return {sent};
  const Address& to = *next.address;
  const Address* from = state_.address ? &*state_.address : nullptr;
  const bool moved = !from || from->manifold != to.manifold || from->vertex != to.vertex;
  if (!moved && op.name != "set_navigation_preset") return {sent};
  Operation heading = propose("set_heading", {{"angle", to.heading}});
  heading.gesture = op.gesture;
  heading.note = "resolved from " + op.name + " " + sent.arguments.dump() + " (the screen preset reads the screen directions the move was given)";
  if (op.name == "set_navigation_preset") return {op, heading};   // the preset reads the directions it was given (its heading is then the one sent): it keeps them, every copy reads the same
  Operation move = propose("set_address", {{"manifold", to.manifold}, {"vertex", to.vertex}, {"space_level", to.space_level}, {"time_level", to.time_level}, {"heading_follows", true}, {"time_cell", op.name == "set_address" ? op.arguments.value("time_cell", Json()) : to.time_cell < 0 ? Json() : Json(to.time_cell)}});   // a set_address's own time: its cell given, else the clock's
  move.gesture = op.gesture;
  return {move, heading};
}

Operation Session::run(std::string name, Json arguments) {
  Operation first;
  const auto ops = resolve(propose(std::move(name), std::move(arguments)));
  for (std::size_t i = 0; i < ops.size(); ++i) {
    Operation done = apply(ops[i]);
    if (i == 0) first = done;
    if (!done.applied() && done.result != "proposed") return done;
  }
  return first;
}

void Session::put_array(const std::string& id, std::vector<std::int64_t> values) {
  if (follow_.array) follow_.array(id, values);   // a follower's array travels to the sequencer once, under its id, before the proposal that names it
  arrays_[id] = std::move(values);
}

Operation Session::apply(Operation op) {
  // the made objects an operation names (a made manifold, a made field a display layer shows ...): listed, needs first, and kept, so their properties and
  // arrays travel once under their id before the operation (Replica): a follower's before its proposal, the sequencer's before its echo; the other copies
  // adopt them under the same id
  std::function<void(const Json&)> named = [&](const Json& j) {
    if (j.is_structured()) { for (const auto& v : j) named(v); return; }
    if (!j.is_string()) return;
    const auto it = made_objects_.find(j.get<std::string>());
    if (it == made_objects_.end()) return;
    for (auto& id : keep_made(it->second))
      if (std::find(op.arrays.begin(), op.arrays.end(), id) == op.arrays.end()) op.arrays.push_back(id);
  };
  if (follow_.propose && op.sequence == 0) {   // a follower's own proposal: sent; applied when its sequencer echoes it
    named(op.arguments);
    follow_.propose(op);
    op.result = "proposed";
    return op;
  }
  if (op.result.rfind("refused", 0) == 0) {   // the sequencer's refusal, echoed: logged as it is (the state unchanged)
    op.sequence = op.sequence > 0 ? op.sequence : sequence_ + 1;
    sequence_ = op.sequence;
    log_.push_back(op);
    const auto subscribers = subscribers_;
    for (const auto& [token, callback] : subscribers) callback(op);
    return op;
  }
  op.sequence = op.sequence > 0 ? op.sequence : sequence_ + 1;   // an echoed operation keeps the number its sequencer gave it
  sequence_ = op.sequence;
  if (op.name == "store" && !following() && op.arguments.contains("id") && op.arguments["id"].is_string()) {   // made objects: listed, kept for the copies
    if (const auto it = made_objects_.find(op.arguments["id"].get<std::string>()); it != made_objects_.end()) op.arrays = keep_made(it->second);
  } else if (!following() && op.arrays.empty() && op.name != "make_selection") {   // the sequencer's own operation naming a made object (a display layer over it)
    named(op.arguments);
  }
  const Undoable before = undoable();
  State next = state_;                                            // applied on a copy: a refusal leaves the state as it was
  note_.clear();
  try {
    const bool undo_entry = dispatch(op, next);
    state_ = std::move(next);
    // the made objects an operation that makes operators made here: listed (needs first) and kept, so the echo carries each once under its id
    // (the ids held in a named Json: a range-for over items() of the temporary value() returns reads freed memory, as C++17 ends the temporary before the loop)
    if (const Json made = op.arguments.value("made", Json::object()); !following() && !makes::roles(op.name, op.arguments).empty())
      for (const auto& [role, id] : made.items())
        if (const auto it = made_objects_.find(id.get<std::string>()); it != made_objects_.end())
          for (auto& k : keep_made(it->second))
            if (std::find(op.arrays.begin(), op.arrays.end(), k) == op.arrays.end()) op.arrays.push_back(k);
    if (undo_entry) {
      // one undo step per gesture: a gesture's later operations join its step and change the present in place, keeping the redo (a gesture an undo or a
      // redo opened, joined: the redo stays); any other operation is a new step, drops the redo and, past the limit, the oldest step
      std::vector<Undoable> leaving;
      if (op.gesture.empty() || op.gesture != gesture_) {
        past_.push_back(before);
        ++steps_;
        leaving = std::move(future_);
        future_.clear();
        if (history_limit_ > 0 && past_.size() > history_limit_) {
          leaving.push_back(std::move(past_.front()));
          past_.erase(past_.begin());
        }
      } else {
        leaving.push_back(before);   // a joined operation changed the present in place: what only the replaced present named (a stroke's earlier version) leaves
      }
      release(leaving);
      gesture_ = op.gesture;
    }
    op.result = "applied";
    if (!note_.empty()) op.note = note_;   // else the proposer's (a resolved move's intent)
  } catch (const std::exception& e) {
    op.result = std::string("refused: ") + e.what();
  }
  log_.push_back(op);
  const auto subscribers = subscribers_;
  for (const auto& [token, callback] : subscribers) callback(op);
  return op;
}

std::function<void()> Session::subscribe(std::function<void(const Operation&)> callback) {
  const int token = next_token_++;
  subscribers_.emplace_back(token, std::move(callback));
  return [this, token] { subscribers_.erase(std::remove_if(subscribers_.begin(), subscribers_.end(), [&](const auto& s) { return s.first == token; }), subscribers_.end()); };
}

Session::Undoable Session::undoable() const {
  return Undoable{state_.objects, state_.order, state_.made, state_.selections, state_.active_selection, state_.display_layers, state_.active_display_layer};
}
namespace {
template <class Add>
void named_by(const std::vector<std::string>& order, const std::vector<std::string>& made, const std::vector<std::string>& selections,
              const std::optional<std::string>& active, const std::vector<DisplayLayer>& layers, Add add) {
  for (const auto* v : {&order, &made, &selections}) for (const auto& id : *v) add(id);
  if (active) add(*active);
  for (const auto& l : layers) {
    for (const char* k : {"object", "manifold"}) if (l.shows.contains(k) && l.shows[k].is_string()) add(l.shows[k].get<std::string>());
    if (l.mask) add(*l.mask);
  }
}
}  // namespace

void Session::release(const std::vector<Undoable>& leaving) {
  if (leaving.empty()) return;
  std::set<std::string> left, reached;
  for (const auto& u : leaving) {
    for (const auto& [id, o] : u.objects) left.insert(id);
    named_by(u.order, u.made, u.selections, u.active_selection, u.display_layers, [&](const std::string& id) { left.insert(id); });
  }
  const auto reach = [&](const std::string& id) { reached.insert(id); };
  for (const auto& [id, o] : state_.objects) reached.insert(id);
  named_by(state_.order, state_.made, state_.selections, state_.active_selection, state_.display_layers, reach);
  for (const auto* h : {&past_, &future_})
    for (const auto& u : *h) {
      for (const auto& [id, o] : u.objects) reached.insert(id);
      named_by(u.order, u.made, u.selections, u.active_selection, u.display_layers, reach);
    }
  if (state_.address) reached.insert(state_.address->manifold);
  for (const auto& id : left) {
    if (reached.count(id)) continue;
    // its device arrays freed by their engine (nothing reaches it: no state, step or display layer), unless a made manifold, which stays
    for (const auto& u : leaving)
      if (const auto o = u.objects.find(id); o != u.objects.end() && !std::dynamic_pointer_cast<cl::Manifold>(o->second)) free_device_arrays(*o->second);
    // a made manifold stays: other made objects and the copy's grids lie on it (it is small beside the fields on it)
    if (const auto it = made_objects_.find(id); it != made_objects_.end() && !std::dynamic_pointer_cast<cl::Manifold>(it->second)) {
      free_device_arrays(*it->second);
      made_objects_.erase(it);
    }
    values_.erase(id);
    fields_.erase(id);
  }
}

void Session::restore(const Undoable& u, State& s) const {
  s.objects = u.objects;
  s.order = u.order;
  s.made = u.made;
  s.selections = u.selections;
  s.active_selection = u.active_selection;
  s.display_layers = u.display_layers;
  s.active_display_layer = u.active_display_layer;
}

std::shared_ptr<cl::Subject> Session::subject(const std::string& id_or_name) const {
  for (const auto& o : state_.subjects) if (o.subject->id() == id_or_name || o.subject->name() == id_or_name) return o.subject;
  return nullptr;
}

std::shared_ptr<cl::Instance> Session::in_play(const std::string& id) const {
  if (const auto it = state_.objects.find(id); it != state_.objects.end()) return it->second;
  if (const auto it = made_objects_.find(id); it != made_objects_.end()) return it->second;
  return nullptr;
}

std::shared_ptr<cl::Instance> Session::object(const std::string& id) const {
  if (const auto it = state_.objects.find(id); it != state_.objects.end()) return it->second;
  if (const auto it = made_objects_.find(id); it != made_objects_.end()) return it->second;
  if (const auto it = remade_.find(id); it != remade_.end()) return it->second;
  for (const auto& o : state_.subjects) {
    for (auto get : std::vector<std::function<std::shared_ptr<cl::Instance>()>>{[&] { return o.subject->manifold(id); }, [&] { return o.subject->field(id); },
                                                                                 [&] { return o.subject->selection(id); }, [&] { return o.subject->operator_(id); }}) {
      try {
        if (auto p = get(); p && p->id() == id) {
          if (o.subject->stored_state(id) != io::StoredState::recipe) return p;
          // A RECIPE (not written): made again from its derivation, or refused, by this copy's `missing`; held for the session's length
          auto made = remake_recipe(o.subject, id, "the object " + id + " (" + p->name() + ")", missing_, derivations_);
          remade_[id] = made;
          return made;
        }
      } catch (const io::Error&) {}
    }
  }
  return nullptr;
}

std::optional<selection::Selection> Session::value(const std::string& id) const {
  const auto it = values_.find(id);
  return it == values_.end() ? std::nullopt : std::optional<selection::Selection>(it->second);
}

std::shared_ptr<cl::Manifold> Session::manifold(const std::string& id, const State& s) const {
  for (const auto& o : s.subjects) {
    try {
      if (auto m = o.subject->manifold(id); m && m->id() == id) return m;
    } catch (const io::Error&) {}
  }
  if (const auto it = made_objects_.find(id); it != made_objects_.end())   // a made manifold put in this copy (a copy with no dataset: the browser's)
    if (auto m = std::dynamic_pointer_cast<cl::Manifold>(it->second)) return m;
  throw Refused("no manifold " + id + " in the subjects open or made in this copy");
}

std::shared_ptr<const g::ProductGrid> Session::joint(const std::string& manifold_id, const State& s) {
  if (const auto it = grids_.find(manifold_id); it != grids_.end()) return it->second;
  return grids_[manifold_id] = grid_of(manifold(manifold_id, s)).joint();
}
std::shared_ptr<const g::ProductGrid> Session::grid(const std::string& manifold_id, const std::optional<Through>& through) {
  return grids_[manifold_id] = grid_of(manifold(manifold_id, state_), through).joint();
}
Json Session::cell_record(const std::string& manifold_id) {
  const auto j = joint(manifold_id, state_);
  const auto surface = std::dynamic_pointer_cast<const g::TreeGrid>(j->spacePtr());
  const auto channels = std::dynamic_pointer_cast<const g::ChannelGrid>(j->spacePtr());
  Json tree;
  if (surface || channels) {
    const std::string name = surface ? surface->name() : channels->surface().name();
    std::shared_ptr<cl::Manifold> m;
    for (const auto& o : state_.subjects) if ((m = o.subject->manifold(name))) break;
    if (!m) throw std::invalid_argument("the surface '" + name + "' is in no subject open");
    io::task::HandleScope use(writer_);
    tree = store_tree(m);
  }
  return Json{{"grid_tree", tree}, {"grid_mode", Json{{"kind", grid_mode_.kind}, {"ratio", grid_mode_.ratio}, {"grid_cell_vertices", grid_mode_.grid_cell_vertices}, {"grid_cell_samples", grid_mode_.grid_cell_samples}}}};
}
void Session::follow_clock(State& s, std::optional<double> at) {
  if (!s.address) return;
  const auto line = std::dynamic_pointer_cast<const g::LineGrid>(joint(s.address->manifold, s)->timePtr());
  if (!line) return;   // a manifold with no time line: no time cell to follow
  const double t = at.value_or(s.clock.time);   // read from the address's line by its origin and spacing
  s.address->sample = sample_at(*line, t);
  s.address->time_cell = time_cell_of(*line, s.address->time_level, s.address->sample);
  if (s.address->time_cell < 0)
    note_ = "time " + std::to_string(t) + " s is outside the address's line [" + std::to_string(line->origin()) + ", " + std::to_string(line->origin() + line->duration()) + ") s: no time cell";
}
Json Session::chunk(const std::string& id, const std::string& name, std::optional<std::int64_t> index) const {
  const auto field = std::dynamic_pointer_cast<cl::Field>(object(id));
  if (!field) throw std::invalid_argument(id + " is no field in play or stored in the subjects open");
  std::shared_ptr<cl::Manifold> line;
  try { line = field->time_line(); } catch (const std::exception&) {}
  const auto extent = line_extent(line);
  if (!extent) throw std::invalid_argument(field->name() + ": no time line, so no time chunks");
  const std::int64_t samples = line->property("n_vertices").get<std::int64_t>();
  const double spacing = line->property("spacing").get<double>();
  const auto shape = field->array(name)->shape();   // an attribute of the source: nothing read
  // the time axis: the second of a field [elements x samples ...] (a recording), else the first
  const std::size_t axis = shape.size() >= 2 && shape[1] == samples ? 1 : !shape.empty() && shape[0] == samples ? 0 : shape.size();
  if (axis == shape.size()) throw std::invalid_argument(field->name() + ": no axis of its " + name + " holds its time line's " + std::to_string(samples) + " samples");
  const Json stated = field->property("chunk_shape");
  const std::int64_t width = stated.is_array() && stated.size() == shape.size() && stated[axis].is_number_integer() ? stated[axis].get<std::int64_t>() : samples;
  const std::int64_t chunks = (samples + width - 1) / width;
  if (!index) {   // the playhead's chunk
    const std::int64_t sample = static_cast<std::int64_t>(std::floor((state_.clock.time - extent->first) / spacing + 1e-9));
    if (sample >= 0 && sample < samples) index = sample / width;
  } else if (*index < 0 || *index >= chunks) {
    throw std::invalid_argument(field->name() + ": chunk " + std::to_string(*index) + " is not one of its " + std::to_string(chunks));
  }
  std::vector<std::int64_t> start(shape.size(), 0), stop = shape;
  if (index) { start[axis] = *index * width; stop[axis] = std::min(samples, start[axis] + width); }
  return Json{{"axis", axis}, {"chunk_samples", width}, {"chunks", chunks}, {"index", index ? Json(*index) : Json()}, {"start", start}, {"stop", stop}};
}

std::optional<std::pair<double, double>> Session::extent() const {
  std::optional<std::pair<double, double>> out;
  auto take = [&](const std::shared_ptr<cl::Instance>& o) {
    std::shared_ptr<cl::Manifold> m = std::dynamic_pointer_cast<cl::Manifold>(o);
    if (!m) if (const auto f = std::dynamic_pointer_cast<cl::Field>(o)) try { m = f->time_line(); } catch (const std::exception&) {}
    if (const auto e = line_extent(m)) out = out ? std::make_pair(std::min(out->first, e->first), std::max(out->second, e->second)) : *e;
  };
  for (const auto& [id, o] : state_.objects) take(o);
  for (const auto& [id, o] : made_objects_) take(o);
  if (state_.address) try { take(manifold(state_.address->manifold, state_)); } catch (const std::exception&) {}
  return out;
}
g::JointCell Session::cell() const {
  if (!state_.address) throw std::invalid_argument("no address yet");
  const Address& a = *state_.address;
  if (a.time_cell < 0) throw std::invalid_argument(kNoTimeCell);
  return g::JointCell{a.space_level, a.space_cell, a.time_level, a.time_cell};
}

void Session::enter_made(State& s, const std::string& id, const std::shared_ptr<cl::Instance>& obj, selection::Selection value) {
  s.objects[id] = obj;
  s.order.push_back(id);
  s.made.push_back(id);
  s.selections.push_back(id);
  values_[id] = std::move(value);
}

// ── navigation's pieces ──
std::shared_ptr<const g::SurfaceGrid> Session::surface_of(const g::ProductGrid& j) const {
  if (auto sf = std::dynamic_pointer_cast<const g::SurfaceGrid>(j.spacePtr())) return sf;
  if (auto ch = std::dynamic_pointer_cast<const g::ChannelGrid>(j.spacePtr())) return ch->surfacePtr();
  return nullptr;
}
std::shared_ptr<const SurfaceNavigation> Session::navigation(const std::shared_ptr<const g::SurfaceGrid>& surface) {
  auto& held = navigations_[surface.get()];
  if (!held.second) held = {surface, std::make_shared<const SurfaceNavigation>(surface->positions(), surface->faces())};
  return held.second;
}
std::shared_ptr<const GraphNavigation> Session::graph_navigation(const std::shared_ptr<const g::GraphGrid>& graph) {
  auto& held = graph_navigations_[graph.get()];
  if (!held.second) held = {graph, std::make_shared<const GraphNavigation>(*graph)};
  return held.second;
}
std::shared_ptr<const std::vector<double>> Session::field_values(const std::string& id, const std::string& on, std::size_t per_vertex, std::int64_t vertices, const State& s) {
  if (const auto it = fields_.find(id); it != fields_.end() && it->second->size() == per_vertex * static_cast<std::size_t>(vertices)) return it->second;
  std::shared_ptr<cl::Instance> obj;
  if (const auto it = s.objects.find(id); it != s.objects.end()) obj = it->second;
  if (!obj) obj = object(id);
  const auto field = std::dynamic_pointer_cast<cl::Field>(obj);
  if (!field) throw Refused("no field " + id + " in play or in the subjects open");
  const std::string mid = field->row().value("manifold_id", std::string());
  if (!on.empty() && manifold(mid, s)->name() != on) throw Refused("the field '" + field->name() + "' lies on '" + manifold(mid, s)->name() + "', not on '" + on + "'");
  struct { std::string dtype; std::vector<std::uint8_t> bytes; } a;
  if (remade_.count(id)) {   // a recipe made again (`object`): its values are its own array, held here; nothing stored to read
    const auto src = field->array("values");
    a.dtype = src->dtype();
    a.bytes = src->read();
  } else {
    nxr::pipelines::face::ReadNodeRequest rq;
    rq.dataset = field->holder()->dataset_instance()->folder().string();
    rq.subject = field->holder()->name();
    rq.name = field->name();
    auto r = nxr::pipelines::face::read_field(rq);
    if (r.arrays.empty()) throw Refused("the field '" + field->name() + "' has no values");
    a.dtype = r.arrays.front().dtype;
    a.bytes = std::move(r.arrays.front().bytes);
  }
  auto values = std::make_shared<std::vector<double>>();
  if (a.dtype == "float64") { values->resize(a.bytes.size() / 8); std::memcpy(values->data(), a.bytes.data(), a.bytes.size()); }
  else if (a.dtype == "float32") {
    values->resize(a.bytes.size() / 4);
    for (std::size_t i = 0; i < values->size(); ++i) { float f; std::memcpy(&f, a.bytes.data() + 4 * i, 4); (*values)[i] = f; }
  } else throw Refused("the field '" + field->name() + "' holds " + a.dtype + " values, not real numbers");
  if (values->size() != per_vertex * static_cast<std::size_t>(vertices))
    throw Refused("the field '" + field->name() + "' has " + std::to_string(values->size()) + " values; " + std::to_string(per_vertex) + " a vertex of " + std::to_string(vertices) + " are needed (a time-resolved field is not followed yet)");
  fields_[id] = values;
  return values;
}
Forward Session::forward(const Address& a, const SurfaceNavigation& nav, const State& s) {
  switch (preset_named(a.preset)) {
    case Preset::geodesic: return {};
    case Preset::anatomical: return anatomical_forward(nav);
    case Preset::screen:
      if (!screen_) return [](std::int64_t) -> std::optional<Eigen::Vector3d> { return std::nullopt; };   // no screen directions given: undefined everywhere
      return screen_forward(nav, *screen_, a.preset_threshold);
    case Preset::field: return field_forward(nav, field_values(a.preset_field, "", 3, nav.vertices(), s), a.preset_threshold);
  }
  return {};
}
void Session::reanchor(Address& a, std::int64_t vertex, const State& s) {
  if (vertex == a.vertex) return;
  const auto sf = surface_of(*joint(a.manifold, s));
  if (sf) {
    const auto nav = navigation(sf);
    const Carried c = carry(*nav, a.vertex, vertex, a.heading, forward(a, *nav, s), a.preset + (a.preset == "screen" && !screen_ ? " (no screen directions given)" : ""));
    a.heading = c.heading;
    note_ = c.note;
  }
  a.vertex = vertex;
}

bool Session::dispatch(const Operation& op, State& s) {
  const Json& a = op.arguments;
  const std::string& n = op.name;
  // the screen directions a move is given (right, up, view: the host's), read by the screen preset while this operation is applied
  struct ScreenScope {
    std::optional<ScreenDirections>& slot;
    ~ScreenScope() { slot.reset(); }
  } screen_scope{screen_};
  if (a.contains("right") || a.contains("up") || a.contains("view"))
    screen_ = ScreenDirections{vector_of(a, "right").normalized(), vector_of(a, "up").normalized(), vector_of(a, "view").normalized()};

  // ── subjects ──
  if (n == "open_subject") {
    // BY REFERENCE: `release` {name, version, content_hash, edition?, templates?: [folders]} names a released package (a template, a model) through the search path;
    // the package is opened where it is found, read only, and its one subject is the subject opened (no copy, nothing imported)
    std::string dataset = a.contains("dataset") && a["dataset"].is_string() ? a["dataset"].get<std::string>() : std::string();
    std::string subject_name = a.contains("subject") && a["subject"].is_string() ? a["subject"].get<std::string>() : std::string();
    if (a.contains("release") && a["release"].is_object()) {
      const Json& r = a["release"];
      io::TemplateRef ref;
      ref.name = r.value("name", std::string());
      ref.version = r.value("version", std::string());
      ref.edition = r.value("edition", std::string("full"));
      ref.content_hash = r.value("content_hash", std::string());
      io::TemplateSearch search;
      for (const auto& p : r.value("templates", Json::array())) search.command_paths.push_back(p.get<std::string>());
      const io::ResolvedTemplate found = io::resolve_template(ref, search);
      dataset = found.folder.string();
      if (subject_name.empty()) subject_name = found.record.name;
    }
    if (dataset.empty()) throw Refused("open_subject: name a dataset, or a release");
    const std::string subject_key = subject_name;
    const auto described = remote_subjects_.find(dataset + "\n" + subject_key);   // a copy with no dataset: the subject its sequencer described
    auto subject = described != remote_subjects_.end() ? described->second : cl::Dataset::open(dataset)->subject(subject_key);
    for (const auto& o : s.subjects)
      if (o.subject->id() == subject->id()) throw Refused(subject->name() + " is open already");
    s.subjects.push_back(State::Open{subject, dataset});
    return false;
  }
  if (n == "close_subject") {
    const std::string key = text_of(a, "subject");
    const auto it = std::find_if(s.subjects.begin(), s.subjects.end(), [&](const State::Open& o) { return o.subject->id() == key || o.subject->name() == key; });
    if (it == s.subjects.end()) throw Refused(key + " is not open");
    if (s.address && s.address->subject == it->subject->id()) throw Refused("the address is on it");
    s.subjects.erase(it);
    return false;
  }

  if (n == "run") {   // a description run on a device: by the copy with an engine for it (set_engine); the others record it
    const std::string device = text_of(a, "device");
    if (!a.contains("description") || !a["description"].is_object() || a["description"].value("kind", std::string()) != "description" ||
        a["description"].value("version", 0) != 1)
      throw Refused("run: a description of version 1 (describe)");
    const Json& d = a["description"];
    const auto engine = engines_.find(device);
    if (engine == engines_.end()) { note_ = "run on " + device + " by the copy that holds its buffers"; return false; }
    bool done = true;   // echoed to the copy that ran it: its outputs are held already
    for (const auto& h : d.value("held", Json::array())) done = done && h.is_string() && made_objects_.count(h.get<std::string>());
    if (done) return false;
    try { admit_run(device, d); } catch (const std::invalid_argument& e) { throw Refused(e.what()); }
    std::vector<std::shared_ptr<cl::Field>> outputs = engine->second(d);
    for (const auto& h : d.value("held", Json::array())) {
      const auto it = std::find_if(outputs.begin(), outputs.end(), [&](const auto& f) { return f && f->id() == h.get<std::string>(); });
      if (it == outputs.end()) throw Refused("run: the engine on " + device + " gave no field " + h.get<std::string>());
      put_made(*it);
    }
    return false;
  }

  // ── an operation the library runs by the callable bound into its row (operation_callables.h): the objects it reads are found by id in this copy; the
  //    objects it computes are held by this copy (put_made), never in the undo state; storing them is `store` ──
  if (const auto run = library_callable(n)) {
    const Json ids = a.value("made", Json::object());
    if (ids.empty()) {
      (void)run.callable->ids(a);   // arguments that do not fit are refused here with their reason (std::invalid_argument)
      throw Refused(n + ": its computed objects have no ids (propose it)");
    }
    bool held = true;   // the same inputs computed them before, or the sequencer's echo brought them
    for (const auto& [role, id] : ids.items()) held = held && id.is_string() && made_objects_.count(id.get<std::string>());
    if (held) return false;
    for (auto& m : run.callable->call([this](const std::string& id) { return object(id); }, a)) put_made(std::move(m));
    return false;
  }

  // ── operations that make operators (makes.h): the made objects are held by this copy (put_made), never in the undo state; storing them is `store` ──
  if (n == "eigensolve") {
    const Json ids = a.value("made", Json::object());
    if (ids.empty()) throw Refused("eigensolve: its made objects have no ids (propose it first)");
    bool held = true;   // a copy told by its sequencer: the made objects arrived before the echo, nothing is computed again
    for (const auto& [role, id] : ids.items()) held = held && id.is_string() && made_objects_.count(id.get<std::string>());
    if (held) return false;
    const auto surface = manifold(text_of(a, "surface"), s);
    const auto intrinsic = a.contains("intrinsic") && a["intrinsic"].is_string() ? manifold(a["intrinsic"].get<std::string>(), s) : nullptr;
    for (auto& m : makes::eigensolve(surface, intrinsic, a)) put_made(std::move(m));
    return false;
  }

  if (n == "parametric") {
    const Json ids = a.value("made", Json::object());
    if (ids.empty()) throw Refused("parametric: its made objects have no ids (propose it)");
    bool held = true;   // the same domain and formulas made it before, or the sequencer's echo brought it
    for (const auto& [role, id] : ids.items()) held = held && id.is_string() && made_objects_.count(id.get<std::string>());
    if (held) return false;
    for (auto& m : makes::parametric(a)) put_made(std::move(m));
    return false;
  }
  if (n == "slice") {
    const Json ids = a.value("made", Json::object());
    if (ids.empty()) throw Refused("slice: its made objects have no ids (propose it)");
    bool held = true;   // the same slice was made before, or the sequencer's echo brought it
    for (const auto& [role, id] : ids.items()) held = held && id.is_string() && made_objects_.count(id.get<std::string>());
    if (held) return false;
    for (auto& m : makes::slice(manifold(text_of(a, "volume"), s), a)) put_made(std::move(m));
    return false;
  }
  if (n == "register_affine") {
    const Json ids = a.value("made", Json::object());
    if (ids.empty()) throw Refused(n + ": its made objects have no ids (propose it)");
    bool held = true;   // the same inputs and options made them before, or the sequencer's echo brought them
    for (const auto& [role, id] : ids.items()) held = held && id.is_string() && made_objects_.count(id.get<std::string>());
    if (held) return false;
    const auto field = [&](const char* key) {
      const auto f = std::dynamic_pointer_cast<cl::Field>(object(text_of(a, key)));
      if (!f) throw Refused(n + ": no field " + text_of(a, key) + " (`" + key + "`) in this copy");
      return f;
    };
    // the image may be stored in another subject than the template (a released package opened by reference): read as made, as the pipeline node reads it
    for (auto& m : makes::register_affine(detached_field(field("moving")), field("template"), field("brain"), a)) put_made(std::move(m));
    return false;
  }
  if (n == "carry_by_transition") {
    const Json ids = a.value("made", Json::object());
    if (ids.empty()) {   // the arguments that gave no ids: refused with their reason
      try { makes::carry_by_transition_ids(a); } catch (const std::invalid_argument& e) { throw Refused(e.what()); }
      throw Refused(n + ": its made objects have no ids (propose it, naming a transition and surfaces, a field or both)");
    }
    bool held = true;   // the same inputs and options made them before, or the sequencer's echo brought them
    for (const auto& [role, id] : ids.items()) held = held && id.is_string() && made_objects_.count(id.get<std::string>());
    if (held) return false;
    const auto transition = std::dynamic_pointer_cast<cl::Operator>(object(text_of(a, "transition")));
    if (!transition) throw Refused(n + ": no operator " + text_of(a, "transition") + " (`transition`) in this copy");
    std::vector<std::shared_ptr<cl::Manifold>> surfaces;
    if (a.contains("surfaces") && a["surfaces"].is_array())
      for (const auto& id : a["surfaces"]) surfaces.push_back(manifold(id.is_string() ? id.get<std::string>() : std::string(), s));
    std::shared_ptr<cl::Field> field;
    if (a.contains("field") && !a["field"].is_null()) {
      field = std::dynamic_pointer_cast<cl::Field>(object(text_of(a, "field")));
      if (!field) throw Refused(n + ": no field " + text_of(a, "field") + " (`field`) in this copy");
    }
    for (auto& m : makes::carry_by_transition(transition, surfaces, field, a)) put_made(std::move(m));
    return false;
  }
  if (n == "run_stored_composition") {
    // A STORED COMPOSITION RUN BY NAME (nxr/session/stored_composition.h): `subject` (an open subject: a released model package), `composition` (the definition's name,
    // default "composition"), `inputs` {name: field id} (the fields the run gives), `moving` (the input a registration moved), `transition` (the id of the made or stored
    // transition of the registration: the template's mm to the moving volume's, 3 x 4); `outputs` names the roles of the definition's held outputs in order. Made: each held output
    const Json ids = a.value("made", Json::object());
    if (ids.empty()) throw Refused(n + ": its made objects have no ids (propose it, with `outputs` naming the definition's held outputs in order)");
    bool held = true;   // the same run was made before, or the sequencer's echo brought it
    for (const auto& [role, id] : ids.items()) held = held && id.is_string() && made_objects_.count(id.get<std::string>());
    if (held) return false;
    const auto package = subject(text_of(a, "subject"));
    if (!package) throw Refused(n + ": no subject " + text_of(a, "subject") + " is open in this copy");
    std::map<std::string, std::shared_ptr<cl::Field>> given;
    for (const auto& [name, id] : a.at("inputs").items()) {
      const auto f = std::dynamic_pointer_cast<cl::Field>(object(id.get<std::string>()));
      if (!f) throw Refused(n + ": no field " + id.get<std::string>() + " (input '" + name + "') in this copy");
      given[name] = f;
    }
    const auto transition = std::dynamic_pointer_cast<cl::Operator>(object(text_of(a, "transition")));
    if (!transition) throw Refused(n + ": no transition " + text_of(a, "transition") + " in this copy");
    const auto bytes = transition->array("values")->read();
    std::vector<double> affine(12);
    if (transition->array("values")->dtype() == "float64") std::memcpy(affine.data(), bytes.data(), 12 * sizeof(double));
    else { std::vector<float> f32(12); std::memcpy(f32.data(), bytes.data(), 12 * sizeof(float)); std::copy(f32.begin(), f32.end(), affine.begin()); }
    StoredRun run = run_stored_composition(package, a.value("composition", std::string("composition")), given, text_of(a, "moving"), affine);
    const auto& labels = run.composition.held;
    if (labels.size() != ids.size()) throw Refused(n + ": the definition holds " + std::to_string(labels.size()) + " outputs, `outputs` names " + std::to_string(ids.size()));
    std::size_t k = 0;
    for (const auto& [role, id] : [&] { std::vector<std::pair<std::string, std::string>> v; for (const auto& o : a.at("outputs")) v.emplace_back(o.get<std::string>(), ids.at(o.get<std::string>()).get<std::string>()); return v; }()) {
      const auto out = std::dynamic_pointer_cast<cl::Field>(run.outputs.at(labels.at(k++)));
      if (!out) throw Refused(n + ": the held output '" + role + "' is not a field");
      put_made(cl::Field::made(std::get<std::shared_ptr<cl::Manifold>>(out->relation("manifold")), out->array("values"), role, out->property("value_type").is_string() ? out->property("value_type").get<std::string>() : std::string("scalar"), "", id));
    }
    return false;
  }
  if (n == "repair_white_pial") {
    const Json ids = a.value("made", Json::object());
    if (ids.empty()) throw Refused("repair_white_pial: its made objects have no ids (propose it)");
    bool held = true;   // the same surfaces and options made them before, or the sequencer's echo brought them
    for (const auto& [role, id] : ids.items()) held = held && id.is_string() && made_objects_.count(id.get<std::string>());
    if (held) return false;
    for (auto& m : makes::repair_white_pial(manifold(text_of(a, "white"), s), manifold(text_of(a, "pial"), s), a)) put_made(std::move(m));
    return false;
  }
  if (n == "repair_shells" || n == "check_shells") {
    const Json ids = a.value("made", Json::object());
    if (ids.empty()) throw Refused(n + ": its made objects have no ids (propose it, naming at least two shells and a gap)");
    bool held = true;   // the same shells and options made them before, or the sequencer's echo brought them
    for (const auto& [role, id] : ids.items()) held = held && id.is_string() && made_objects_.count(id.get<std::string>());
    if (held) return false;
    std::vector<std::shared_ptr<cl::Manifold>> shells;
    for (const auto& id : a.at("shells")) shells.push_back(manifold(id.get<std::string>(), s));
    for (auto& m : n == "repair_shells" ? makes::repair_shells(shells, a) : makes::check_shells(shells, a)) put_made(std::move(m));
    return false;
  }
  if (n == "thickness") {
    const Json ids = a.value("made", Json::object());
    if (ids.empty()) throw Refused("thickness: its made objects have no ids (propose it)");
    bool held = true;   // the same surfaces and cap made it before, or the sequencer's echo brought it
    for (const auto& [role, id] : ids.items()) held = held && id.is_string() && made_objects_.count(id.get<std::string>());
    if (held) return false;
    for (auto& m : makes::thickness(manifold(text_of(a, "white"), s), manifold(text_of(a, "pial"), s), a)) put_made(std::move(m));
    return false;
  }
  if (n == "interpolate_sensors") {
    const Json ids = a.value("made", Json::object());
    if (ids.empty()) {
      (void)makes::interpolate_sensors_ids(a);   // arguments that do not fit are refused here with their reason (std::invalid_argument)
      throw Refused("interpolate_sensors: its made objects have no ids (propose it)");
    }
    bool held = true;   // the same sensors, target and options made it before, or the sequencer's echo brought it
    for (const auto& [role, id] : ids.items()) held = held && id.is_string() && made_objects_.count(id.get<std::string>());
    if (held) return false;
    for (auto& m : makes::interpolate_sensors(manifold(text_of(a, "from"), s), manifold(text_of(a, "to"), s), a)) put_made(std::move(m));
    return false;
  }
  if (makes::is_lattice_make(n)) {   // a volume's spectrum: the objects it reads are found by id in this copy
    const Json ids = a.value("made", Json::object());
    if (ids.empty()) {
      (void)makes::lattice_ids(n, a);   // arguments that do not fit are refused here with their reason (std::invalid_argument)
      throw Refused(n + ": its made objects have no ids (propose it)");
    }
    bool held = true;   // the same inputs and options made them before, or the sequencer's echo brought them
    for (const auto& [role, id] : ids.items()) held = held && id.is_string() && made_objects_.count(id.get<std::string>());
    if (held) return false;
    for (auto& m : makes::lattice_make(n, [this](const std::string& id) { return object(id); }, a)) put_made(std::move(m));
    return false;
  }
  if (makes::is_view_make(n)) {   // the space-time views: the objects they read are found by id in this copy
    const Json ids = a.value("made", Json::object());
    if (ids.empty()) {
      (void)makes::view_ids(n, a);   // arguments that do not fit are refused here with their reason (std::invalid_argument)
      throw Refused(n + ": its made objects have no ids (propose it)");
    }
    bool held = true;   // the same inputs made them before, or the sequencer's echo brought them
    for (const auto& [role, id] : ids.items()) held = held && id.is_string() && made_objects_.count(id.get<std::string>());
    if (held) return false;
    for (auto& m : makes::view_make(n, [this](const std::string& id) { return object(id); }, a)) put_made(std::move(m));
    return false;
  }
  if (makes::is_product_make(n)) {   // a field on a product M x M: the objects it reads are found by id in this copy
    const Json ids = a.value("made", Json::object());
    if (ids.empty()) {
      (void)makes::product_ids(n, a);   // arguments that do not fit are refused here with their reason (std::invalid_argument)
      throw Refused(n + ": its made objects have no ids (propose it)");
    }
    bool held = true;   // the same inputs made them before, or the sequencer's echo brought them
    for (const auto& [role, id] : ids.items()) held = held && id.is_string() && made_objects_.count(id.get<std::string>());
    if (held) return false;
    for (auto& m : makes::product_make(n, [this](const std::string& id) { return object(id); }, a)) put_made(std::move(m));
    return false;
  }
  if (makes::is_volume_make(n)) {   // a volume complex's calculus: the objects it reads are found by id in this copy
    const Json ids = a.value("made", Json::object());
    if (ids.empty()) {
      (void)makes::volume_ids(n, a);   // arguments that do not fit are refused here with their reason (std::invalid_argument)
      throw Refused(n + ": its made objects have no ids (propose it)");
    }
    bool held = true;
    for (const auto& [role, id] : ids.items()) held = held && id.is_string() && made_objects_.count(id.get<std::string>());
    if (held) return false;
    for (auto& m : makes::volume_make(n, [this](const std::string& id) { return object(id); }, a)) put_made(std::move(m));
    return false;
  }
  if (makes::is_surface_fit_make(n)) {   // the generative surface fit: the objects it reads are found by id in this copy
    const Json ids = a.value("made", Json::object());
    if (ids.empty()) {
      (void)makes::surface_fit_ids(n, a);   // arguments that do not fit are refused here with their reason (std::invalid_argument)
      throw Refused(n + ": its made objects have no ids (propose it)");
    }
    bool held = true;
    for (const auto& [role, id] : ids.items()) held = held && id.is_string() && made_objects_.count(id.get<std::string>());
    if (held) return false;
    for (auto& m : makes::surface_fit_make(n, [this](const std::string& id) { return object(id); }, a)) put_made(std::move(m));
    return false;
  }
  if (n == "fit_sphere") {   // L-M23: the sphere the points lie on, the answer in the note (nothing is made)
    note_ = makes::fit_sphere(manifold(text_of(a, "points"), s), a).dump();
    return false;
  }
  if (n == "homology") {   // L-ME19: a manifold's Betti numbers, kept as its rows (nothing is made); a mask field's, made as a record (makes.h)
    const auto say = [&](const std::vector<std::int64_t>& betti) {   // the numbers, beside the result: {"betti": [...], "euler_characteristic": n}
      std::int64_t chi = 0;
      for (std::size_t k = 0; k < betti.size(); ++k) chi += k % 2 == 0 ? betti[k] : -betti[k];
      note_ = Json{{"betti", betti}, {"euler_characteristic", chi}}.dump();
    };
    try {
      if (a.contains("field")) {   // the mask of a field on a volume: held when the same make was made before, or the sequencer's echo brought it
        const Json ids = a.value("made", Json::object());
        if (ids.empty()) throw Refused("homology: its made objects have no ids (propose it)");
        bool held = true;
        for (const auto& [role, id] : ids.items()) held = held && id.is_string() && made_objects_.count(id.get<std::string>());
        if (!held) {
          const auto field = std::dynamic_pointer_cast<cl::Field>(object(text_of(a, "field")));
          if (!field) throw Refused("homology: no field " + text_of(a, "field") + " (`field`) in this copy");
          for (auto& m : makes::homology_mask(field, a)) put_made(std::move(m));
        }
        std::vector<std::int64_t> betti;
        for (const char* role : {"b0", "b1", "b2"}) {
          const auto f = std::dynamic_pointer_cast<cl::Field>(made_objects_.at(ids.at(role).get<std::string>()));
          const auto bytes = f->array("values")->read();
          double v;
          std::memcpy(&v, bytes.data(), sizeof v);
          betti.push_back(static_cast<std::int64_t>(v));
        }
        say(betti);
        return false;
      }
      const auto manifold_in = manifold(text_of(a, "manifold"), s);
      std::shared_ptr<cl::Operator> boundary;
      if (a.contains("boundary") && a["boundary"].is_string()) {
        boundary = std::dynamic_pointer_cast<cl::Operator>(object(a["boundary"].get<std::string>()));
        if (!boundary) throw Refused("homology: no operator " + a["boundary"].get<std::string>() + " (`boundary`) in this copy");
      }
      if (const Json kept = manifold_in->property("betti"); kept.is_array()) {   // held: its rows answer, no array is read
        say(kept.get<std::vector<std::int64_t>>());
        return false;
      }
      const std::vector<std::int64_t> betti = makes::betti_of(manifold_in, boundary);
      if (manifold_in->stored()) {   // kept with its package: by the copy that orders the operations (a follower reads them from the dataset)
        if (!following()) {
          const std::string held = manifold_in->holder()->id();
          const auto subject = std::find_if(s.subjects.begin(), s.subjects.end(), [&](const State::Open& o) { return o.subject->id() == held; });
          if (subject == s.subjects.end()) throw Refused("homology: " + manifold_in->name() + " lies in " + manifold_in->holder()->name() + ", which is not open in this session (its numbers are kept in its package)");
          io::task::HandleScope use(writer_);
          io::task::keep_homology({.dataset = subject->subject->dataset_instance()->folder().string(), .subject = subject->subject->name(), .manifold = manifold_in->id(), .betti = betti});
        }
        try { io::classes::keep_homology(manifold_in->id(), betti); } catch (const io::Error&) {}   // made here and stored since: its rows in the memory store answer first
        manifold_in->read_attributes_again();
      } else {
        if (const auto by = manifold_in->made_by())   // a product's numbers are its factors' by Kunneth: keep the factors' (found for the product's) and it is answered from them
          for (const auto& factor : by->of)
            if (!factor->stored() && !factor->property("betti").is_array()) factor->keep_homology(makes::betti_of(factor, nullptr));
        manifold_in->keep_homology(betti);
      }
      say(betti);
    } catch (const std::invalid_argument& e) {
      throw Refused(e.what());
    }
    return false;
  }
  if (n == "exterior_calculus") {
    const Json ids = a.value("made", Json::object());
    if (ids.empty()) throw Refused("exterior_calculus: its made objects have no ids (propose it)");
    bool held = true;
    for (const auto& [role, id] : ids.items()) held = held && id.is_string() && made_objects_.count(id.get<std::string>());
    if (held) return false;
    for (auto& m : makes::exterior_calculus(manifold(text_of(a, "surface"), s), a)) put_made(std::move(m));
    return false;
  }
  if (n == "filterbank_design") {
    const Json ids = a.value("made", Json::object());
    if (ids.empty()) throw Refused("filterbank_design: its made objects have no ids (propose it naming its members, or a manifold this copy holds)");
    bool held = true;
    for (const auto& [role, id] : ids.items()) held = held && id.is_string() && made_objects_.count(id.get<std::string>());
    if (held) return false;
    std::vector<std::shared_ptr<cl::Instance>> lines;
    for (const auto& l : a.value("lines", Json::array())) {
      auto o = l.is_string() ? object(l.get<std::string>()) : nullptr;
      if (!o) throw Refused("filterbank_design: no object " + l.dump() + " (a spectral line or an eigenvalues field) in this copy");
      lines.push_back(std::move(o));
    }
    for (auto& m : makes::filterbank_design(manifold(text_of(a, "manifold"), s), lines, a)) put_made(std::move(m));
    return false;
  }

  // ── selections ──
  if (n == "make_selection") {
    const std::string id = text_of(a, "id");
    if (s.objects.count(id) || values_.count(id)) throw Refused("id " + id + " is in use");
    const auto m = manifold(text_of(a, "manifold"), s);
    if (a.contains("distance") && !arrays_.count(id)) {   // a distance ball: its elements by the manifold's own metric (distance_selection.h), in every copy alike
      try { arrays_[id] = distance_elements(*m, a["distance"], [this](const std::string& o) { return object(o); }); }
      catch (const std::invalid_argument& e) { throw Refused(e.what()); }
    }
    const auto cells = arrays_.find(id);
    if (cells == arrays_.end()) throw Refused("the selection's elements were not given (put_array under its id first, or a `distance`)");
    // the cells picked: vertices by default, else `rank` (0 to 3) or a product's `bidegree` (one rank a factor: a volume x a line's [3, 1], the cells above rank 3)
    std::vector<int> bidegree;
    if (a.contains("bidegree") && !a["bidegree"].is_null()) {
      if (!a["bidegree"].is_array()) throw Refused("`bidegree` is a list of ranks, one a factor of the product, not " + a["bidegree"].dump());
      for (const auto& r : a["bidegree"]) {
        if (!r.is_number_integer()) throw Refused("`bidegree` is a list of ranks, one a factor of the product, not " + a["bidegree"].dump());
        bidegree.push_back(r.get<int>());
      }
    }
    const int rank = a.contains("rank") && a["rank"].is_number_integer() ? a["rank"].get<int>() : 0;
    if (a.contains("distance") && (!bidegree.empty() || rank != 0)) throw Refused("a `distance` ball picks vertices (the metric is on the points): name its elements for cells of a rank or a bidegree");
    std::int64_t count = -1;
    try {
      const auto n = !bidegree.empty() ? m->cells(bidegree) : rank != 0 ? m->cells(rank) : std::optional<std::int64_t>(m->property("n_vertices").is_number_integer() ? m->property("n_vertices").get<std::int64_t>() : -1);
      if (n) count = *n;
    } catch (const std::exception& e) { throw Refused(e.what()); }
    selection::Selection v;
    v.type = selection::Type::indices;
    for (const auto c : cells->second) {
      if (c < 0 || (count >= 0 && c >= count)) throw Refused("element " + std::to_string(c) + " is not one of the " + std::to_string(count) + " of '" + m->name() + "'");
      v.indices.push_back(static_cast<std::int32_t>(c));
    }
    std::sort(v.indices.begin(), v.indices.end());
    v.indices.erase(std::unique(v.indices.begin(), v.indices.end()), v.indices.end());
    const std::string name = a.contains("name") && a["name"].is_string() ? a["name"].get<std::string>() : "selection " + std::to_string(s.selections.size() + 1);
    std::vector<std::int64_t> picked(v.indices.begin(), v.indices.end());
    const auto k = static_cast<std::int64_t>(picked.size());
    std::shared_ptr<cl::Selection> obj;
    try { obj = cl::Selection::cells(m, cl::memory_source(std::move(picked), {k}), rank, name, id, bidegree); }   // the free made selection, brought into play
    catch (const std::exception& e) { throw Refused(e.what()); }
    enter_made(s, id, obj, std::move(v));
    arrays_.erase(cells);
    return true;
  }
  if (n == "combine_selections") {
    const std::string id = text_of(a, "id"), how = text_of(a, "how"), first = text_of(a, "first"), second = text_of(a, "second");
    if (s.objects.count(id) || values_.count(id)) throw Refused("id " + id + " is in use");
    const auto fa = s.objects.find(first), fb = s.objects.find(second);
    if (fa == s.objects.end() || fb == s.objects.end() || !values_.count(first) || !values_.count(second)) throw Refused("both selections must be in play");
    const Json ma = fa->second->row().value("manifold_id", Json()), mb = fb->second->row().value("manifold_id", Json());
    if (ma != mb) throw Refused("'" + fa->second->name() + "' and '" + fb->second->name() + "' lie on different manifolds");
    const auto& va = values_.at(first);
    const auto& vb = values_.at(second);
    selection::Selection v;
    std::string sign;
    if (how == "union") { v = selection::union_of(va, vb); sign = "∪"; }
    else if (how == "intersection") { v = selection::intersection_of(va, vb); sign = "∩"; }
    else if (how == "difference") { v = selection::difference_of(va, vb); sign = "−"; }
    else throw Refused("combine: union, intersection or difference, not '" + how + "'");
    const std::string name = a.contains("name") && a["name"].is_string() ? a["name"].get<std::string>() : fa->second->name() + " " + sign + " " + fb->second->name();
    const auto holder = std::dynamic_pointer_cast<cl::Node>(fa->second)->holder();
    if (!holder) {   // on a manifold made in this copy (no subject): a free made selection of its cells, as make_selection makes
      std::vector<std::int64_t> picked(v.indices.begin(), v.indices.end());
      const auto k = static_cast<std::int64_t>(picked.size());
      const CellKey key = parse_cell_key(fa->second->row().value("cell", std::string("0")));   // the cells of the operands (a rank, or a product's bidegree)
      enter_made(s, id, cl::Selection::cells(manifold(ma.get<std::string>(), s), cl::memory_source(std::move(picked), {k}), key.bidegree.empty() ? key.rank : 0, name, id, key.bidegree), std::move(v));
      return true;
    }
    auto obj = cl::Selection::made(Json{{"id", id}, {"name", name}, {"type", "indices"}, {"manifold_id", ma}, {"subject_id", holder ? Json(holder->id()) : Json()},
                                        {"n_elements", static_cast<std::int64_t>(v.indices.size())}},
                                   holder);
    enter_made(s, id, obj, std::move(v));
    return true;
  }
  if (n == "select") {
    if (!a.contains("id") || a["id"].is_null()) { s.active_selection.reset(); return true; }
    const std::string id = text_of(a, "id");
    if (std::find(s.selections.begin(), s.selections.end(), id) == s.selections.end()) throw Refused(id + " is not a selection in play");
    s.active_selection = id;
    return true;
  }
  if (n == "release") {   // a made object leaves the session (not undoable): out of the made objects, the state and every step; its device arrays freed
    const std::string id = text_of(a, "id");
    std::shared_ptr<cl::Instance> obj;
    if (const auto it = made_objects_.find(id); it != made_objects_.end()) obj = it->second;
    else if (std::find(s.made.begin(), s.made.end(), id) != s.made.end() && s.objects.count(id)) obj = s.objects.at(id);
    if (!obj) throw Refused(id + " is not a made object of this session (a stored object is never released)");
    bool shown = false;
    named_by({}, {}, {}, std::nullopt, s.display_layers, [&](const std::string& named) { shown = shown || named == id; });
    if (shown) throw Refused(obj->name() + " is drawn by a display layer: remove the layer first");
    if (s.address && s.address->manifold == id) throw Refused(obj->name() + " holds the address");
    if (std::dynamic_pointer_cast<cl::Manifold>(obj)) {
      auto lies_on = [&](const std::shared_ptr<cl::Instance>& o) { return o && o->id() != id && o->row().value("manifold_id", Json()) == id; };
      for (const auto& [other, o] : made_objects_) if (lies_on(o)) throw Refused(o->name() + " lies on " + obj->name() + ": release it first");
      for (const auto& [other, o] : s.objects) if (lies_on(o)) throw Refused(o->name() + " lies on " + obj->name() + ": release it first");
    }
    auto drop = [&](auto& u) {
      u.objects.erase(id);
      for (auto* v : {&u.order, &u.made, &u.selections}) v->erase(std::remove(v->begin(), v->end(), id), v->end());
      if (u.active_selection == id) u.active_selection.reset();
    };
    drop(s);
    for (auto& u : past_) drop(u);
    for (auto& u : future_) drop(u);
    made_objects_.erase(id);
    values_.erase(id);
    fields_.erase(id);
    free_device_arrays(*obj);
    return false;
  }
  if (n == "store" && made_objects_.count(text_of(a, "id"))) {   // a made manifold or field: written under its id, then adopted
    const std::string id = text_of(a, "id");
    const auto obj = made_objects_.at(id);
    // the default subject: the one its stored inputs lie in, only when it is open in this session (a store never writes a subject not opened here)
    std::shared_ptr<cl::Subject> subject = std::dynamic_pointer_cast<cl::Node>(obj)->holder();
    if (subject) {
      const std::string held = subject->id();
      subject = nullptr;
      for (const auto& o : s.subjects) if (o.subject->id() == held) subject = o.subject;
    }
    if (a.contains("subject") && a["subject"].is_string()) {
      const std::string key = a["subject"].get<std::string>();
      subject = nullptr;
      for (const auto& o : s.subjects) if (o.subject->id() == key || o.subject->name() == key) subject = o.subject;
      if (!subject) throw Refused(key + " is not an open subject");
    } else if (!subject) {
      if (s.subjects.size() != 1) throw Refused("store a made object into which subject? name one (`subject`): " + std::to_string(s.subjects.size()) + " are open");
      subject = s.subjects.front().subject;
    }
    store_made(obj, subject, a.contains("name") && a["name"].is_string() ? a["name"].get<std::string>() : std::string(), a);
    made_objects_.erase(id);
    if (!s.objects.count(id)) { s.objects[id] = obj; s.order.push_back(id); }
    return false;
  }
  if (n == "store") {
    const std::string id = text_of(a, "id");
    if (std::find(s.made.begin(), s.made.end(), id) == s.made.end()) throw Refused(id + " is not a made, unstored object");
    const auto made = std::dynamic_pointer_cast<cl::Selection>(s.objects.at(id));
    if (!made || !values_.count(id)) throw Refused("only selections are stored in this step");
    auto subject = made->holder();
    if (!subject) {   // made on a made manifold that has been stored since (the Stage's surface): the subject its manifold lies in now
      const cl::Related on = made->relation("manifold");
      if (const auto* m = std::get_if<std::shared_ptr<cl::Manifold>>(&on); m && *m) subject = (*m)->holder();
    }
    if (!subject) throw Refused("store its manifold first: " + made->name() + " selects on a made manifold no subject holds");
    const std::string folder = subject->dataset_instance()->folder().string();
    const auto& v = values_.at(id);
    std::vector<std::uint8_t> bytes(v.indices.size() * sizeof(std::int32_t));
    if (!bytes.empty()) std::memcpy(bytes.data(), v.indices.data(), bytes.size());
    io::task::AddSelectionRequest rq;
    rq.dataset = folder;
    rq.subject = subject->name();
    rq.name = a.contains("name") && a["name"].is_string() ? a["name"].get<std::string>() : stored_name(made->name());
    rq.manifold = made->row().value("manifold_id", std::string());
    rq.type = "indices";
    rq.indices = io::task::ArrayInput::memory("indices.npy", "int32", {static_cast<std::int64_t>(v.indices.size())}, std::move(bytes));
    rq.id = id;
    rq.created_by = "nxr-neuro session";
    if (!following()) {   // a follower adopts what its sequencer wrote
      io::task::HandleScope use(writer_);
      io::task::add_selection(rq);
    }
    subject->adopt(made);   // the same instance, under the same id
    auto unmade = [&](std::vector<std::string>& m) { m.erase(std::remove(m.begin(), m.end(), id), m.end()); };
    unmade(s.made);
    for (auto& u : past_) unmade(u.made);     // storing is not undoable: no past or future state brings "not stored" back
    for (auto& u : future_) unmade(u.made);
    return false;
  }

  // ── the address: a joint cell with its levels ──
  if (n == "set_address") {
    const std::string mid = text_of(a, "manifold");
    const auto j = joint(mid, s);
    const g::FactorGrid &space = j->space(), &time = j->time();
    const Address* prev = s.address ? &*s.address : nullptr;
    const auto sls = space.levels(grid_mode_), tls = time.levels(grid_mode_);
    const int sl = static_cast<int>(whole_of(a, "space_level").value_or(prev && space.has(prev->space_level, grid_mode_) ? prev->space_level : sls[sls.size() / 2]));
    const int tl = static_cast<int>(whole_of(a, "time_level").value_or(prev && time.has(prev->time_level, grid_mode_) ? prev->time_level : tls[tls.size() > 5 ? tls.size() - 5 : 0]));
    if (!space.has(sl, grid_mode_) || !time.has(tl, grid_mode_)) throw Refused("levels (" + std::to_string(sl) + ", " + std::to_string(tl) + ") outside the grid");
    const std::int64_t vertex = whole_of(a, "vertex").value_or(prev ? prev->vertex : 0);
    if (vertex < 0 || vertex >= space.elements()) throw Refused("vertex " + std::to_string(vertex) + " is not one of the " + std::to_string(space.elements()));
    const std::int64_t cell = space.cellOf(sl, vertex);
    if (cell < 0) throw Refused("vertex " + std::to_string(vertex) + " is in no tile at level " + std::to_string(sl));
    const auto line = std::dynamic_pointer_cast<const g::LineGrid>(j->timePtr());
    const auto tc = whole_of(a, "time_cell");
    const std::int64_t sample = tc ? (*tc << tl) : prev && prev->manifold == mid ? prev->sample : line ? sample_at(*line, s.clock.time) : 0;
    const auto holder = manifold(mid, s)->holder();   // none for a manifold made in this copy
    Address next{mid, holder ? holder->id() : std::string(), sl, cell, prev ? prev->vertex : vertex, tl, time_cell_of(time, tl, sample), sample};
    const auto sf = surface_of(*j);
    if (prev && prev->manifold == mid) {   // the same manifold: the preset kept, the heading carried to the new anchor
      next.heading = prev->heading;
      next.preset = prev->preset;
      next.preset_field = prev->preset_field;
      next.preset_threshold = prev->preset_threshold;
      reanchor(next, vertex, s);
    } else {                                // another manifold: the preset kept (a field's is the old surface's: back to screen), the heading read from it
      next.vertex = vertex;
      next.preset = prev && prev->preset != "field" ? prev->preset : "screen";
      next.preset_threshold = next.preset == "screen" ? kScreenEdgeOn : 0.0;
      if (prev && prev->preset == "field") note_ = "the field preset's field is on the previous manifold: the preset is screen";
      if (sf) {
        const auto nav = navigation(sf);
        const Carried c = heading_at(*nav, vertex, forward(next, *nav, s), next.preset + (next.preset == "screen" && !screen_ ? " (no screen directions given)" : ""));
        next.heading = c.heading;
        if (!c.note.empty()) note_ = note_.empty() ? c.note : note_ + "; " + c.note;
      }
    }
    s.address = next;
    if (a.value("heading_follows", false)) note_.clear();   // a resolved move: the set_heading sent after it gives the heading (its note says why)
    return false;
  }
  if (n == "address_coarser" || n == "address_finer" || n == "address_move" || n == "address_level") {
    if (!s.address) throw Refused("no address yet");
    Address& ad = *s.address;
    const auto j = joint(ad.manifold, s);
    const std::string part = text_of(a, "part");
    const g::FactorGrid& f = part_of(*j, part);
    const bool sp = part == "space";
    int& level = sp ? ad.space_level : ad.time_level;
    std::int64_t& cell = sp ? ad.space_cell : ad.time_cell;
    const std::int64_t anchor = sp ? ad.vertex : ad.sample;
    auto cell_at = [&](int l) { return sp ? f.cellOf(l, anchor) : time_cell_of(f, l, anchor); };
    if (n == "address_coarser" || n == "address_finer") {
      const auto to = n == "address_coarser" ? f.coarser(level, grid_mode_) : f.finer(level, grid_mode_);
      if (!to) throw Refused("the " + part + " part is at the " + (n == "address_coarser" ? "coarsest" : "finest") + " level");
      level = *to;
      cell = cell_at(level);   // the cell that holds the anchor: the parent, or the child holding it (none: the time outside the line)
      return false;
    }
    if (n == "address_level") {
      const auto to = whole_of(a, "level");
      if (!to || !f.has(static_cast<int>(*to), grid_mode_)) throw Refused("no " + part + " level " + (to ? std::to_string(*to) : std::string("given")));
      level = static_cast<int>(*to);
      cell = cell_at(level);
      return false;
    }
    const auto to = whole_of(a, "cell");
    if (cell < 0) throw Refused(kNoTimeCell);
    const auto nb = grid::neighbours(f.level(level), cell);
    if (!to || std::find(nb.begin(), nb.end(), *to) == nb.end())
      throw Refused(part + " cell " + (to ? std::to_string(*to) : std::string("(none)")) + " is not a neighbour of " + std::to_string(cell) + " at level " + std::to_string(level));
    cell = *to;
    if (sp) {   // the anchor becomes the tile's centre vertex, the heading carried there
      const auto surface = std::dynamic_pointer_cast<const g::TreeGrid>(j->spacePtr());
      const auto channels = std::dynamic_pointer_cast<const g::ChannelGrid>(j->spacePtr());
      reanchor(ad, surface ? surface->centre(level, cell) : channels ? channels->surface().centre(level, cell) : 0, s);
    } else {
      ad.sample = cell << level;
    }
    return false;
  }

  // ── navigation: the heading at the anchor and its preset, turning and stepping (nxr/session/navigation.h); not undoable, like the address ──
  if (n == "set_navigation_preset" || n == "set_heading" || n == "turn_left" || n == "turn_right" || n == "step_forward" || n == "step_backward") {
    if (!s.address) throw Refused("no address yet");
    Address& ad = *s.address;
    const auto j = joint(ad.manifold, s);
    const auto sf = surface_of(*j);
    const auto graph = std::dynamic_pointer_cast<const g::GraphGrid>(j->spacePtr());
    const bool point = j->space().kind() == g::FactorGrid::Kind::point;
    const std::string label = ad.preset + (ad.preset == "screen" && !screen_ ? " (no screen directions given)" : "");
    if (n == "set_heading") {
      const auto angle = number_of(a, "angle");
      if (!angle) throw Refused("`angle` (radians, in the anchor's tangent basis) is required");
      ad.heading = wrapped(*angle);
      return false;
    }
    if (n == "set_navigation_preset") {
      if (!sf) throw Refused("the navigation presets apply to surfaces; '" + j->name() + "' has none (on a line: step forward or backward; on a graph manifold: a chosen neighbour or a field's steepest edge)");
      Preset p;
      try { p = preset_named(text_of(a, "preset")); } catch (const std::invalid_argument& e) { throw Refused(e.what()); }
      const auto nav = navigation(sf);
      Address next = ad;
      next.preset = name_of(p);
      next.preset_field.clear();
      const auto threshold = number_of(a, "threshold");
      if (threshold && !(*threshold >= 0)) throw Refused("a threshold is 0 or more");
      if (p == Preset::field) {
        next.preset_field = text_of(a, "field");
        const auto values = field_values(next.preset_field, sf->name(), 3, nav->vertices(), s);
        double largest = 0;
        for (std::size_t v = 0; v + 2 < values->size(); v += 3) largest = std::max(largest, std::sqrt((*values)[v] * (*values)[v] + (*values)[v + 1] * (*values)[v + 1] + (*values)[v + 2] * (*values)[v + 2]));
        next.preset_threshold = threshold.value_or(kFieldVanishes * largest);
      } else {
        next.preset_threshold = threshold.value_or(p == Preset::screen ? kScreenEdgeOn : 0.0);
      }
      const Carried c = heading_at(*nav, ad.vertex, forward(next, *nav, s), next.preset + (p == Preset::screen && !screen_ ? " (no screen directions given)" : ""), ad.heading);
      next.heading = c.heading;
      note_ = c.note;
      ad = next;
      return false;
    }
    const bool turn = n == "turn_left" || n == "turn_right";
    const int sense = n == "turn_left" || n == "step_forward" ? 1 : -1;
    const std::string part = a.contains("part") ? text_of(a, "part") : point ? "time" : "space";
    if (part == "time" || point) {   // a line: forward or backward along it, at the time level
      if (part != "time") throw Refused("'" + j->name() + "' has one point in space: its moves are along time");
      if (turn) throw Refused("a line has no turns: step forward or backward");
      if (ad.time_cell < 0) throw Refused(kNoTimeCell);
      const std::int64_t to = ad.time_cell + sense;
      if (to < 0 || to >= j->time().cells(ad.time_level)) throw Refused("the time line ends here (cell " + std::to_string(ad.time_cell) + " of " + std::to_string(j->time().cells(ad.time_level)) + ")");
      ad.time_cell = to;
      ad.sample = to << ad.time_level;
      return false;
    }
    if (part != "space") throw Refused("the part is space or time, not '" + part + "'");
    if (graph) {   // a graph manifold: a chosen neighbour, or the steepest edge of a field
      if (turn) throw Refused("a graph manifold has no turns: step to a chosen neighbour (`neighbour`) or along a field's steepest edge (`field`)");
      const auto gnav = graph_navigation(graph);
      const bool finest = ad.space_level == graph->vertexLevel();
      std::vector<std::int64_t> candidates;
      for (const auto c : graph->neighbours(ad.space_level, ad.space_cell)) candidates.push_back(c);
      std::int64_t to = -1;
      if (const auto k = whole_of(a, "neighbour")) {
        if (*k < 0 || *k >= static_cast<std::int64_t>(candidates.size())) throw Refused("neighbour " + std::to_string(*k) + " is not one of the " + std::to_string(candidates.size()) + " (ascending)");
        to = candidates[static_cast<std::size_t>(*k)];
      } else if (a.contains("field")) {
        const auto values = field_values(text_of(a, "field"), graph->name(), 1, graph->elements(), s);
        if (finest) {
          const auto w = gnav->steepest(ad.vertex, *values, sense);
          to = w < 0 ? -1 : graph->cellOf(ad.space_level, w);
        } else {   // between grid cells: the field at their centres, per length between them
          const std::int64_t c0 = graph->centre(ad.space_level, ad.space_cell);
          double rise = 0;
          for (const auto c : candidates) {
            const auto v = graph->centre(ad.space_level, c);
            const double length = (Eigen::Map<const Eigen::Vector3d>(graph->positions().data() + 3 * v) - Eigen::Map<const Eigen::Vector3d>(graph->positions().data() + 3 * c0)).norm();
            const double r = length > 0 ? sense * ((*values)[static_cast<std::size_t>(v)] - (*values)[static_cast<std::size_t>(c0)]) / length : 0;
            if (r > rise) { rise = r; to = c; }
          }
        }
        if (to < 0) throw Refused(std::string("no edge ") + (sense > 0 ? "rises" : "falls") + " from here: a " + (sense > 0 ? "maximum" : "minimum") + " of the field");
      } else {
        throw Refused("on a graph manifold a step names `neighbour` (its index among the neighbours, ascending) or `field` (its steepest edge)");
      }
      ad.space_cell = to;
      ad.vertex = graph->centre(ad.space_level, to);
      return false;
    }
    if (!sf) throw Refused("navigation on '" + j->name() + "' (a lattice) is by address_move");
    const auto nav = navigation(sf);
    const Forward fw = forward(ad, *nav, s);
    const bool finest = ad.space_level == sf->vertexLevel();
    if (turn) {
      const auto angles = finest ? nav->ring_angles(ad.vertex) : neighbour_angles(*nav, *sf, ad.space_level, ad.space_cell, ad.vertex);
      if (angles.empty()) throw Refused("no neighbour to turn towards");
      ad.heading = next_direction(angles, ad.heading, sense);
      return false;
    }
    if (finest) {
      const std::int64_t w = nav->along(ad.vertex, ad.heading + (sense < 0 ? M_PI : 0.0));
      if (w < 0) throw Refused("no neighbour " + std::string(sense > 0 ? "ahead" : "behind") + " of vertex " + std::to_string(ad.vertex) + " (a boundary)");
      const Carried c = carry(*nav, ad.vertex, w, ad.heading, fw, label);
      ad.heading = c.heading;
      ad.vertex = w;
      ad.space_cell = sf->cellOf(ad.space_level, w);
      note_ = c.note;
      return false;
    }
    const auto step = step_at_level(*nav, *sf, ad.space_level, ad.space_cell, ad.vertex, ad.heading, sense, fw, label);
    if (!step) throw Refused("no grid cell " + std::string(sense > 0 ? "ahead" : "behind") + " at level " + std::to_string(ad.space_level) + " (a boundary)");
    ad.space_cell = step->cell;
    ad.vertex = step->vertex;
    ad.heading = step->heading;
    note_ = step->note;
    return false;
  }

  // ── the grid's mode: switched at any time; the address keeps its anchors and moves to the nearest level of the new mode ──
  if (n == "set_grid_mode") {
    g::GridMode m;
    m.kind = a.value("kind", std::string("dyadic"));
    m.ratio = static_cast<int>(whole_of(a, "ratio").value_or(2));
    m.grid_cell_vertices = whole_of(a, "grid_cell_vertices").value_or(0);
    m.grid_cell_samples = whole_of(a, "grid_cell_samples").value_or(0);
    try { g::check(m); } catch (const std::invalid_argument& e) { throw Refused(e.what()); }
    if (s.address) {
      Address ad = *s.address;
      const auto j = joint(ad.manifold, s);
      auto nearest = [&](const g::FactorGrid& f, int level) {
        std::vector<int> l;
        try { l = f.levels(m); } catch (const std::invalid_argument& e) { throw Refused(e.what()); }
        return *std::min_element(l.begin(), l.end(), [&](int x, int y) { return std::abs(x - level) < std::abs(y - level); });
      };
      ad.space_level = nearest(j->space(), ad.space_level);
      ad.space_cell = j->space().cellOf(ad.space_level, ad.vertex);
      ad.time_level = nearest(j->time(), ad.time_level);
      ad.time_cell = time_cell_of(j->time(), ad.time_level, ad.sample);
      s.address = ad;
    }
    grid_mode_ = m;   // applied with the state (dispatch runs on a copy; a refusal above leaves the mode as it was)
    return false;
  }

  // ── the grid's tree, stored when asked (else when a result stored per cell first needs it: cell_record) ──
  if (n == "store_grid_tree") {
    const auto m = manifold(text_of(a, "manifold"), s);
    io::task::HandleScope use(writer_);
    store_tree(m);
    return false;
  }

  // ── the clock ──
  if (n == "seek" || n == "pause") {
    if (n == "pause") s.clock.playing = false;
    if (n == "pause" && (!a.contains("time") || a["time"].is_null())) return false;
    if (!a.contains("time") || !a["time"].is_number()) throw Refused("`time` (s) is required");
    const double t = a["time"].get<double>();   // absolute: never clamped to a line (decision "the session's clock is absolute time over every line in play")
    if (!std::isfinite(t)) throw Refused("`time` (s) is a finite number");
    s.clock.time = t;
    follow_clock(s);
    return false;
  }
  if (n == "set_rate") {
    if (!a.contains("rate") || !a["rate"].is_number() || !(a["rate"].get<double>() > 0)) throw Refused("a rate above 0");
    s.clock.rate = a["rate"].get<double>();
    return false;
  }
  if (n == "play") { s.clock.playing = true; return false; }
  if (n == "set_loop") {
    if (!a.contains("on") || !a["on"].is_boolean()) throw Refused("`on` (true or false) is required");
    s.clock.loop = a["on"].get<bool>();
    return false;
  }
  if (n == "set_span") { s.clock.span = span_of(a); return false; }
  if (n == "set_clip_span") { s.clock.clip_span = span_of(a); return false; }
  if (n == "set_cell_span") {   // a cell picked on a time ruler IS the address's time cell: the address moves to the cell holding its centre, the cursor stays; none: back to the cursor's
    const auto cell = span_of(a);
    follow_clock(s, cell ? std::optional<double>((cell->first + cell->second) / 2) : std::nullopt);
    return false;
  }

  // ── undo, redo: whole states of the undoable rows ──
  if (n == "undo" || n == "redo") {
    auto& from = n == "undo" ? past_ : future_;
    auto& to = n == "undo" ? future_ : past_;
    if (from.empty()) throw Refused(std::string("nothing to ") + n);
    to.push_back(undoable());
    restore(from.back(), s);
    gesture_ = op.gesture;   // the undo's or redo's own gesture is open: operations carrying it join the present (the redo kept); any other is a new step
    from.pop_back();
    return false;
  }
  if (const auto undoable = display(op, s)) return *undoable;
  throw Refused("no operation '" + n + "'");
}

// ── THE DISPLAY LAYERS: the Studio's document (addLayer, removeLayer, patchLayer, setSlot, setLook, selectLayer) on the core's state ──
namespace {

const Json& defs() {   // the schema's definitions: the looks and the display layer are checked against them (one definition, no second copy)
  static const Json d = nxr::expression::type_schema()["$defs"];
  return d;
}
const Json& resolved(const Json& n) { return n.contains("$ref") ? defs()[n["$ref"].get<std::string>().substr(std::string("#/$defs/").size())] : n; }

/** why `v` does not fit the schema node (the forms the session's definitions use: $ref, type, const, enum, pattern, minLength, minimum, maximum, oneOf, properties
 *  with additionalProperties false, items, minItems); empty: it fits */
std::string misfit(const Json& v, const Json& node, const std::string& at) {
  const Json& n = resolved(node);
  if (n.contains("type")) {
    const std::string t = n["type"];
    const bool ok = t == "null" ? v.is_null() : t == "boolean" ? v.is_boolean() : t == "integer" ? v.is_number_integer() : t == "number" ? v.is_number()
                    : t == "string" ? v.is_string() : t == "object" ? v.is_object() : t == "array" ? v.is_array() : false;
    if (!ok) return "`" + at + "` is " + (t == "integer" ? "a whole number" : t == "object" ? "an object" : t == "array" ? "an array" : t == "null" ? "null" : "a " + t);
  }
  if (n.contains("const") && v != n["const"]) return "`" + at + "` is not " + n["const"].dump();
  if (n.contains("enum") && std::find(n["enum"].begin(), n["enum"].end(), v) == n["enum"].end()) return "`" + at + "` is none of " + n["enum"].dump();
  if (n.contains("pattern") && v.is_string() && !std::regex_match(v.get<std::string>(), std::regex(n["pattern"].get<std::string>())))
    return "`" + at + "` is not of the form " + n["description"].get<std::string>();
  if (n.contains("minLength") && v.is_string() && v.get<std::string>().size() < n["minLength"].get<std::size_t>()) return "`" + at + "` is empty";
  if (n.contains("minimum") && v.is_number() && v.get<double>() < n["minimum"].get<double>()) return "`" + at + "` is below " + n["minimum"].dump();
  if (n.contains("maximum") && v.is_number() && v.get<double>() > n["maximum"].get<double>()) return "`" + at + "` is above " + n["maximum"].dump();
  if (n.contains("oneOf")) {
    std::string last;
    Json consts = Json::array();
    for (const auto& o : n["oneOf"]) {
      if ((last = misfit(v, o, at)).empty()) return "";
      if (o.contains("const")) consts.push_back(o["const"]);
    }
    return consts.size() == n["oneOf"].size() ? "`" + at + "` is none of " + consts.dump() : last;
  }
  if (n.contains("properties") && v.is_object()) {
    for (auto it = v.begin(); it != v.end(); ++it) {
      if (!n["properties"].contains(it.key())) return "`" + at + "." + it.key() + "` is not one of its keys";
      if (auto m = misfit(it.value(), n["properties"][it.key()], at + "." + it.key()); !m.empty()) return m;
    }
    for (const auto& r : n.value("required", Json::array()))
      if (!v.contains(r.get<std::string>())) return "`" + at + "." + r.get<std::string>() + "` is required";
  }
  if (n.contains("items") && v.is_array()) {
    if (n.contains("minItems") && v.size() < n["minItems"].get<std::size_t>()) return "`" + at + "` has fewer than " + n["minItems"].dump() + " items";
    for (std::size_t i = 0; i < v.size(); ++i)
      if (auto m = misfit(v[i], n["items"], at + "[" + std::to_string(i) + "]"); !m.empty()) return m;
  }
  return "";
}
void check(const Json& v, const char* def, const std::string& at) {
  if (auto m = misfit(v, defs()[def], at); !m.empty()) throw Refused(m);
}
/** a look's keys over `base` (the defaults, or the look as it was): an object-valued key merged key by key, as the Studio's setLook spreads */
Json merged(Json base, const Json& patch, const Json& node) {
  const Json& n = resolved(node);
  for (auto it = patch.begin(); it != patch.end(); ++it) {
    const Json* p = n.contains("properties") && n["properties"].contains(it.key()) ? &n["properties"][it.key()] : nullptr;
    if (p && resolved(*p).contains("properties") && it.value().is_object() && base.contains(it.key()) && base[it.key()].is_object())
      base[it.key()] = merged(base[it.key()], it.value(), *p);
    else base[it.key()] = it.value();
  }
  return base;
}
Json defaults(const char* def) {
  Json d = Json::object();
  for (auto it = defs()[def]["properties"].begin(); it != defs()[def]["properties"].end(); ++it)
    if (it.value().contains("default")) d[it.key()] = it.value()["default"];
  return d;
}
std::string look_def(const std::string& kind) { return kind == "field" ? "look" : kind + "_look"; }

/** the forms of a field's value type (the Studio's FORMS): each with whether it draws in the scalar slot (else the vector slot); and the default slots */
struct Form { const char* id; bool scalar; };
std::vector<Form> forms_of(const std::string& value_type) {
  const std::vector<Form> div_curl{{"div", true}, {"curl", true}, {"div_tan", true}, {"div_3d", true}, {"div_curv", true}, {"div_2H", true}, {"curl_tan", true}, {"curl_3d", true}, {"curl_curv", true}};
  std::vector<Form> f;
  if (value_type == "scalar" || value_type == "real" || value_type == "integer") f = {{"f", true}};   // "scalar" the model's word, "real" the Studio's
  else if (value_type == "complex" || value_type == "vector3") {
    f = {{"abs", true}};
    f.insert(f.end(), div_curl.begin(), div_curl.end());
    f.insert(f.end(), {{"v", false}, {"Jv", false}});
  } else if (value_type == "quaternion") {
    f = {{"speed", true}, {"absq", true}, {"nx", true}, {"w", true}};
    f.insert(f.end(), div_curl.begin(), div_curl.end());
    f.insert(f.end(), {{"xt", false}, {"x", false}});
  }
  return f;
}
Json default_slots(const std::string& value_type) {
  if (value_type == "scalar" || value_type == "real" || value_type == "integer") return Json{{"scalar", "f"}, {"vector", nullptr}};
  if (value_type == "complex" || value_type == "vector3") return Json{{"scalar", "abs"}, {"vector", "v"}};
  if (value_type == "quaternion") return Json{{"scalar", "speed"}, {"vector", "xt"}};
  return Json{{"scalar", nullptr}, {"vector", nullptr}};
}
const Form* form_named(const std::vector<Form>& forms, const std::string& id) {
  for (const auto& f : forms) if (id == f.id) return &f;
  return nullptr;
}

}  // namespace

Json DisplayLayer::to_json() const {
  Json j{{"id", id}, {"shows", shows}, {"name", name}, {"visible", visible}, {"opacity", opacity}, {"mask", mask ? Json(*mask) : Json()},
              {"slots", slots}, {"looks", looks}, {"params", params}};
  if (made_by) j["made_by"] = *made_by;   // the provenance keys only when set (a layer showing a stored object as it is has none)
  if (!derived_from.empty()) j["derived_from"] = derived_from;
  if (group) j["group"] = *group;
  return j;
}

std::optional<bool> Session::display(const Operation& op, State& s) {
  static const std::vector<std::string> names{"add_display_layer", "remove_display_layer", "update_display_layer", "set_visible", "move_display_layer", "set_look",
                                              "set_slot", "set_active_display_layer"};
  const std::string& n = op.name;
  if (std::find(names.begin(), names.end(), n) == names.end()) return std::nullopt;
  const Json& a = op.arguments;
  auto at = [&](const std::string& id) {
    const auto it = std::find_if(s.display_layers.begin(), s.display_layers.end(), [&](const DisplayLayer& l) { return l.id == id; });
    if (it == s.display_layers.end()) throw Refused("no display layer " + id);
    return it;
  };
  auto of_class = [&](const Json& id, const char* table, const std::string& what) {
    if (!id.is_string()) throw Refused(what + " (an id) is required");
    const auto o = object(id.get<std::string>());
    if (!o || cl::schema::table_of(o->class_of()) != std::string(table)) throw Refused(id.get<std::string>() + " is no " + table + " in play or in the subjects open");
    return o;
  };
  // a field display layer's value type; "" while its object is pending (null: the copy computing it has not made it yet)
  auto value_type = [&](const DisplayLayer& l) { return l.shows["kind"] == "field" && l.shows["object"].is_string() ? object(l.shows["object"].get<std::string>())->row().value("value_type", std::string()) : std::string(); };
  auto pending = [&](const DisplayLayer& l) { return l.shows["kind"] == "field" && l.shows["object"].is_null(); };
  // a pending field's forms: every form (checked when its object is made); else its value type's
  auto forms_for = [&](const DisplayLayer& l) {
    if (!pending(l)) return forms_of(value_type(l));
    std::vector<Form> all;
    for (const char* vt : {"complex", "quaternion"}) for (const auto& f : forms_of(vt)) if (!form_named(all, f.id)) all.push_back(f);
    all.insert(all.begin(), Form{"f", true});
    return all;
  };
  // what a display layer shows, checked and written out whole: the object of its kind, or the manifold (grid, surface), or nothing (address, heading)
  auto shows_of = [&](const Json& given) {
    if (!given.is_object()) throw Refused("`shows` (an object: kind, object, manifold, level) is required");
    const Json w{{"kind", given.value("kind", Json())}, {"object", given.value("object", Json())}, {"manifold", given.value("manifold", Json())}, {"level", given.value("level", Json())}};
    for (auto it = given.begin(); it != given.end(); ++it) if (!w.contains(it.key())) throw Refused("`shows." + it.key() + "` is not one of its keys");
    if (auto m = misfit(w, defs()["display_layer"]["properties"]["shows"], "shows"); !m.empty()) throw Refused(m);
    const std::string kind = w["kind"];
    const bool takes_object = kind == "field" || kind == "selection" || kind == "labelling" || kind == "measurement", takes_manifold = kind == "grid" || kind == "surface";
    if (!takes_object && !w["object"].is_null()) throw Refused("a " + kind + " display layer shows no object");
    if (!takes_manifold && !w["manifold"].is_null()) throw Refused("a " + kind + " display layer takes no manifold");
    if (kind != "grid" && !w["level"].is_null()) throw Refused("only a grid display layer takes a level");
    // a field, selection or measurements display layer may show its object PENDING (null): the copy that computes it adds the layer first and sets
    // the object (update_display_layer `shows`) once it is made
    // a field, a labelling (an integer field into its lookup table) and a measurement (a field on a labelling's parts) show a field
    // (a labelling stored in the older form is a partition selection: either is shown)
    const bool shows_field = kind == "field" || kind == "measurement";
    if (takes_object && !w["object"].is_null()) {
      if (kind != "labelling") of_class(w["object"], shows_field ? "field" : "selection", "`shows.object`");
      else if (const auto o = w["object"].is_string() ? object(w["object"].get<std::string>()) : nullptr; !o || (o->class_of() != cl::Class::field && o->class_of() != cl::Class::selection))
        throw Refused(w["object"].dump() + " is no labelling in play or in the subjects open");
    }
    if (kind == "measurement" && w["object"].is_string()) {
      const auto f = std::dynamic_pointer_cast<cl::Field>(object(w["object"].get<std::string>()));
      bool on_parts = false;
      if (const Json factors = f ? f->property("factors") : Json(); factors.is_array())
        for (const auto& m : factors) on_parts = on_parts || (m.is_string() && (cl::is_lookup(m.get<std::string>()) || manifold(m.get<std::string>(), s)->property("lookup") == true));
      if (!on_parts) throw Refused("a measurement display layer shows a field on a labelling's parts; '" + (f ? f->name() : w["object"].get<std::string>()) + "' is not one");
    }
    if (takes_manifold) {
      if (!w["manifold"].is_string()) throw Refused("`shows.manifold` (an id) is required");
      manifold(w["manifold"].get<std::string>(), s);
    }
    return w;
  };
  // made_by (text or null), derived_from (display layers' ids), group (a group display layer's id or null), each only when given
  auto provenance = [&](DisplayLayer& l, const Json& a) {
    if (a.contains("made_by")) {
      if (!a["made_by"].is_null() && !a["made_by"].is_string()) throw Refused("`made_by` is text or null");
      l.made_by = a["made_by"].is_null() ? std::nullopt : std::optional<std::string>(a["made_by"].get<std::string>());
    }
    if (a.contains("derived_from")) {
      if (!a["derived_from"].is_array()) throw Refused("`derived_from` is a list of display layers' ids");
      std::vector<std::string> ids;
      for (const auto& x : a["derived_from"]) {
        if (!x.is_string()) throw Refused("`derived_from` is a list of display layers' ids");
        if (std::none_of(s.display_layers.begin(), s.display_layers.end(), [&](const DisplayLayer& d) { return d.id == x.get<std::string>(); }))
          throw Refused("`derived_from` names " + x.get<std::string>() + ", no display layer");
        ids.push_back(x);
      }
      l.derived_from = std::move(ids);
    }
    if (a.contains("group")) {
      if (a["group"].is_null()) { l.group.reset(); return; }
      if (!a["group"].is_string()) throw Refused("`group` is a group display layer's id or null");
      const std::string g = a["group"];
      const auto it = std::find_if(s.display_layers.begin(), s.display_layers.end(), [&](const DisplayLayer& d) { return d.id == g; });
      if (it == s.display_layers.end() || it->shows["kind"] != "group") throw Refused("`group` names " + g + ", no group display layer");
      if (g == l.id) throw Refused("a group is not its own member");
      l.group = g;
    }
  };
  auto set_look = [&](DisplayLayer& l, const std::string& form, const Json& keys) {
    const std::string kind = l.shows["kind"], def = look_def(kind);
    if (!keys.is_object()) throw Refused("a look is an object of its keys");
    if (kind == "field") {
      if (!form_named(forms_for(l), form)) throw Refused("'" + form + "' is no form of a " + value_type(l) + " field");
    } else if (!form.empty()) throw Refused("a " + kind + " display layer has one look (no form)");
    const Json look = merged(l.looks.contains(form) ? l.looks[form] : defaults(def.c_str()), keys, defs()[def]);
    check(look, def.c_str(), "look");
    l.looks[form] = look;
  };
  auto set_slot = [&](DisplayLayer& l, const std::string& slot, const Json& form) {
    if (l.shows["kind"] != "field") throw Refused("only a field display layer has slots");
    if (slot != "scalar" && slot != "vector") throw Refused("the slot is scalar or vector, not '" + slot + "'");
    if (!form.is_null()) {
      if (!form.is_string()) throw Refused("a slot's form is a form's id or null");
      const auto forms = forms_for(l);
      const Form* f = form_named(forms, form.get<std::string>());
      if (!f) throw Refused("'" + form.get<std::string>() + "' is no form of a " + value_type(l) + " field");
      if (f->scalar != (slot == "scalar")) throw Refused("'" + form.get<std::string>() + "' draws in the " + (f->scalar ? "scalar" : "vector") + " slot");
    }
    l.slots[slot] = form;
  };
  auto opacity_of = [&](const Json& v) {
    if (!v.is_number() || v.get<double>() < 0 || v.get<double>() > 1) throw Refused("`opacity` is a number from 0 to 1");
    return v.get<double>();
  };
  auto mask_of = [&](const Json& v) -> std::optional<std::string> {
    if (v.is_null()) return std::nullopt;
    of_class(v, "selection", "`mask`");
    return v.get<std::string>();
  };

  if (n == "add_display_layer") {
    DisplayLayer l;
    l.id = text_of(a, "id");
    for (const auto& x : s.display_layers) if (x.id == l.id) throw Refused("id " + l.id + " is a display layer already");
    l.shows = shows_of(a.value("shows", Json()));
    const std::string kind = l.shows["kind"];
    l.name = a.contains("name") && a["name"].is_string() ? a["name"].get<std::string>()
             : l.shows["object"].is_string() ? object(l.shows["object"].get<std::string>())->name() : kind;
    if (a.contains("visible")) { if (!a["visible"].is_boolean()) throw Refused("`visible` is true or false"); l.visible = a["visible"]; }
    if (a.contains("opacity")) l.opacity = opacity_of(a["opacity"]);
    if (a.contains("mask")) l.mask = mask_of(a["mask"]);
    if (kind == "field") l.slots = default_slots(value_type(l));
    if (a.contains("slots") && !a["slots"].is_null()) {
      if (!a["slots"].is_object()) throw Refused("`slots` is {scalar, vector}");
      for (auto it = a["slots"].begin(); it != a["slots"].end(); ++it) set_slot(l, it.key(), it.value());
    }
    if (kind != "field") set_look(l, "", Json::object());   // every other kind starts with its one look at the defaults
    if (a.contains("looks") && !a["looks"].is_null()) {
      if (!a["looks"].is_object()) throw Refused("`looks` is an object: form id (\"\" for a kind with one look) -> its keys");
      for (auto it = a["looks"].begin(); it != a["looks"].end(); ++it) set_look(l, it.key(), it.value());
    }
    if (a.contains("params") && !a["params"].is_null()) { if (!a["params"].is_object()) throw Refused("`params` is an object"); l.params = a["params"]; }
    provenance(l, a);
    const auto index = whole_of(a, "index").value_or(static_cast<std::int64_t>(s.display_layers.size()));
    if (index < 0 || index > static_cast<std::int64_t>(s.display_layers.size())) throw Refused("index " + std::to_string(index) + " is outside 0.." + std::to_string(s.display_layers.size()));
    s.display_layers.insert(s.display_layers.begin() + index, l);
    s.active_display_layer = l.id;   // a new display layer becomes the active one (the Studio's addLayer)
    return true;
  }
  if (n == "remove_display_layer") {
    const auto it = at(text_of(a, "id"));
    const std::string id = it->id;
    s.display_layers.erase(it);
    for (auto& d : s.display_layers) {   // what named it: a removed group's members go to the top level; a removed source leaves the derived list
      if (d.group == id) d.group.reset();
      d.derived_from.erase(std::remove(d.derived_from.begin(), d.derived_from.end(), id), d.derived_from.end());
    }
    if (s.active_display_layer == id) s.active_display_layer = s.display_layers.empty() ? std::nullopt : std::optional<std::string>(s.display_layers.front().id);
    return true;
  }
  if (n == "update_display_layer") {
    auto it = at(text_of(a, "id"));
    bool any = false;
    for (auto k = a.begin(); k != a.end(); ++k) {
      if (k.key() == "id") continue;
      any = true;
      if (k.key() == "name") { if (!k.value().is_string()) throw Refused("`name` is text"); it->name = k.value(); }
      else if (k.key() == "opacity") it->opacity = opacity_of(k.value());
      else if (k.key() == "mask") it->mask = mask_of(k.value());
      else if (k.key() == "made_by" || k.key() == "derived_from" || k.key() == "group") provenance(*it, Json{{k.key(), k.value()}});
      else if (k.key() == "params") { if (!k.value().is_object()) throw Refused("`params` is an object"); it->params = k.value(); }   // replaced whole (a tool's edit)
      else if (k.key() == "shows") {
        const Json w = shows_of(k.value());
        if (w["kind"] != it->shows["kind"]) throw Refused("a display layer's kind does not change (" + it->shows["kind"].get<std::string>() + "): add another display layer");
        const std::string was = value_type(*it);
        it->shows = w;
        if (pending(*it)) continue;   // pending again: its slots and looks stay (checked when the object is made)
        if (was.empty() && it->shows["kind"] == "field") {   // a pending field made: the slots and looks its type has kept, the others its defaults / dropped
          const auto forms = forms_of(value_type(*it));
          const Json fallback = default_slots(value_type(*it));
          for (const char* slot : {"scalar", "vector"}) {
            const Json& f = it->slots[slot];
            const Form* x = f.is_string() ? form_named(forms, f.get<std::string>()) : nullptr;
            if (!f.is_null() && (!x || x->scalar != (std::string(slot) == "scalar"))) it->slots[slot] = fallback[slot];
          }
          for (auto l = it->looks.begin(); l != it->looks.end();) l = form_named(forms, l.key()) ? std::next(l) : it->looks.erase(l);
          continue;
        }
        if (!was.empty() && value_type(*it) != was) {   // another field of another value type: the slots its type's defaults, the looks of forms it lacks dropped
          it->slots = default_slots(value_type(*it));
          const auto forms = forms_of(value_type(*it));
          for (auto l = it->looks.begin(); l != it->looks.end();) l = form_named(forms, l.key()) ? std::next(l) : it->looks.erase(l);
        }
      } else throw Refused("`" + k.key() + "` is not changed by update_display_layer (name, opacity, mask, shows, params, made_by, derived_from, group; set_visible, set_look, set_slot, move_display_layer)");
    }
    if (!any) throw Refused("nothing to change");
    return true;
  }
  if (n == "set_visible") {
    if (!a.contains("visible") || !a["visible"].is_boolean()) throw Refused("`visible` (true or false) is required");
    at(text_of(a, "id"))->visible = a["visible"];
    return true;
  }
  if (n == "move_display_layer") {
    const auto it = at(text_of(a, "id"));
    const auto index = whole_of(a, "index");
    if (!index || *index < 0 || *index >= static_cast<std::int64_t>(s.display_layers.size()))
      throw Refused("`index` is a place in 0.." + std::to_string(s.display_layers.size() - 1));
    DisplayLayer l = *it;
    s.display_layers.erase(it);
    s.display_layers.insert(s.display_layers.begin() + *index, std::move(l));
    return true;
  }
  if (n == "set_look") {
    const std::string form = a.contains("form") && a["form"].is_string() ? a["form"].get<std::string>() : "";
    set_look(*at(text_of(a, "id")), form, a.value("look", Json()));
    return true;
  }
  if (n == "set_slot") {
    set_slot(*at(text_of(a, "id")), text_of(a, "slot"), a.value("form", Json()));
    return true;
  }
  if (n == "set_active_display_layer") {   // not undoable (the Studio's selectLayer dispatches without history); undo restores it with the rest
    if (!a.contains("id") || a["id"].is_null()) { s.active_display_layer.reset(); return false; }
    s.active_display_layer = at(text_of(a, "id"))->id;
    return false;
  }
  return std::nullopt;   // unreachable: every name above is handled
}

Json Session::state_json() const {
  const State& s = state_;
  Json subjects = Json::array(), objects = Json::array();
  for (const auto& o : s.subjects) subjects.push_back(Json{{"id", o.subject->id()}, {"name", o.subject->name()}, {"dataset", o.dataset}});
  for (const auto& id : s.order) {
    const auto& p = s.objects.at(id);
    const Json m = p->row().value("manifold_id", Json());
    objects.push_back(Json{{"id", id}, {"class", cl::schema::table_of(p->class_of())}, {"name", p->name()}, {"stored", p->stored()}, {"manifold", m}});
  }
  Json address;
  if (s.address) {
    const Address& a = *s.address;
    address = Json{{"manifold", a.manifold}, {"subject", a.subject}, {"space_level", a.space_level}, {"space_cell", a.space_cell}, {"vertex", a.vertex},
                   {"time_level", a.time_level}, {"time_cell", a.time_cell < 0 ? Json() : Json(a.time_cell)}, {"sample", a.sample},
                   {"heading", a.heading}, {"preset", a.preset}, {"preset_field", a.preset_field.empty() ? Json() : Json(a.preset_field)}, {"preset_threshold", a.preset_threshold}};
  }
  Json display_layers = Json::array();
  for (const auto& l : s.display_layers) display_layers.push_back(l.to_json());
  auto span = [](const std::optional<std::pair<double, double>>& p) { return p ? Json::array({p->first, p->second}) : Json(); };
  return Json{{"origin", origin_},
              {"grid_mode", Json{{"kind", grid_mode_.kind}, {"ratio", grid_mode_.ratio}, {"grid_cell_vertices", grid_mode_.grid_cell_vertices}, {"grid_cell_samples", grid_mode_.grid_cell_samples}}},
              {"subjects", subjects},
              {"objects", objects},
              {"made", s.made},
              {"selections", s.selections},
              {"active_selection", s.active_selection ? Json(*s.active_selection) : Json()},
              {"address", address},
              {"clock", Json{{"time", s.clock.time}, {"playing", s.clock.playing}, {"rate", s.clock.rate}, {"loop", s.clock.loop}, {"span", span(s.clock.span)}, {"clip_span", span(s.clock.clip_span)}}},
              {"undo", static_cast<std::int64_t>(past_.size())},
              {"redo", static_cast<std::int64_t>(future_.size())},
              {"steps", steps_},
              {"display_layers", display_layers},
              {"active_display_layer", s.active_display_layer ? Json(*s.active_display_layer) : Json()}};
}

Json Session::trace_geodesic(double length) {
  if (!state_.address) throw std::invalid_argument("no address yet");
  const Address& a = *state_.address;
  const auto sf = surface_of(*joint(a.manifold, state_));
  if (!sf) throw std::invalid_argument("a geodesic is traced on a surface");
  const auto nav = navigation(sf);
  const auto arrays = geometry::surfaceArrays(nav->positions().data(), static_cast<int>(nav->vertices()), nav->faces().data(), static_cast<int>(nav->faces().size() / 3),
                                              geometry::intrinsicOptions(false));
  return path_json(geometry::query::traceGeodesic(arrays, static_cast<int>(a.vertex), nav->direction(a.vertex, a.heading), length));
}
Json Session::trace_field(int steps, int sense) {
  if (!state_.address) throw std::invalid_argument("no address yet");
  const Address& a = *state_.address;
  if (a.preset != "field") throw std::invalid_argument("the preset is " + a.preset + ": a field is followed under the field preset");
  const auto sf = surface_of(*joint(a.manifold, state_));
  const auto nav = navigation(sf);
  const FieldTrace t = follow_field(*nav, a.vertex, *field_values(a.preset_field, "", 3, nav->vertices(), state_), a.preset_threshold, steps, sense);
  return Json{{"vertices", t.vertices}, {"stopped", t.stopped}};
}
Json Session::shortest_path(std::int64_t to) {
  if (!state_.address) throw std::invalid_argument("no address yet");
  const Address& a = *state_.address;
  const auto graph = std::dynamic_pointer_cast<const g::GraphGrid>(joint(a.manifold, state_)->spacePtr());
  if (!graph) throw std::invalid_argument("a shortest path is a graph manifold's straight line (on a surface: trace_geodesic)");
  if (to < 0 || to >= graph->elements()) throw std::invalid_argument("vertex " + std::to_string(to) + " is not one of the " + std::to_string(graph->elements()));
  return Json{{"vertices", graph_navigation(graph)->shortest_path(a.vertex, to)}};
}

void Session::put_made(std::shared_ptr<cl::Instance> made) {
  if (!made) throw std::invalid_argument("put_made: no object");
  if (made->stored()) throw std::invalid_argument("put_made: " + made->name() + " is stored already");
  if (!std::dynamic_pointer_cast<cl::Node>(made)) throw std::invalid_argument("put_made: a made manifold, field, selection, operator or measurements");
  const Json plan = device_plan();
  if (made_objects_.count(made->id())) return;   // put already: counted once
  for (const auto& [device, bytes] : on_devices(*std::dynamic_pointer_cast<cl::Node>(made))) {
    const auto budget = device_budgets_.find(device);
    if (budget == device_budgets_.end()) continue;
    const std::int64_t resident = plan.contains(device) ? plan[device]["resident"].get<std::int64_t>() : 0;
    if (resident + bytes > budget->second)
      throw std::invalid_argument("put_made: " + made->name() + " holds " + std::to_string(bytes) + " bytes on " + device + ", which holds " + std::to_string(resident) +
                                  " of its budget of " + std::to_string(budget->second) + ": over budget");
  }
  made_objects_[made->id()] = std::move(made);
}

std::vector<std::shared_ptr<cl::Instance>> Session::open_file(const std::filesystem::path& path) {
  std::vector<std::shared_ptr<cl::Node>> opened;
  bool one = false;
  try {
    cl::read_object_attributes(path);
    one = true;
  } catch (const io::Error&) {   // no object file: a folder of them
  }
  if (one) {
    opened.push_back(cl::open_object(path));
  } else {
    const auto folder = cl::ObjectFolder::open(path);
    for (const auto& row : folder->rows()) opened.push_back(folder->open_object(row["id"].get<std::string>()));
  }
  std::vector<std::shared_ptr<cl::Instance>> out;
  std::set<std::string> seen;
  std::function<void(const std::shared_ptr<cl::Instance>&)> put = [&](const std::shared_ptr<cl::Instance>& o) {
    if (!o || !seen.insert(o->id()).second) return;
    std::vector<std::string> relations;   // what it relates to, first
    if (o->class_of() == cl::Class::field || o->class_of() == cl::Class::selection) relations = {"manifold"};
    if (o->class_of() == cl::Class::operator_) relations = {"from_manifold", "to_manifold"};
    for (const auto& rel : relations) {
      const cl::Related r = o->relation(rel);
      if (const auto* m = std::get_if<std::shared_ptr<cl::Manifold>>(&r)) put(*m);
    }
    put_made(o);
    out.push_back(o);
  };
  for (const auto& o : opened) put(o);
  return out;
}

void Session::set_device_budget(const std::string& device, std::optional<std::int64_t> bytes) {
  if (!bytes) { device_budgets_.erase(device); return; }
  if (*bytes < 0) throw std::invalid_argument("a device budget of " + std::to_string(*bytes) + " bytes");
  const Json plan = device_plan();
  const std::int64_t resident = plan.contains(device) ? plan[device]["resident"].get<std::int64_t>() : 0;
  if (resident > *bytes) throw std::invalid_argument(device + " holds " + std::to_string(resident) + " bytes of made objects: a budget of " + std::to_string(*bytes) + " is over budget");
  device_budgets_[device] = *bytes;
}

void Session::set_engine(const std::string& device, Engine engine) {
  if (engine) engines_[device] = std::move(engine);
  else engines_.erase(device);
}

Json Session::admit_run(const std::string& device, const Json& description) const {
  if (!description.contains("bytes") || !description["bytes"].contains("peak")) throw std::invalid_argument("admit_run: a description (its bytes)");
  // SPARSE AND GEOMETRY OPERATIONS RUN ON THE CPU: they are procured (made and stored) by nxr-neuro before a run is compiled; a GPU engine gets only
  // dense and spectral forms
  if (device != "cpu")
    for (const auto& op : description.value("operators", Json::array()))
      if (op.value("cpu_only", false) || op.value("form", std::string()) == "sparse")
        throw std::invalid_argument("admit_run: '" + op.value("name", op.value("id", std::string())) + "' is a sparse operator: it runs on the CPU (device cpu), not on " + device +
                                    "; a GPU run reads what the CPU made from it (its eigenmodes, a dense or spectral form)");
  const std::int64_t peak = description["bytes"]["peak"].get<std::int64_t>();
  const Json plan = device_plan();
  const std::int64_t resident = plan.contains(device) ? plan[device]["resident"].get<std::int64_t>() : 0;
  const auto budget = device_budgets_.find(device);
  if (budget != device_budgets_.end() && resident + peak > budget->second)
    throw std::invalid_argument("admit_run: the run takes " + std::to_string(peak) + " bytes on " + device + ", which holds " + std::to_string(resident) + " of its budget of " +
                                std::to_string(budget->second) + ": over budget");
  return Json{{"device", device}, {"resident", resident}, {"budget", budget == device_budgets_.end() ? Json() : Json(budget->second)}, {"peak", peak}};
}

Json Session::device_plan() const {
  Json plan = Json::object();
  for (const auto& [device, budget] : device_budgets_) plan[device] = {{"resident", 0}, {"budget", budget}, {"objects", Json::object()}};
  std::vector<std::pair<std::string, std::shared_ptr<cl::Node>>> nodes;
  for (const auto& [id, made] : made_objects_) if (auto node = std::dynamic_pointer_cast<cl::Node>(made)) nodes.emplace_back(id, std::move(node));
  for (const auto& [id, node] : held_) nodes.emplace_back(id, node);   // stored objects whose arrays a replica holds on a device (Replica::hold)
  for (const auto& [id, node] : nodes) {
    for (const auto& [device, bytes] : on_devices(*node)) {
      if (!plan.contains(device)) plan[device] = {{"resident", 0}, {"budget", nullptr}, {"objects", Json::object()}};
      plan[device]["resident"] = plan[device]["resident"].get<std::int64_t>() + bytes;
      plan[device]["objects"][id] = bytes;
    }
  }
  return plan;
}

namespace {
io::task::ArrayInput memory_input(const cl::ArraySource& src, const std::string& name) {   // the bytes io writes (a write is a copy anyway)
  const std::string dt = src.dtype();
  if (dt == "complex64" || dt == "complex128") {   // io stores a complex value as its two parts, a last axis [.., 2] of reals: the same bytes
    auto shape = src.shape();
    shape.push_back(2);
    return io::task::ArrayInput::memory(name + ".npy", dt == "complex64" ? "float32" : "float64", shape, src.read());
  }
  return io::task::ArrayInput::memory(name + ".npy", dt, src.shape(), src.read());
}
std::vector<std::int64_t> integers_of(const cl::ArraySource& src) {
  const auto bytes = src.read();
  std::vector<std::int64_t> out(static_cast<std::size_t>(src.size()));
  for (std::size_t k = 0; k < out.size(); ++k) {
    if (src.dtype() == "int64") std::memcpy(&out[k], bytes.data() + 8 * k, 8);
    else { std::int32_t v; std::memcpy(&v, bytes.data() + 4 * k, 4); out[k] = v; }
  }
  return out;
}
}  // namespace

std::vector<std::string> Session::keep_made(const std::shared_ptr<cl::Instance>& made) {
  std::vector<std::string> ids;   // what it needs first (a product's made factors, a made field's made manifold ...), then itself
  if (!made || made->stored()) return ids;
  auto first = [&](const cl::Related& r) {
    std::visit([&](const auto& p) {
      if constexpr (std::is_convertible_v<decltype(p), std::shared_ptr<cl::Instance>>) for (auto& id : keep_made(p)) ids.push_back(id);
    }, r);
  };
  if (const auto m = std::dynamic_pointer_cast<cl::Manifold>(made)) {
    if (const auto by = m->made_by()) for (const auto& f : by->of) for (auto& id : keep_made(f)) ids.push_back(id);
  } else if (std::dynamic_pointer_cast<cl::Field>(made) || std::dynamic_pointer_cast<cl::Selection>(made)) {
    first(made->relation("manifold"));
  } else if (std::dynamic_pointer_cast<cl::Operator>(made)) {
    first(made->relation("from_manifold"));
    first(made->relation("to_manifold"));
  }
  const auto node = std::dynamic_pointer_cast<cl::Node>(made);
  for (const auto& name : node->array_names())   // its device sources kept until the session releases it (a display layer may draw them)
    if (const auto src = node->array(name); !src->device().empty()) copied_from_device_[made->id()].push_back(src);
  node->copy_down();   // a device buffer read to RAM once: the store writes those bytes and the copies are sent them (no second readback)
  Kept k{cl::Subject::describe(*made), {}};
  for (const auto& name : node->array_names()) k.arrays[name] = node->array(name);
  kept_.emplace(made->id(), std::move(k));
  ids.push_back(made->id());
  std::vector<std::string> once;   // a factor named twice is kept once
  for (auto& id : ids) if (std::find(once.begin(), once.end(), id) == once.end()) once.push_back(id);
  return once;
}

void Session::free_device_arrays(const cl::Instance& made) {
  if (const auto* node = dynamic_cast<const cl::Node*>(&made); node && !made.stored())
    for (const auto& name : node->array_names()) cl::release_device(*node->array(name));
  if (const auto it = copied_from_device_.find(made.id()); it != copied_from_device_.end()) {
    for (const auto& src : it->second) cl::release_device(*src);
    copied_from_device_.erase(it);
  }
}

void Session::store_made(const std::shared_ptr<cl::Instance>& made, const std::shared_ptr<cl::Subject>& subject, const std::string& name, const Json& options) {
  const auto node = std::dynamic_pointer_cast<cl::Node>(made);
  if (made->stored()) {
    if (node->holder()->id() != subject->id()) throw Refused("'" + made->name() + "' is stored in " + node->holder()->name() + ", not in " + subject->name());
    return;
  }
  const std::string folder = subject->dataset_instance()->folder().string();
  const std::string stored_as = name.empty() ? stored_name(made->name()) : name;
  io::task::HandleScope use(writer_);
  // REPLACE (the store's `replace`, true): the subject's node of this class and name is deleted first (io's `delete subject --node CLASS:NAME`), so the made object takes
  // its name; refused when other stored nodes use that node (io names them), and nothing is deleted then. Without it a taken name is refused by the writer.
  const bool replace = options.is_object() && options.value("replace", false);
  if (replace && !following()) {
    const char* cls = std::dynamic_pointer_cast<cl::Manifold>(made) ? "manifold" : std::dynamic_pointer_cast<cl::Field>(made) ? "field"
                    : std::dynamic_pointer_cast<cl::Selection>(made) ? "selection" : "operator";
    io::task::DeleteSubjectRequest rq;
    rq.dataset = folder; rq.subject = subject->name(); rq.node = std::string(cls) + ":" + stored_as; rq.created_by = "nxr-neuro session";
    try { io::task::delete_subject(rq); }
    catch (const io::Error& e) { if (e.code() != io::code::no_such_row) throw; }   // nothing of that name: nothing to replace
  }
  const Json carried = replace ? Json{{"replace", true}} : Json::object();   // what a field's manifold, stored first, is stored with
  if (derivations_.made(made->id())) {
    // MADE BY A PIPELINE AND HELD: kept with its derivation (and the derivations of what it names that a pipeline made), as the pipeline keeps its outputs,
    // so that a later run finds it by its derivation; a field's manifold stored first
    if (const auto f = std::dynamic_pointer_cast<cl::Field>(made))
      store_made(std::get<std::shared_ptr<cl::Manifold>>(f->relation("manifold")), subject, "", carried);
    if (!following()) keep_made_with_derivation(subject, stored_as, made, "nxr-neuro session", derivations_);
    if (const auto m = std::dynamic_pointer_cast<cl::Manifold>(made)) subject->adopt(m);
    else if (const auto f = std::dynamic_pointer_cast<cl::Field>(made)) subject->adopt(f);
    else if (const auto o = std::dynamic_pointer_cast<cl::Operator>(made)) subject->adopt(o);
    else subject->adopt(std::dynamic_pointer_cast<cl::Selection>(made));
    return;
  }
  if (const auto m = std::dynamic_pointer_cast<cl::Manifold>(made)) {
    if (const auto by = m->made_by()) {   // a product: its factors first
      for (const auto& f : by->of)   // every stored factor checked before anything is written
        if (f->stored() && std::dynamic_pointer_cast<cl::Node>(f)->holder()->id() != subject->id())
          throw Refused("'" + f->name() + "' is stored in " + std::dynamic_pointer_cast<cl::Node>(f)->holder()->name() + ", not in " + subject->name());
      io::task::AddProductRequest rq;
      for (const auto& f : by->of) { store_made(f, subject, ""); rq.factors.push_back(f->id()); }
      rq.dataset = folder; rq.subject = subject->name(); rq.name = stored_as; rq.id = m->id(); rq.created_by = "nxr-neuro session";
      if (!following()) io::task::add_product(rq);
    } else if (m->kind() == std::optional<std::string>("line")) {
      const Json dims = m->property("dimensions");
      io::task::AddLineRequest rq;
      rq.dataset = folder; rq.subject = subject->name(); rq.name = stored_as; rq.id = m->id(); rq.created_by = "nxr-neuro session";
      rq.n = m->property("n_vertices").get<std::int64_t>();
      rq.spacing = m->property("spacing").get<double>();
      rq.origin = m->property("origin").get<double>();
      rq.unit = m->property("unit").is_string() ? m->property("unit").get<std::string>() : std::string();
      rq.dimension = dims.is_array() && !dims.empty() && dims[0]["name"].is_string() ? dims[0]["name"].get<std::string>() : std::string("time");
      if (!following()) io::task::add_line(rq);
    } else if (m->kind() == std::optional<std::string>("surface")) {
      io::task::AddSurfaceRequest rq;
      rq.dataset = folder; rq.subject = subject->name(); rq.name = stored_as; rq.id = m->id(); rq.created_by = "nxr-neuro session";
      rq.vertices = memory_input(*m->array("positions"), "positions");
      rq.faces = memory_input(*m->array("faces"), "faces");
      // the store's options for a surface (the store operation's arguments, as `add surface` takes them): primary, left_vertices, by; its registration
      // SPHERE (a made surface put in this copy, by id: its positions, vertex for vertex) and its parcellations (atlas_codes: an array put in this copy
      // by id, [atlases x n] row by row; atlases: their list {family, levels, colours})
      rq.primary = options.value("primary", false);
      rq.no_primary = !rq.primary;
      if (options.contains("left_vertices") && options["left_vertices"].is_number_integer()) rq.left_vertices = options["left_vertices"].get<std::int64_t>();
      if (options.contains("by") && options["by"].is_string()) rq.by = options["by"].get<std::string>();
      const std::int64_t n = m->array("positions")->shape().front();
      if (options.contains("sphere") && options["sphere"].is_string()) {
        const auto it = made_objects_.find(options["sphere"].get<std::string>());
        const auto sphere = it == made_objects_.end() ? nullptr : std::dynamic_pointer_cast<cl::Manifold>(it->second);
        if (!sphere || !sphere->array("positions") || sphere->array("positions")->shape().front() != n)
          throw Refused("the sphere of '" + m->name() + "' must be a made surface put in this copy with its " + std::to_string(n) + " vertices");
        rq.sphere = memory_input(*sphere->array("positions"), "sphere");
      }
      if (options.contains("atlas_codes") && options["atlas_codes"].is_string()) {
        const auto it = arrays_.find(options["atlas_codes"].get<std::string>());
        if (it == arrays_.end() || n == 0 || it->second.size() % static_cast<std::size_t>(n) != 0 || !options.contains("atlases"))
          throw Refused("the atlas codes of '" + m->name() + "' must be an array put in this copy, [atlases x " + std::to_string(n) + "], with `atlases`");
        std::vector<std::uint8_t> bytes(it->second.size() * sizeof(std::int32_t));
        for (std::size_t k = 0; k < it->second.size(); ++k) {
          const auto v = static_cast<std::int32_t>(it->second[k]);
          std::memcpy(bytes.data() + 4 * k, &v, 4);
        }
        rq.atlas_codes = io::task::ArrayInput::memory("atlas_codes.npy", "int32", {static_cast<std::int64_t>(it->second.size()) / n, n}, std::move(bytes));
        rq.atlases = options["atlases"].is_string() ? options["atlases"].get<std::string>() : options["atlases"].dump();
      }
      if (const Json cs = m->property("coordinate_system"); cs.is_object()) rq.coordinate_system = cs.value("name", std::string());   // its frame, by name
      else throw Refused("'" + m->name() + "' states no coordinate system: a stored surface lies in one, and none is assumed for it (the subject's reference frame may count in another unit than its positions): make it with its coordinate_system {name, unit}");   // never the reference frame, silently (#413)
      // `producer`: what the maker says of how it was made (a JSON object, as text), added to the surface's producer record, as a field's is
      if (options.contains("producer") && options["producer"].is_string()) rq.producer = options["producer"].get<std::string>();
      if (const Json sphere = m->property("sphere"); sphere.is_object()) {   // a round sphere, as its maker found it, kept in the producer (read back as `sphere`)
        Json producer = rq.producer ? Json::parse(*rq.producer, nullptr, false) : Json::object();
        if (!producer.is_object()) throw Refused("the producer of '" + m->name() + "' is a JSON object ({...})");
        producer["sphere"] = sphere;
        rq.producer = producer.dump();
      }
      if (m->property("intrinsic") == Json(true)) {   // an intrinsic triangulation, kept in the producer (read back as `intrinsic`)
        Json producer = rq.producer ? Json::parse(*rq.producer, nullptr, false) : Json::object();
        if (!producer.is_object()) throw Refused("the producer of '" + m->name() + "' is a JSON object ({...})");
        producer["intrinsic"] = true;
        rq.producer = producer.dump();
      }
      if (!following()) io::task::add_surface(rq);
    } else if (m->kind() == std::optional<std::string>("points")) {
      io::task::AddPointsRequest rq;
      rq.dataset = folder; rq.subject = subject->name(); rq.name = stored_as; rq.id = m->id(); rq.created_by = "nxr-neuro session";
      rq.positions = memory_input(*m->array("positions"), "positions");
      if (const Json cs = m->property("coordinate_system"); cs.is_object()) rq.coordinate_system = cs.value("name", std::string());
      else throw Refused("'" + m->name() + "' states no coordinate system: stored points lie in one, and none is assumed for them (the subject's reference frame may count in another unit than their positions): make them with their coordinate_system {name, unit}");   // (#413)
      if (!following()) io::task::add_points(rq);
    } else if (cl::is_lattice_volume(*m)) {
      io::task::AddVolumeRequest rq;
      rq.dataset = folder; rq.subject = subject->name(); rq.name = stored_as; rq.id = m->id(); rq.created_by = "nxr-neuro session";
      rq.shape = m->property("shape").get<std::vector<std::int64_t>>();
      rq.axes = m->property("axes").get<std::vector<std::string>>();
      for (const auto& row : m->property("voxel_to_mm")) for (const auto& x : row) rq.voxel_to_mm_values.push_back(x.get<double>());   // 4 x 4, row by row
      if (const Json cs = m->property("coordinate_system"); cs.is_object() && cs.value("name", Json()).is_string()) rq.coordinate_system = cs["name"].get<std::string>();
      if (!following()) {
        io::task::add_volume(rq);
        // and its placement (the torsor field of its positions: its axes and voxel-to-mm transform) kept in the object store with it, so the store
        // answers what it is (a volume, its shape and transform) to any process, as a pipeline's kept volume does; without it a store that names the
        // volume (an operator kept there) holds only its cell counts, which read as a tetrahedral mesh
        if (std::vector<io::ObjectRecord> placed = cl::placement_records(m->id()); !placed.empty()) {
          io::task::KeepObjectRequest pq;
          pq.dataset = folder; pq.subject = subject->name(); pq.name = stored_as + " placement"; pq.id = placed.back().id(); pq.created_by = "nxr-neuro session";
          pq.records = std::move(placed);
          io::task::keep_object(pq);
        }
      }
    } else {
      throw Refused("'" + m->name() + "': a made line, surface, points, volume or product is stored, not a " + m->kind().value_or("manifold of no kind"));
    }
    subject->adopt(m);
    return;
  }
  if (const auto sl = std::dynamic_pointer_cast<cl::Selection>(made)) {   // a made selection: its manifold first, then its one array by its type
    const auto on = std::get<std::shared_ptr<cl::Manifold>>(sl->relation("manifold"));
    store_made(on, subject, "");
    if (sl->row().value("cell", std::string("0")) != "0") throw Refused("'" + sl->name() + "' selects cells of rank " + sl->row().value("cell", std::string()) + ": a stored selection is of vertices");
    io::task::AddSelectionRequest rq;
    rq.dataset = folder; rq.subject = subject->name(); rq.name = stored_as; rq.id = sl->id(); rq.created_by = "nxr-neuro session";
    rq.manifold = on->id();
    rq.type = sl->row().value("type", std::string());
    const auto values = sl->array("values");
    if (rq.type == "indices") rq.indices = memory_input(*values, "indices");
    else if (rq.type == "spans") rq.spans = memory_input(*values, "spans");
    else if (rq.type == "partition") rq.members = memory_input(*values, "members");
    else throw Refused("'" + sl->name() + "' is a " + rq.type + " selection: made cells, labellings and spans are stored");
    const Json names = sl->property("names");
    if (names.is_array()) rq.entries = names.get<std::vector<std::string>>();
    if (!following()) io::task::add_selection(rq);
    subject->adopt(sl);
    return;
  }
  if (const auto op = std::dynamic_pointer_cast<cl::Operator>(made)) {   // a made operator: its two manifolds first
    if (op->modes()) throw Refused("'" + op->name() + "' is the synthesis or analysis of stored eigenmodes: it is read from them, never stored");
    if (op->row().value("layout", std::string()) == "transition") throw Refused("'" + op->name() + "' is a transition between two volumes' millimetres: storing one is not built yet (a stored transition names two coordinate systems of the subject)");
    const auto from = std::get<std::shared_ptr<cl::Manifold>>(op->relation("from_manifold")), to = std::get<std::shared_ptr<cl::Manifold>>(op->relation("to_manifold"));
    store_made(from, subject, "");
    store_made(to, subject, "");
    if (op->row().value("layout", std::string()) == "function") {   // AN OPERATOR OF A DECLARED FORM: kept straight in the object store, its numbers and its arrays by role
      io::task::KeepObjectRequest rq;
      rq.dataset = folder; rq.subject = subject->name(); rq.name = stored_as; rq.id = op->id(); rq.created_by = "nxr-neuro session";
      rq.records = cl::records_for(op->id());
      for (const auto& role : op->array_names()) rq.arrays[role] = memory_input(*op->array(role), role);
      if (!following()) io::task::keep_object(rq);
      subject->adopt(op);
      return;
    }
    io::task::AddOperatorRequest rq;
    rq.dataset = folder; rq.subject = subject->name(); rq.name = stored_as; rq.id = op->id(); rq.created_by = "nxr-neuro session";
    rq.from_manifold = from->id();
    rq.to_manifold = to->id();
    rq.kind = "made";
    if (op->row().value("from_cell", std::string("0")) != "0") throw Refused("'" + op->name() + "' reads cells of rank " + op->row().value("from_cell", std::string()) + ": a stored operator reads vertices");
    rq.to_cell = op->row().value("to_cell", std::string("0"));
    rq.from_value_type = op->row().value("from_value_type", std::string("scalar"));
    rq.to_value_type = op->row().value("to_value_type", std::string("scalar"));
    if (rq.to_cell != "0") rq.to_value_type.reset();   // rows on the cells of several ranks (eigenvectors: vertices | edges | faces) carry no value type of their own
    if (op->row().value("layout", std::string()) == "dense") {
      if (op->array("values")->dtype().rfind("complex", 0) == 0) throw Refused("'" + op->name() + "' is complex: a stored operator's values are real");
      rq.values = memory_input(*op->array("values"), "values");
    } else {
      rq.layout = "csr";
      rq.data = memory_input(*op->array("data"), "data");
      rq.indices = memory_input(*op->array("indices"), "indices");
      rq.indptr = memory_input(*op->array("indptr"), "indptr");
    }
    if (!following()) io::task::add_operator(rq);
    subject->adopt(op);
    return;
  }
  const auto f = std::dynamic_pointer_cast<cl::Field>(made);
  const auto on = std::get<std::shared_ptr<cl::Manifold>>(f->relation("manifold"));
  {   // a field on a labelling's parts (a measurement of its parts) lies on a lookup table, which schema 56 has no table for: kept straight in the store
    bool on_parts = false;
    if (const Json factors = f->property("factors"); factors.is_array())
      for (const auto& m : factors) {   // a lookup table made in memory, or stored (its rows in the package's store)
        if (!m.is_string() || on_parts) continue;
        on_parts = cl::is_lookup(m.get<std::string>());
        if (!on_parts) try { on_parts = subject->manifold(m.get<std::string>())->property("lookup") == true; } catch (const io::Error&) {}
      }
    if (on_parts) {
      io::task::KeepObjectRequest rq;
      rq.dataset = folder; rq.subject = subject->name(); rq.name = stored_as; rq.id = f->id(); rq.created_by = "nxr-neuro session";
      rq.records = cl::records_for(f->id());
      rq.arrays["values"] = memory_input(*f->array("values"), "values");
      if (!following()) io::task::keep_object(rq);
      subject->adopt(f);
      return;
    }
  }
  store_made(on, subject, "", carried);
  if (!f->property("values_in").is_null() || (f->property("value_type") == Json("integer") && f->property("names").is_array())) {
    // a labelling: written as schema 56's partition under the field's id, which the store keeps as this integer field into its lookup table
    io::task::AddSelectionRequest rq;
    rq.dataset = folder; rq.subject = subject->name(); rq.name = stored_as; rq.id = f->id(); rq.created_by = "nxr-neuro session";
    rq.manifold = on->id();
    rq.type = "partition";
    rq.members = memory_input(*f->array("values"), "members");
    if (const Json names = f->property("names"); names.is_array()) rq.entries = names.get<std::vector<std::string>>();
    if (!following()) io::task::add_selection(rq);
    subject->adopt(f);
    return;
  }
  if (const auto parts = f->array("values")->parts(); !parts.empty()) {
    // A FACTORED LAYOUT (a cross-spectrum held as its draws): kept straight in the store as its parts (draws, right draws, weights), never as its dense values
    io::task::KeepObjectRequest kq;
    kq.dataset = folder; kq.subject = subject->name(); kq.name = stored_as; kq.id = f->id(); kq.created_by = "nxr-neuro session";
    kq.records = cl::records_for(f->id());
    for (const auto& [part, source] : parts) kq.arrays[part] = memory_input(*source, part);
    if (!following()) io::task::keep_object(kq);
    subject->adopt(f);
    return;
  }
  io::task::AddFieldRequest rq;
  rq.dataset = folder; rq.subject = subject->name(); rq.name = stored_as; rq.id = f->id(); rq.created_by = "nxr-neuro session";
  rq.manifold = on->id();
  rq.values = memory_input(*f->array("values"), "values");
  rq.value_type = f->property("value_type").get<std::string>();
  if (f->property("unit").is_string()) rq.unit = f->property("unit").get<std::string>();
  for (const auto& [key, into] : std::initializer_list<std::pair<const char*, std::optional<std::string>*>>{{"description", &rq.description}, {"producer", &rq.producer}, {"by", &rq.by}})   // the store operation's, for a field
    if (options.contains(key) && options[key].is_string()) *into = options[key].get<std::string>();
  if (!following()) io::task::add_field(rq);
  subject->adopt(f);
}

}  // namespace nxr::session
