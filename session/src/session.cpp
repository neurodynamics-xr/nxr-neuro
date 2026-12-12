// nxr::session — the session, first cut (nxr/session/session.h): ported from the Python prototype's behaviour.
#include "nxr/session/session.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <stdexcept>

#include "nxr/io/errors.h"
#include "nxr/io/task/commands.h"
#include "nxr/io/task/handle.h"
#include "nxr/io/uuid.h"
#include "nxr/selection/combine.h"

namespace nxr::session {

namespace cl = nxr::io::classes;
namespace g = nxr::grid;

namespace {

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
std::string stored_name(std::string n) {   // a made name as a stored node's name: no spaces, the set operations in words
  for (const auto& [from, to] : std::vector<std::pair<std::string, std::string>>{{" ", "_"}, {"∪", "or"}, {"∩", "and"}, {"−", "minus"}}) {
    for (std::size_t at = n.find(from); at != std::string::npos; at = n.find(from, at + to.size())) n.replace(at, from.size(), to);
  }
  return n;
}

}  // namespace

Json Operation::to_json() const {
  return Json{{"sequence", sequence}, {"origin", origin}, {"name", name}, {"arguments", arguments}, {"arrays", arrays}, {"result", result}};
}

Session::Session(std::string origin, grid::GridMode grid_mode) : origin_(origin.empty() ? io::uuid7() : std::move(origin)), grid_mode_(std::move(grid_mode)) {
  g::check(grid_mode_);
}

Operation Session::propose(std::string name, Json arguments) const {
  Operation op;
  op.origin = origin_;
  op.name = std::move(name);
  op.arguments = arguments.is_object() ? std::move(arguments) : Json::object();
  if ((op.name == "make_selection" || op.name == "combine_selections") && !op.arguments.contains("id")) op.arguments["id"] = io::uuid7();
  if (op.name == "make_selection") op.arrays = {op.arguments["id"].is_string() ? op.arguments["id"].get<std::string>() : std::string()};
  return op;
}

void Session::put_array(const std::string& id, std::vector<std::int64_t> values) { arrays_[id] = std::move(values); }

Operation Session::apply(Operation op) {
  op.sequence = op.sequence > 0 ? op.sequence : sequence_ + 1;   // an echoed operation keeps the number its sequencer gave it
  sequence_ = op.sequence;
  const Undoable before = undoable();
  State next = state_;                                            // applied on a copy: a refusal leaves the state as it was
  try {
    const bool undo_entry = dispatch(op, next);
    state_ = std::move(next);
    if (undo_entry) {
      past_.push_back(before);
      future_.clear();
    }
    op.result = "applied";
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

Session::Undoable Session::undoable() const { return Undoable{state_.objects, state_.order, state_.made, state_.selections, state_.active_selection}; }
void Session::restore(const Undoable& u, State& s) const {
  s.objects = u.objects;
  s.order = u.order;
  s.made = u.made;
  s.selections = u.selections;
  s.active_selection = u.active_selection;
}

std::shared_ptr<cl::Instance> Session::object(const std::string& id) const {
  if (const auto it = state_.objects.find(id); it != state_.objects.end()) return it->second;
  for (const auto& o : state_.subjects) {
    for (auto get : std::vector<std::function<std::shared_ptr<cl::Instance>()>>{[&] { return o.subject->manifold(id); }, [&] { return o.subject->field(id); },
                                                                                 [&] { return o.subject->selection(id); }, [&] { return o.subject->operator_(id); }}) {
      try {
        if (auto p = get(); p && p->id() == id) return p;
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
  throw Refused("no manifold " + id + " in the subjects open");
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
  const auto surface = std::dynamic_pointer_cast<const g::SurfaceGrid>(j->spacePtr());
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
g::JointCell Session::cell() const {
  if (!state_.address) throw std::invalid_argument("no address yet");
  const Address& a = *state_.address;
  return g::JointCell{a.space_level, a.space_cell, a.time_level, a.time_cell};
}

void Session::enter_made(State& s, const std::string& id, const std::shared_ptr<cl::Instance>& obj, selection::Selection value) {
  s.objects[id] = obj;
  s.order.push_back(id);
  s.made.push_back(id);
  s.selections.push_back(id);
  values_[id] = std::move(value);
}

bool Session::dispatch(const Operation& op, State& s) {
  const Json& a = op.arguments;
  const std::string& n = op.name;

  // ── subjects ──
  if (n == "open_subject") {
    const std::string dataset = text_of(a, "dataset");
    auto subject = cl::Dataset::open(dataset)->subject(text_of(a, "subject"));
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

  // ── selections ──
  if (n == "make_selection") {
    const std::string id = text_of(a, "id");
    if (s.objects.count(id) || values_.count(id)) throw Refused("id " + id + " is in use");
    const auto m = manifold(text_of(a, "manifold"), s);
    const auto cells = arrays_.find(id);
    if (cells == arrays_.end()) throw Refused("the selection's elements were not given (put_array under its id first)");
    const std::int64_t count = m->property("n_vertices").is_number_integer() ? m->property("n_vertices").get<std::int64_t>() : -1;
    selection::Selection v;
    v.type = selection::Type::indices;
    for (const auto c : cells->second) {
      if (c < 0 || (count >= 0 && c >= count)) throw Refused("element " + std::to_string(c) + " is not one of the " + std::to_string(count) + " of '" + m->name() + "'");
      v.indices.push_back(static_cast<std::int32_t>(c));
    }
    std::sort(v.indices.begin(), v.indices.end());
    v.indices.erase(std::unique(v.indices.begin(), v.indices.end()), v.indices.end());
    const std::string name = a.contains("name") && a["name"].is_string() ? a["name"].get<std::string>() : "selection " + std::to_string(s.selections.size() + 1);
    auto obj = cl::Selection::made(Json{{"id", id}, {"name", name}, {"type", "indices"}, {"manifold_id", m->id()}, {"subject_id", m->holder()->id()},
                                        {"n_elements", static_cast<std::int64_t>(v.indices.size())}},
                                   m->holder());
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
    auto obj = cl::Selection::made(Json{{"id", id}, {"name", name}, {"type", "indices"}, {"manifold_id", ma}, {"subject_id", holder->id()},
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
  if (n == "store") {
    const std::string id = text_of(a, "id");
    if (std::find(s.made.begin(), s.made.end(), id) == s.made.end()) throw Refused(id + " is not a made, unstored object");
    const auto made = std::dynamic_pointer_cast<cl::Selection>(s.objects.at(id));
    if (!made || !values_.count(id)) throw Refused("only selections are stored in this step");
    const auto subject = made->holder();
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
    if (writer_) {
      io::task::HandleScope use(writer_);
      io::task::add_selection(rq);
    } else {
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
    const std::int64_t sample = tc ? (*tc << tl) : prev ? prev->sample : line ? std::llround(s.clock.time / line->spacing()) : 0;
    s.address = Address{mid, manifold(mid, s)->holder()->id(), sl, cell, vertex, tl, time.cellOf(tl, std::clamp<std::int64_t>(sample, 0, time.elements() - 1)), sample};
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
    const std::int64_t anchor = sp ? ad.vertex : std::clamp<std::int64_t>(ad.sample, 0, f.elements() - 1);
    if (n == "address_coarser" || n == "address_finer") {
      const auto to = n == "address_coarser" ? f.coarser(level, grid_mode_) : f.finer(level, grid_mode_);
      if (!to) throw Refused("the " + part + " part is at the " + (n == "address_coarser" ? "coarsest" : "finest") + " level");
      level = *to;
      cell = f.cellOf(level, anchor);   // the cell that holds the anchor: the parent, or the child holding it
      return false;
    }
    if (n == "address_level") {
      const auto to = whole_of(a, "level");
      if (!to || !f.has(static_cast<int>(*to), grid_mode_)) throw Refused("no " + part + " level " + (to ? std::to_string(*to) : std::string("given")));
      level = static_cast<int>(*to);
      cell = f.cellOf(level, anchor);
      return false;
    }
    const auto to = whole_of(a, "cell");
    const auto nb = select::neighbours(f.level(level), cell);
    if (!to || std::find(nb.begin(), nb.end(), *to) == nb.end())
      throw Refused(part + " cell " + (to ? std::to_string(*to) : std::string("(none)")) + " is not a neighbour of " + std::to_string(cell) + " at level " + std::to_string(level));
    cell = *to;
    if (sp) {   // the anchor becomes the tile's centre vertex
      const auto surface = std::dynamic_pointer_cast<const g::SurfaceGrid>(j->spacePtr());
      const auto channels = std::dynamic_pointer_cast<const g::ChannelGrid>(j->spacePtr());
      ad.vertex = surface ? surface->centre(level, cell) : channels ? channels->surface().centre(level, cell) : 0;
    } else {
      ad.sample = cell << level;
    }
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
      ad.time_cell = j->time().cellOf(ad.time_level, std::clamp<std::int64_t>(ad.sample, 0, j->time().elements() - 1));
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
    double t = a["time"].get<double>();
    std::shared_ptr<const g::LineGrid> line;
    if (s.address) line = std::dynamic_pointer_cast<const g::LineGrid>(joint(s.address->manifold, s)->timePtr());
    if (line) t = std::clamp(t, 0.0, line->duration());
    s.clock.time = t;
    if (s.address && line) {   // the time cell follows the playhead
      s.address->sample = std::llround(t / line->spacing());
      s.address->time_cell = line->cellOf(s.address->time_level, s.address->sample);
    }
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

  // ── undo, redo: whole states of the undoable rows ──
  if (n == "undo" || n == "redo") {
    auto& from = n == "undo" ? past_ : future_;
    auto& to = n == "undo" ? future_ : past_;
    if (from.empty()) throw Refused(std::string("nothing to ") + n);
    to.push_back(undoable());
    restore(from.back(), s);
    from.pop_back();
    return false;
  }
  throw Refused("no operation '" + n + "'");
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
                   {"time_level", a.time_level}, {"time_cell", a.time_cell}, {"sample", a.sample}};
  }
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
              {"redo", static_cast<std::int64_t>(future_.size())}};
}

}  // namespace nxr::session
