// nxr::session — THE SESSION (first cut): the state every copy of an application holds alike, and the operations that change it. A notebook's kernel and
// a browser's Stage are copies; one copy orders the operations (the one holding the dataset's write handle) and the others apply them as it echoes them.
//
//   nxr::session::Session s;
//   s.run("open_subject", {{"dataset", folder}, {"subject", "S1"}});
//   auto made = s.propose("make_selection", {{"manifold", cortex_id}, {"name", "front"}});   // the proposing copy makes the id (a UUIDv7)
//   s.put_array(made.arguments["id"], cells);                                               // a made object's array travels once, under its id
//   s.apply(made);                                                                           // numbered, applied or refused with the reason, logged
//   s.run("set_address", {{"manifold", recording_manifold_id}, {"vertex", 10}, {"space_level", 3}, {"time_level", 8}});
//   s.run("address_coarser", {{"part", "space"}});  s.run("store", {{"id", made.arguments["id"]}});  s.run("undo");
//
// THE STATE (io/schema/nxr.types.schema.json, $defs.session_state): the subjects open; the objects in play by id (the identity map: it WRAPS the classes'
// per-subject maps, which keep one instance per id; the session holds strong references to what is in play); the made objects not stored yet (a made
// selection is a classes instance with `stored()` false and its value, nxr-neuro's selection value); the selections in play and the active one; THE
// ADDRESS, one cell of a manifold's grid with its levels (space: a tile of a level and its anchor vertex; time: a cell of a level and its anchor sample;
// nxr/grid/grid.h); the clock (time, playing, rate, loop, span, clip span); the undo and redo histories; the log.
//
// THE OPERATIONS ($defs.session_operation): open_subject, close_subject, make_selection, combine_selections (union, intersection, difference: nxr-neuro's
// selection algebra), select, store (written through `add selection` WITH its id, then adopted by its subject: the id never changes), set_address,
// address_coarser, address_finer, address_move (to a neighbour), address_level, set_grid_mode, store_grid_tree, seek, set_rate, play, pause, set_loop, set_span,
// set_clip_span, undo, redo. THE GRID'S MODE (nxr/grid/grid.h, GridMode: dyadic ratio 2, the starting one; dyadic ratio 4; uniform with a grid cell size) is
// part of the state and switched by `set_grid_mode` at any time: the address keeps its anchors and moves to the nearest level of the new mode;
// selections never depend on it. A result computed per cell records the mode (state `grid_mode`).
// Every operation is applied whole or REFUSED with its reason (the state unchanged; the refusal logged). Undo and redo restore whole past states of the
// objects in play, the made objects, the selections and the active selection; the address, the grid's mode, the clock and storing are not undoable,
// and a stored object stays stored whatever is undone.
#pragma once
#include <cstdint>
#include <functional>
#include <map>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "nxr/grid/grid.h"
#include "nxr/io/classes/classes.h"
#include "nxr/io/json_text.h"
#include "nxr/selection/selection.h"
#include "nxr/session/grid_of.h"

namespace nxr::io::task { class Handle; }

namespace nxr::session {

using Json = io::Json;

/** one operation: proposed by a copy (sequence 0), numbered and applied (or refused) by the copy that orders them */
struct Operation {
  std::int64_t sequence = 0;
  std::string origin;                 // the proposing copy
  std::string name;
  Json arguments = Json::object();    // ids as text, numbers, names; never an array of values
  std::vector<std::string> arrays;    // the made objects whose arrays it needs
  std::string result;                 // "applied" or "refused: <why>" (empty while proposed)
  bool applied() const { return result == "applied"; }
  Json to_json() const;
};

/** the address: a cell of a manifold's grid with its levels, and the anchors that place it (the vertex its tile holds, the sample its cell holds) */
struct Address {
  std::string manifold, subject;      // the manifold whose grid it is on, and its subject, by id
  int space_level = 0;
  std::int64_t space_cell = 0, vertex = 0;
  int time_level = 0;
  std::int64_t time_cell = 0, sample = 0;
};

struct Clock {
  double time = 0;
  bool playing = false;
  double rate = 1;
  bool loop = false;
  std::optional<std::pair<double, double>> span, clip_span;
};

struct State {
  struct Open { std::shared_ptr<io::classes::Subject> subject; std::string dataset; };
  std::vector<Open> subjects;
  std::map<std::string, std::shared_ptr<io::classes::Instance>> objects;   // in play, by id
  std::vector<std::string> order;                                         // the objects' ids in the order they came into play
  std::vector<std::string> made, selections;
  std::optional<std::string> active_selection;
  std::optional<Address> address;
  Clock clock;
};

class Session {
 public:
  /** a copy: its identity (a new UUIDv7 when empty) and the grid's starting mode */
  explicit Session(std::string origin = "", grid::GridMode grid_mode = {});
  Session(const Session&) = delete;
  Session& operator=(const Session&) = delete;

  /** a copy's request, not applied: a creation's id is made here (make_selection, combine_selections), so every copy uses the same one */
  Operation propose(std::string name, Json arguments = Json::object()) const;
  /** number it (when the copy orders the operations; an echoed one keeps its number), apply it or refuse it, log it, tell the subscribers */
  Operation apply(Operation op);
  Operation run(std::string name, Json arguments = Json::object()) { return apply(propose(std::move(name), std::move(arguments))); }
  /** a made object's array, once, under its id (make_selection: the elements selected), before the operation that names it */
  void put_array(const std::string& id, std::vector<std::int64_t> values);

  const State& state() const { return state_; }
  /** the state as $defs.session_state */
  Json state_json() const;
  const std::vector<Operation>& log() const { return log_; }
  std::size_t undo_depth() const { return past_.size(); }
  std::size_t redo_depth() const { return future_.size(); }
  const std::string& origin() const { return origin_; }
  const grid::GridMode& grid_mode() const { return grid_mode_; }

  /** an object by id: in play, else a stored one of an open subject (nullptr: neither) */
  std::shared_ptr<io::classes::Instance> object(const std::string& id) const;
  /** a selection's value in play (made ones; nothing for a stored one not loaded) */
  std::optional<selection::Selection> value(const std::string& id) const;
  /** the joint grid (space x time, degenerate factors filled with a point) of a manifold of an open subject, kept for the address; points go `through` a surface */
  std::shared_ptr<const grid::ProductGrid> grid(const std::string& manifold_id, const std::optional<Through>& through = std::nullopt);
  /** the addressed joint cell (std::invalid_argument: no address yet) */
  grid::JointCell cell() const;
  /** what a result stored per grid cell of a manifold records: {grid_tree: the stored tree's id (stored now if it is not yet; null for a line, its own
   *  order), grid_mode}; through this copy's writer when it orders the operations */
  Json cell_record(const std::string& manifold_id);

  /** every applied or refused operation, after it is logged; returns the call that unsubscribes */
  std::function<void()> subscribe(std::function<void(const Operation&)> callback);
  /** this copy orders the operations and writes through `writer` (a write handle on the dataset it stores into; null: each store opens its own writer) */
  void be_sequencer(io::task::Handle* writer) { writer_ = writer; }

 private:
  struct Undoable {
    std::map<std::string, std::shared_ptr<io::classes::Instance>> objects;
    std::vector<std::string> order, made, selections;
    std::optional<std::string> active_selection;
  };
  Undoable undoable() const;
  void restore(const Undoable& u, State& s) const;
  bool dispatch(const Operation& op, State& next);   // true: undoable
  std::shared_ptr<io::classes::Manifold> manifold(const std::string& id, const State& s) const;
  std::shared_ptr<const grid::ProductGrid> joint(const std::string& manifold_id, const State& s);
  void enter_made(State& s, const std::string& id, const std::shared_ptr<io::classes::Instance>& obj, selection::Selection value);

  std::string origin_;
  grid::GridMode grid_mode_;
  State state_;
  std::vector<Undoable> past_, future_;
  std::vector<Operation> log_;
  std::int64_t sequence_ = 0;
  std::map<std::string, std::vector<std::int64_t>> arrays_;
  std::map<std::string, selection::Selection> values_;   // by id; a value never changes, so undo needs no copy of it
  std::map<std::string, std::shared_ptr<const grid::ProductGrid>> grids_;
  std::vector<std::pair<int, std::function<void(const Operation&)>>> subscribers_;
  int next_token_ = 0;
  io::task::Handle* writer_ = nullptr;
};

}  // namespace nxr::session
