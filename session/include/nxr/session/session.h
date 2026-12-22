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
// nxr/grids/grid.h); the clock (the cursor's time, playing, rate, loop, span, clip span); the undo and redo histories; the log.
//
// THE OPERATIONS ($defs.session_operation): open_subject, close_subject, make_selection (its elements put under its id, or a `distance` {centre, radius,
// unit, time_coefficient, boundary, mass, metric, placements} resolved by the manifold's own metric: io's selection_distance.h, which calls compute's resolve_distance), combine_selections (union, intersection, difference: nxr-neuro's
// selection algebra), select, store (written through `add selection` WITH its id, then adopted by its subject: the id never changes), set_address,
// address_coarser, address_finer, address_move (to a neighbour), address_level, set_grid_mode, store_grid_tree, seek, set_rate, play, pause, set_loop, set_span,
// set_clip_span, set_cell_span, undo, redo; THE DISPLAY LAYERS (below): add_display_layer, remove_display_layer, update_display_layer, set_visible, move_display_layer,
// set_look, set_slot, set_active_display_layer; RUN (`run` {description, device}: a description run on a device by the copy with an engine for it, set_engine); RELEASE (`release` {id}: a made object leaves the session, out of the made objects, the state and every
// undo and redo step, not undoable; refused for a stored object, one a display layer draws or the address is on, a made manifold another lies on; every
// device source it holds is released: its engine's free step, nxr/io/classes/classes.h `release_device`); NAVIGATION (nxr/session/navigation.h): set_navigation_preset, set_heading, turn_left, turn_right, step_forward,
// step_backward. THE GRID'S MODE (nxr/grids/grid.h, GridMode: dyadic ratio 2, the starting one; dyadic ratio 4; uniform with a grid cell size) is
// part of the state and switched by `set_grid_mode` at any time: the address keeps its anchors and moves to the nearest level of the new mode;
// selections never depend on it. A result computed per cell records the mode (state `grid_mode`).
// THE HEADING AND ITS PRESET are part of the address: a tangent direction at the anchor vertex (an angle in its tangent basis) and the preset that carries
// it (screen, the starting one; anatomical; geodesic; field, with the field it follows). A move that changes the anchor carries the heading by the preset;
// where the preset is undefined at the new anchor the heading is carried by the geodesic rule and the operation's NOTE says so. THE SCREEN'S DIRECTIONS (right, up,
// view), which the screen preset reads, are not held by the session (a camera belongs to the chart that draws): a move under the screen preset is GIVEN them
// as arguments (`right`, `up`, `view`: three 3-vectors) by the host that sends it. A move that reads them is therefore sent RESOLVED (`resolve`), without
// them: set_address (vertex, levels) then set_heading (angle), so every copy reaches the same state (a change to the screen preset keeps the directions it was given). Tracing is a query, not an operation: trace_geodesic (shot from the
// anchor along the heading), trace_field (following the field preset's field), shortest_path (on a graph manifold).
// Every operation is applied whole or REFUSED with its reason (the state unchanged; the refusal logged). Undo and redo restore whole past states of the
// objects in play, the made objects, the selections and the active selection, the display layers and the active display layer; ONE UNDO STEP
// PER GESTURE: consecutive undoable operations carrying the same non-empty `gesture` (one drag, one stroke) are one step; an undo or a redo opens its own
// gesture, so operations carrying it change the restored present in place and keep the redo. The history keeps `history_limit()` steps (default 200); a made object (not a manifold) or a selection's value that no state, undo or redo
// step, display layer or the address names any more is RELEASED when its last step leaves (a dropped step, a dropped redo, a gesture's replaced present). The address, the grid's mode, the clock and storing are not undoable,
// and a stored object stays stored whatever is undone.
//
// THE DISPLAY LAYERS ($defs.display_layer; ported from the Cortical Flow Studio's document): what the Stage draws, bottom to top, shared by every copy. Each
// SHOWS one thing by id (a field's forms, a selection, a labelling, a manifold's grid cells at a level, the address, the heading, a manifold itself), with
// its name, visibility, opacity, mask (a selection), slots (which form of a field is drawn as colour and which as arrows) and LOOKS (a field: one a form,
// $defs.look; every other kind: one, under "", $defs.<kind>_look). The core stores and checks looks against the schema (keys, enums, ranges) and draws
// nothing. The active display layer is independent of the active selection. A look's `cmap` names a built-in colormap of the atlas (a non-empty name; the host resolves it).
#pragma once
#include <filesystem>
#include <cstdint>
#include <functional>
#include <map>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "nxr/grids/grid.h"
#include "nxr/io/classes/classes.h"
#include "nxr/io/json_text.h"
#include "nxr/grids/selection.h"
#include "nxr/session/grid_of.h"
#include "nxr/session/navigation.h"
#include "nxr/session/pipeline.h"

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
  std::string note;                   // what an applied operation says beside its result (a navigation preset undefined where the move went); else empty
  std::string gesture;                // the gesture it belongs to: consecutive undoable operations with one non-empty gesture are one undo step
  bool applied() const { return result == "applied"; }
  Json to_json() const;
  static Operation from_json(const Json& j);
};

/** A FOLLOWER's link to the copy that orders the operations (set by nxr::session::Replica, nxr/session/replica.h): this copy's own proposals (sequence 0)
 *  and the arrays put for them are SENT through it, not applied (`apply` returns the operation with result "proposed");
 *  the sequencer's echoes (numbered) are applied; an echoed `store` is ADOPTED from the dataset, never written again (the sequencer wrote it). */
struct Follow {
  std::function<void(const Operation&)> propose;
  std::function<void(const std::string& id, const std::vector<std::int64_t>& values)> array;
};

/** the address: a cell of a manifold's grid with its levels, and the anchors that place it (the vertex its tile holds, the sample its cell holds) */
struct Address {
  std::string manifold, subject;      // the manifold whose grid it is on, and its subject, by id
  int space_level = 0;
  std::int64_t space_cell = 0, vertex = 0;
  int time_level = 0;
  std::int64_t time_cell = 0, sample = 0;   // time_cell -1: none (the clock's time outside the line; sample then lies outside [0, samples))
  double heading = 0;                 // a tangent direction at the anchor vertex: its angle (radians) in the vertex's tangent basis, e1 towards e2
  std::string preset = "screen";      // the navigation preset that carries it: screen (the starting one), anatomical, geodesic, field
  std::string preset_field;           // the field preset's field, by id (empty otherwise)
  double preset_threshold = 0;        // where the preset is undefined: the screen's projected up below it, the field's magnitude below it (0: none)
};

/** the clock: the cursor and the spans of the time line, and what moves the cursor (playing, rate, loop). In the selection system's terms (nxr/grids/selection.h):
 *  `time` is the cursor, a point on the time line (absolute s); `span` and `clip_span` are spans [start, stop) (s); the selected cell of a time ruler is the
 *  address's time cell (Address: a member of the line's grid), not a span of its own */
struct Clock {
  double time = 0;
  bool playing = false;
  double rate = 1;
  bool loop = false;
  std::optional<std::pair<double, double>> span, clip_span;
};

/** a display layer ($defs.display_layer): what it shows, by id, and how */
struct DisplayLayer {
  std::string id;
  Json shows;                         // {kind, object, manifold, level}
  std::string name;
  bool visible = true;
  double opacity = 1;
  std::optional<std::string> mask;    // a selection truncating it
  Json slots = Json{{"scalar", nullptr}, {"vector", nullptr}};
  Json looks = Json::object();        // form id (field) or "" (every other kind) -> its look, merged over the defaults
  Json params = Json::object();
  std::optional<std::string> made_by;      // what made what it shows (a tool or operation); none: a stored object as it is
  std::vector<std::string> derived_from;   // the display layers it was derived from, by id
  std::optional<std::string> group;        // the group display layer it belongs to
  Json to_json() const;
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
  std::vector<DisplayLayer> display_layers;           // bottom to top
  std::optional<std::string> active_display_layer;
};

class Session {
 public:
  /** a copy: its identity (a new UUIDv7 when empty) and the grid's starting mode */
  explicit Session(std::string origin = "", grid::GridMode grid_mode = {});
  Session(const Session&) = delete;
  Session& operator=(const Session&) = delete;

  /** a copy's request, not applied: a creation's id is made here (make_selection, combine_selections), so every copy uses the same one */
  Operation propose(std::string name, Json arguments = Json::object()) const;
  /** number it (when the copy orders the operations; an echoed one keeps its number), apply it or refuse it, log it, tell the subscribers. An operation
   *  that arrives REFUSED (an echo of the sequencer's refusal) is logged and told as it is, never applied. A follower's own proposal is sent (Follow). */
  Operation apply(Operation op);
  /** what a copy sends for `op`: a navigation move under the screen preset reads the screen directions its arguments give, so it is RESOLVED into operations that read none (set_address, set_heading; a change TO the screen preset keeps the directions it was given)
   *  (a set_address to the vertex and levels it reached, then a set_heading with the angle it carried; the intent in the heading's note); any other
   *  operation, and a refused one, is returned as it is. Apply the operations in order. */
  std::vector<Operation> resolve(Operation op);
  /** propose, resolve and apply; returns the first operation applied (the move itself), or the one refused (a follower's: the first proposed) */
  Operation run(std::string name, Json arguments = Json::object());
  /** a made object's array, once, under its id (make_selection: the elements selected), before the operation that names it */
  void put_array(const std::string& id, std::vector<std::int64_t> values);
  /** a MADE manifold or field (Manifold::line, Manifold::surface, product, Field::made), under its id, so `store` can write it: {id, subject (an open subject's
   *  id or name; default: the subject its stored inputs lie in, else the one subject open), name}. A made product's made factors and a made field's made manifold
   *  are stored with it (first). A made manifold put here is in play for THIS copy's operations before it is stored (an address, a selection, a
   *  display layer on it: a copy with no dataset makes its manifolds); other copies learn of it when an operation names it (a follower's proposal carries it, its
   *  sequencer adopts it under its id: Replica) or when it is stored. Refused: an object stored already, or of
   *  another class (std::invalid_argument). */
  void put_made(std::shared_ptr<io::classes::Instance> made);
  /** AN OBJECT IN PLAY by its id (the objects in play and the made objects put here; nothing stored is read): where a pipeline run looks a step's outputs up
   *  by their derived ids before the subject's store; null when none */
  std::shared_ptr<io::classes::Instance> in_play(const std::string& id) const;
  /** the derivations of the objects this session's pipeline runs made (run_pipeline given this session): what `store` keeps a held one with; released with the session */
  Derivations& derivations() { return derivations_; }
  const Derivations& derivations() const { return derivations_; }
  /** OPEN AN OBJECT FILE (nxr/io/classes/object_file.h), or every object file of a folder: each object made from its rows, its arrays read from the file
   *  at the first read, put here as a made object (what it relates to first), so a composition names it by id and check_fits and describe take it.
   *  Nothing is computed or read beyond each file's attributes. Returns the objects opened (what each relates to before it). */
  std::vector<std::shared_ptr<io::classes::Instance>> open_file(const std::filesystem::path& path);
  /** THE DEVICE MEMORY PLAN: the bytes each device may hold for this copy's made objects whose arrays are on it (device sources: a WebGPU buffer, a CUDA or
   *  MPS tensor); none: no limit. `put_made` refuses an object that would take a device over its budget, and a budget below what the device holds already
   *  is refused (std::invalid_argument, the bytes said): nothing is moved or freed to make room. A stored object's arrays are on the host (a store copies
   *  them down once), so they leave the plan. */
  void set_device_budget(const std::string& device, std::optional<std::int64_t> bytes);
  /** {device: {resident (bytes held on it), budget (bytes, null: none), objects {id: bytes}}} for every device with a budget or a made object on it */
  Json device_plan() const;
  /** A RUN ADMITTED before anything is uploaded: a compute graph's description (describe(composition): its `bytes.peak`, arrays, inputs, held fields and
   *  workspace) on `device` with what the device holds already. {device, resident, budget, peak}; std::invalid_argument (the bytes said) over budget,
   *  and on any device but "cpu" for a description with a sparse operator (sparse and geometry operations run on the CPU). */
  Json admit_run(const std::string& device, const Json& description) const;
  /** AN ENGINE of this copy for `device` (the TSL page, PyTorch, the C++ CPU): it runs a description (nxr/session/describe.h, $defs.description) whose
   *  arrays and input fields it holds, and returns the held output fields, made under the description's held ids, their values device sources with their
   *  free step. The `run` operation ({description, device}) is applied by the copy that has an engine for its device: `admit_run` first (refused over
   *  budget before anything is uploaded), then the engine, then each output put (`put_made`); a copy with no engine for the device records it. An empty
   *  engine removes it. */
  using Engine = std::function<std::vector<std::shared_ptr<io::classes::Field>>(const Json& description)>;
  void set_engine(const std::string& device, Engine engine);

  const State& state() const { return state_; }
  /** the union [start, stop) (s) of the time lines in play (the objects in play, the made objects put in this copy, the address's manifold; a recording's
   *  line; each with its own origin): the clock's span when none is set (`state().clock.span`); none when no time line is in play. The clock's time is
   *  absolute and never clamped: outside the address's line the address has no time cell (time_cell -1, null in the state). Not in the state: a made
   *  object put here is this copy's own. */
  std::optional<std::pair<double, double>> extent() const;
  /** THE CHUNK of a time-resolved field's array along its time axis, by the array's own chunking (its `chunk_shape`; one chunk the whole axis when it
   *  has none, a made field): `index` given, that chunk; none, THE ONE HOLDING THE CLOCK'S TIME (the playhead, on the field's time line by its origin and
   *  spacing). {axis, chunk_samples, chunks (along the axis), index (null: the time is outside the line), start, stop (the region: every other axis
   *  whole)}. Attributes only: no array is read. std::invalid_argument: no such field, no time line, an index outside [0, chunks). */
  Json chunk(const std::string& field, const std::string& name = "values", std::optional<std::int64_t> index = std::nullopt) const;
  /** the state as $defs.session_state */
  Json state_json() const;
  const std::vector<Operation>& log() const { return log_; }
  std::size_t undo_depth() const { return past_.size(); }
  std::size_t redo_depth() const { return future_.size(); }
  /** THE HISTORY'S LIMIT: the undo steps kept (default 200, the Cortical Flow Studio's; 0: no limit); a new step past it drops the oldest. Every copy of a
   *  session uses the same limit (their undo depths are compared when a copy catches up). Lowering it drops the oldest steps at once. */
  std::size_t history_limit() const { return history_limit_; }
  void set_history_limit(std::size_t limit) {
    history_limit_ = limit;
    if (limit == 0 || past_.size() <= limit) return;
    std::vector<Undoable> leaving(past_.begin(), past_.begin() + static_cast<std::ptrdiff_t>(past_.size() - limit));
    past_.erase(past_.begin(), past_.begin() + static_cast<std::ptrdiff_t>(past_.size() - limit));
    release(leaving);
  }
  const std::string& origin() const { return origin_; }
  const grid::GridMode& grid_mode() const { return grid_mode_; }

  /** THE OPEN SUBJECT by id or name: the very Subject this copy holds (its objects are this session's instances; nullptr: not open here). A host finds
   *  its objects through it (by name, kind, relation: rows only) and reads their arrays through them; it never opens the dataset beside the session. */
  std::shared_ptr<io::classes::Subject> subject(const std::string& id_or_name) const;
  /** an object by id: in play, else a stored one of an open subject (nullptr: neither). A stored object kept as a RECIPE (rows and derivation, no arrays) follows
   *  this copy's `missing` option: made again from its derivation (remake_recipe, nxr/session/pipeline.h) and held for the session's length, or refused
   *  (std::invalid_argument naming its recipe and the bytes it would make) */
  std::shared_ptr<io::classes::Instance> object(const std::string& id) const;
  /** what reading an object that was not written does (`object`, a field's values read here, a pipeline run given this session): recompute (the default) or refuse */
  void set_missing(io::Missing missing) { missing_ = missing; }
  io::Missing missing() const { return missing_; }
  /** a selection's value in play (made ones; nothing for a stored one not loaded) */
  std::optional<selection::Selection> value(const std::string& id) const;
  /** the joint grid (space x time, degenerate factors filled with a point) of a manifold of an open subject, kept for the address; points go `through` a surface */
  std::shared_ptr<const grid::ProductGrid> grid(const std::string& manifold_id, const std::optional<Through>& through = std::nullopt);
  /** the addressed joint cell (std::invalid_argument: no address yet) */
  grid::JointCell cell() const;
  /** what a result stored per grid cell of a manifold records: {grid_tree: the id of the manifold whose stored grid it is (its grid added now if it has none; null for a
   *  line, its own order), grid_mode}; through this copy's writer when it orders the operations */
  Json cell_record(const std::string& manifold_id);
  /** THE GEODESIC shot from the anchor along the heading for `length` (the surface's unit; nxr::geometry::query::traceGeodesic): {positions [[x, y, z]],
   *  vertices, weights (each point's place on the mesh), length, hit_boundary}; std::invalid_argument when the address is not on a surface */
  Json trace_geodesic(double length);
  /** THE FIELD FOLLOWED from the anchor (the field preset's field, sense -1 against it), at most `steps` steps: {vertices, stopped} */
  Json trace_field(int steps, int sense = 1);
  /** "straight" on a graph manifold: the shortest path from the anchor to vertex `to`: {vertices} */
  Json shortest_path(std::int64_t to);

  /** every applied or refused operation, after it is logged; returns the call that unsubscribes */
  std::function<void()> subscribe(std::function<void(const Operation&)> callback);
  /** this copy orders the operations and writes through `writer` (a write handle on the dataset it stores into; null: each store opens its own writer) */
  void be_sequencer(io::task::Handle* writer) { writer_ = writer; }
  /** this copy follows a sequencer (Follow); an empty Follow: it applies its own operations again */
  void follow(Follow link) { follow_ = std::move(link); }
  bool following() const { return static_cast<bool>(follow_.propose); }
  /** the last operation's number (applied, refused or echoed) */
  std::int64_t sequence() const { return sequence_; }

 private:
  struct Undoable {
    std::map<std::string, std::shared_ptr<io::classes::Instance>> objects;
    std::vector<std::string> order, made, selections;
    std::optional<std::string> active_selection;
    std::vector<DisplayLayer> display_layers;
    std::optional<std::string> active_display_layer;
  };
  Undoable undoable() const;
  /** steps that left the history (dropped by the limit, or a redo dropped by a new step): every made object (not a manifold) or selection value they
   *  named that no state, undo or redo step, display layer or the address reaches any more is RELEASED (its bytes freed with its last holder) */
  void release(const std::vector<Undoable>& leaving);
  /** the address's time cell read again on its line at time `at` (s; none: the cursor's) */
  void follow_clock(State& s, std::optional<double> at = std::nullopt);
  void restore(const Undoable& u, State& s) const;
  bool dispatch(const Operation& op, State& next);   // true: undoable
  std::optional<bool> display(const Operation& op, State& s);   // the display layers' operations (nothing: not one of them; else undoable)
  std::shared_ptr<io::classes::Manifold> manifold(const std::string& id, const State& s) const;
  std::shared_ptr<const grid::ProductGrid> joint(const std::string& manifold_id, const State& s);
  void enter_made(State& s, const std::string& id, const std::shared_ptr<io::classes::Instance>& obj, selection::Selection value);
  // navigation: the surface (or graph manifold) under an address's space, its navigation arrays (made once a surface), a preset's direction, a field's values
  std::shared_ptr<const grid::SurfaceGrid> surface_of(const grid::ProductGrid& j) const;
  std::shared_ptr<const SurfaceNavigation> navigation(const std::shared_ptr<const grid::SurfaceGrid>& surface);
  std::shared_ptr<const GraphNavigation> graph_navigation(const std::shared_ptr<const grid::GraphGrid>& graph);
  Forward forward(const Address& a, const SurfaceNavigation& nav, const State& s);
  std::shared_ptr<const std::vector<double>> field_values(const std::string& id, const std::string& on, std::size_t per_vertex, std::int64_t vertices, const State& s);
  void reanchor(Address& a, std::int64_t vertex, const State& s);   // the anchor moved to `vertex`: the heading carried by the preset

  std::string origin_;
  grid::GridMode grid_mode_;
  State state_;
  std::vector<Undoable> past_, future_;
  std::vector<Operation> log_;
  std::int64_t sequence_ = 0;
  std::map<std::string, std::vector<std::int64_t>> arrays_;
  std::map<std::string, std::shared_ptr<io::classes::Instance>> made_objects_;   // made manifolds and fields put for storing, by id
  mutable Derivations derivations_;   // the derivations of what this session's pipeline runs made, by the made object's id (a recipe read and made again adds its own)
  io::Missing missing_ = io::Missing::recompute;
  mutable std::map<std::string, std::shared_ptr<io::classes::Instance>> remade_;   // stored recipes read and made again, by id, held for the session's length
  std::map<std::string, std::int64_t> device_budgets_;
  std::map<std::string, Engine> engines_;   // this copy's engines, by device (set_engine)
  std::map<std::string, std::shared_ptr<io::classes::Node>> held_;   // stored objects with an array a replica holds on a device (Replica::hold), by id   // the device memory plan's budgets (bytes), by device
  // the made objects a store took, kept for the other copies (their description and array sources, sent once under their id); keep_made lists them, needs first
  struct Kept { Json description; std::map<std::string, std::shared_ptr<const io::classes::ArraySource>> arrays; };
  std::map<std::string, Kept> kept_;
  std::vector<std::string> keep_made(const std::shared_ptr<io::classes::Instance>& made);
  // the device sources a made object held before keep_made copied it down (a display layer may still draw them): freed with the object, never before
  std::map<std::string, std::vector<std::shared_ptr<const io::classes::ArraySource>>> copied_from_device_;
  // RELEASE of a made object's device arrays: its engine's free step for every device source it holds or held before a copy down (run once each)
  void free_device_arrays(const io::classes::Instance& made);
  // a copy with no dataset (Replica): the subjects its sequencer described, by "<dataset>\n<subject name or id>", opened by open_subject in place of the dataset
  std::map<std::string, std::shared_ptr<io::classes::Subject>> remote_subjects_;
  void store_made(const std::shared_ptr<io::classes::Instance>& made, const std::shared_ptr<io::classes::Subject>& subject, const std::string& name,
                  const Json& options = Json::object());
  std::map<std::string, selection::Selection> values_;   // by id; a value never changes, so undo needs no copy of it
  std::map<std::string, std::shared_ptr<const grid::ProductGrid>> grids_;
  std::vector<std::pair<int, std::function<void(const Operation&)>>> subscribers_;
  int next_token_ = 0;
  io::task::Handle* writer_ = nullptr;
  Follow follow_;
  friend class Replica;   // puts the arrays a sequencer relays without sending them back
  std::string note_;   // the operation being applied's note
  std::map<std::string, std::string> answers_;   // lane route-inputs-2: a face's answer by the ids of what its step made (held again: the same answer)
  // lane route-inputs-2: AN ATTRIBUTE KEPT ON A READ OBJECT'S ROWS (OperationSignature::keeps): a stored object's in its package (by the copy that orders the
  // operations; a follower reads them from the dataset), a made object's in place. io keeps a manifold's homology; another attribute is refused.
  void keep_attribute(const std::shared_ptr<io::classes::Instance>& object, const std::string& attribute, const Json& value, State& s);
  std::optional<ScreenDirections> screen_;   // the directions the operation being applied gives (transient: set and cleared by `dispatch`)
  std::string gesture_;            // the open gesture: the last undo step's, or the last undo's or redo's (empty: none open)
  std::size_t history_limit_ = 200;
  std::int64_t steps_ = 0;         // the undo steps made so far (a step the limit dropped still counted): a host tells a new step from a joined one
  std::map<const void*, std::pair<std::shared_ptr<const void>, std::shared_ptr<const SurfaceNavigation>>> navigations_;
  std::map<const void*, std::pair<std::shared_ptr<const void>, std::shared_ptr<const GraphNavigation>>> graph_navigations_;
  std::map<std::string, std::shared_ptr<const std::vector<double>>> fields_;
};

}  // namespace nxr::session
