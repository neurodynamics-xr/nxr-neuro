#pragma once
// A PIPELINE RUN BY THE SESSION: a named composition of operations on the four classes, written in YAML (pipelines/definitions/), run on a subject.
//
//   read        the definition (by name or path), its parameters: the defaults, then a preset's, then the ones given (a name it does not declare is
//               refused); written out for them (`for:` repeats, `when:` conditions, `one_of`);
//   find        each input through the subject's objects, by its class, its kind and its `where` (a name, `$parameter` or `${parameter}` in it; no name:
//               the subject's one object of that class and kind). An input missing and `made_by` another pipeline is made by running that pipeline
//               first; else refused with the input's hint;
//   look up     each step's outputs by their DERIVATION (the operation's library row, its inputs by port, its parameters, the code: the pipeline's
//               name and version) in the subject's store: found, the stored objects are the step's outputs and nothing is computed;
//   compute     otherwise the step's operation, through its realisation (a session make or an engine form), each output made under the id its
//               derivation gives (`made_id`), so a later run finds it;
//   REFERENCES  an input that states `reference: true` is found in the `references` (the subjects opened by reference: a released model package) when the run's subject has
//               none of that name; it is read there and never copied; a derivation names it by its id in its parameters (the store holds no object of another subject);
//   keep        each declared output by the caller's STORE OPTION (nxr/io/store_option.h; the default: the outputs to the subject, the intermediates held for the
//               run): `subject` written to the subject's store with its derivation, named as the definition names it (manifolds first, then fields and selections,
//               then operators: what an object names is kept before it); `session` held in the session's objects in play; `run` returned only. What a written
//               object was derived through and is not written itself is kept as a RECIPE (its rows and derivation, no arrays); a manifold a written object lies
//               on is written with it; what one step makes is written whole once any of it is (a step is found when every output it names is).
//   lazily      a step is run only when what it makes is needed (an output, or an input of a step that is computed): a step whose outputs are found is not
//               computed and what only it reads is not made.
//   look up     a step's outputs by their derived ids: this run's held objects, then the session's objects in play, then the subject's store (written objects
//               only: a recipe is never a hit).
//   missing     an input found as a recipe (not written) is made again from its derivation (`recompute`, said with its recipe and its bytes) or refused
//               (`refuse`), by the caller's option.
//
// No time loop yet: a definition with a chunk loop (`chunks:`) is refused, naming it. A step whose node has no realisation in the session is refused
// naming it, before anything is computed.
#include <map>
#include <memory>
#include <optional>
#include <string>
#include <vector>

#include "nxr/io/classes/classes.h"
#include "nxr/io/json_text.h"
#include "nxr/io/object_store.h"
#include "nxr/io/store_option.h"

#include <mutex>

namespace nxr::session {

class Session;

/** THE DERIVATIONS OF THE OBJECTS A SESSION'S PIPELINES MADE (computed, not found), by the made object's id: what a later store of a held object keeps it with,
 *  so that a later run finds it. Owned by a Session and released with it; a run given no session keeps its own for the run's length. */
class Derivations {
 public:
  struct Made { io::Derivation derivation; std::string output; std::string node; };   // node: the registered node that ran it (kept with it, outside its id)
  void remember(const std::string& id, const io::Derivation& derivation, const std::string& output, const std::string& node = "");
  std::optional<Made> made(const std::string& id) const;
  std::size_t size() const;
 private:
  mutable std::mutex lock_;
  std::map<std::string, Made> by_id_;
};

struct PipelineRun {
  std::string pipeline;
  io::Json parameters = io::Json::object();                                     // as resolved: defaults, preset, given
  std::map<std::string, std::shared_ptr<io::classes::Instance>> outputs;        // by the definition's output name
  std::map<std::string, std::string> names;                                     // output name -> the name it is kept under
  std::vector<std::string> computed, found;                                     // the steps (node names) computed, and those found by derivation
  io::Json stored = io::Json::array();                                          // what was written, held or kept as a recipe: {name, id, state (written | held | recipe), option}
  io::Json recomputed = io::Json::array();                                      // the inputs found as recipes and made again (`missing: recompute`): {input, id, recipe, bytes}
};

/** run the pipeline `name_or_path` on `subject` with `parameters` (and the preset `preset`, empty: none); its declared outputs kept in the subject's
 *  store. std::invalid_argument (or io::Error) with the reason for a definition, an input or a parameter that does not fit. */
/** `missing`: what the run does with an input it needs that was not written (found as a RECIPE: its rows and derivation, no arrays) or that is absent and made by
 *  another pipeline: `recompute` (the default: the recipe is run, its inputs found the same way, and what it does and the bytes it makes are said in `recomputed`;
 *  the absent input made by its pipeline) or `refuse` (refused before any step is computed, naming the input, its recipe and the bytes it would make). Refused in
 *  both: a recipe whose operation no node of the session realises, or whose inputs are neither written nor recipes. */
/** `store`: the caller's store options (a name the definition does not make is refused, naming the names it makes; `NAME=file:<path>` writes that object, an output or
 *  an intermediate, to an object file by save_object and not to the subject; `file:` as the default or the intermediates' option is refused: a file holds one object;
 *  `session` needs a session). `session`: the session whose objects in play are looked up (by derived id) and that holds what is stored `session`,
 *  and whose derivations record what this run made; null: none (the run keeps its derivations for its own length). */
PipelineRun run_pipeline(const std::shared_ptr<io::classes::Subject>& subject, const std::string& name_or_path,
                         const io::Json& parameters = io::Json::object(), const std::string& preset = "",
                         const std::vector<std::shared_ptr<io::classes::Subject>>& references = {},
                         const io::StoreOptions& store = {}, Session* session = nullptr, io::Missing missing = io::Missing::recompute);

/** keep `object` in `subject`'s store under `kept_as` with its derivation (and every object its records name that a pipeline made, with theirs, from
 *  `derivations`): `written`, its arrays written (a made volume, surface or points with its placement); `recipe`, its rows and derivation only, no array read or written. */
void keep_made_with_derivation(const std::shared_ptr<io::classes::Subject>& subject, const std::string& kept_as,
                               const std::shared_ptr<io::classes::Instance>& object, const std::string& created_by, const Derivations& derivations,
                               io::StoredState state = io::StoredState::written);

/** A RECIPE MADE AGAIN: the object `id` of `subject`'s store, kept as a recipe (its rows and derivation, no arrays), made again from its derivation under the same id
 *  (`missing: recompute`), its recipe inputs made the same way; the node run is the one recorded with it (the store's made_by_node), else the step of the pipeline its
 *  code names, else the one node the session realises for its operation that takes those inputs and makes one output. `refuse`: refused, naming `what`, its recipe and
 *  the bytes it would make. What it made is remembered in `derivations` and said in `recomputed` ({input: what, id, recipe, bytes}) when given; it is held by the
 *  caller, never written (its recipe stays). The one way a recipe is made again: run_pipeline's inputs and the session's read of an object both call it. */
std::shared_ptr<io::classes::Instance> remake_recipe(const std::shared_ptr<io::classes::Subject>& subject, const std::string& id, const std::string& what, io::Missing missing,
                                                     Derivations& derivations, io::Json* recomputed = nullptr);

/** the nodes the session realises (each: its operation's library row), so a caller can say which pipelines run on the session */
std::map<std::string, std::string> realised_nodes();

}  // namespace nxr::session
