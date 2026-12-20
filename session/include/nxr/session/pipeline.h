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
//   keep        each declared output in the subject's store with its derivation, named as the definition names it (manifolds first, then fields and
//               selections, then operators: what an object names is kept before it).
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

namespace nxr::session {

struct PipelineRun {
  std::string pipeline;
  io::Json parameters = io::Json::object();                                     // as resolved: defaults, preset, given
  std::map<std::string, std::shared_ptr<io::classes::Instance>> outputs;        // by the definition's output name
  std::map<std::string, std::string> names;                                     // output name -> the name it is kept under
  std::vector<std::string> computed, found;                                     // the steps (node names) computed, and those found by derivation
};

/** run the pipeline `name_or_path` on `subject` with `parameters` (and the preset `preset`, empty: none); its declared outputs kept in the subject's
 *  store. std::invalid_argument (or io::Error) with the reason for a definition, an input or a parameter that does not fit. */
PipelineRun run_pipeline(const std::shared_ptr<io::classes::Subject>& subject, const std::string& name_or_path,
                         const io::Json& parameters = io::Json::object(), const std::string& preset = "",
                         const std::vector<std::shared_ptr<io::classes::Subject>>& references = {});

/** THE DERIVATION AN OBJECT WAS MADE BY, for every object a pipeline of the session made in this process (computed, not found): a later store of a held object
 *  keeps it (`keep_made_with_derivation`), so that a later run finds the object by its derivation. */
struct MadeDerivation { io::Derivation derivation; std::string output; };
void remember_derivation(const std::string& id, const io::Derivation& derivation, const std::string& output);
std::optional<MadeDerivation> derivation_made(const std::string& id);
/** keep `object` in `subject`'s store under `kept_as` with its derivation (and every object its records name that a pipeline made, with theirs), its arrays
 *  written; a made volume, surface or points with its placement. */
void keep_made_with_derivation(const std::shared_ptr<io::classes::Subject>& subject, const std::string& kept_as,
                               const std::shared_ptr<io::classes::Instance>& object, const std::string& created_by);

/** the nodes the session realises (each: its operation's library row), so a caller can say which pipelines run on the session */
std::map<std::string, std::string> realised_nodes();

}  // namespace nxr::session
