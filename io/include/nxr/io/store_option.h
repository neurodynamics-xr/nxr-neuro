// nxr-io — THE STORE OPTION: where an object goes when the step that makes it ends, the caller's choice for every object of a run (never a definition's or a node's).
//
//   subject        stored in the subject package: its rows, its derivation and its arrays
//   file:<path>    stored in an object file at the path (save_object), its derivation in its rows
//   session        held in the session as a made object (in play), stored only if the caller later stores it
//   run            held only while the run lasts, then released
//
// A run's store options are a default for its outputs (what the definition gives back), a default for its intermediates (every other object it makes), and
// exceptions by name. The default everywhere: the outputs to the subject, the intermediates held for the run. The option never enters a cache key, a
// derivation or an id: where an object is stored does not change what it is.
//
// An object's STORED STATE: `written` (its rows and arrays are in the store), or `recipe` (its rows and its derivation only, no arrays: an unwritten input of a
// written output, kept so that the store never names an input it has no row for and a later run can make it again).
//
// `missing`: what a run does with an input it needs whose arrays were not written (a recipe) or that is absent: `recompute` (the default: the recipe is run,
// stating what it runs and its cost), or `refuse` (before anything is computed, naming the object and the recipe that would make it).
#pragma once
#include <map>
#include <string>
#include <vector>

#include "nxr/io/json_text.h"

namespace nxr::io {

enum class StoreTarget { subject, file, session, run };

struct StoreOption {
  StoreTarget target = StoreTarget::subject;
  std::string path;                                   // the object file's path (target file only)
  // `subject`, `file:<path>`, `session` or `run`; anything else is refused, naming the values
  static StoreOption parse(const std::string& text);
  std::string text() const;
  bool stored() const { return target == StoreTarget::subject || target == StoreTarget::file; }   // written somewhere (subject or file), not only held
  bool operator==(const StoreOption& o) const { return target == o.target && path == o.path; }
  bool operator!=(const StoreOption& o) const { return !(*this == o); }
};

struct StoreOptions {
  StoreOption outputs;                                // the outputs' default: subject
  StoreOption intermediates{StoreTarget::run, {}};    // the intermediates' default: held for the run
  std::map<std::string, StoreOption> by_name;         // an object's own option, by the name the definition gives it
  // an output's option (its own, else the outputs' default); an intermediate's (its own, else the intermediates' default)
  const StoreOption& for_output(const std::string& name) const;
  const StoreOption& for_intermediate(const std::string& name) const;
  // `NAME=VALUE` (the command line's --store); `default` and `intermediates` as NAME set the two defaults
  void assign(const std::string& name_equals_value);
  // {"default": V, "intermediates": V, NAME: V, ...}; null or absent: the defaults
  static StoreOptions from_json(const Json& j);
  Json to_json() const;
  // the names given that are not among `made` (the objects the definition makes), for the caller's refusal
  std::vector<std::string> unknown(const std::vector<std::string>& made) const;
  bool is_default() const { return outputs == StoreOption{} && intermediates == StoreOption{StoreTarget::run, {}} && by_name.empty(); }
};

enum class Missing { recompute, refuse };
Missing missing_from(const std::string& text);        // `recompute` or `refuse`; anything else refused
std::string text(Missing m);

enum class StoredState { written, recipe };
StoredState stored_state_from(const std::string& text);   // `written` or `recipe`
std::string text(StoredState s);

}  // namespace nxr::io
