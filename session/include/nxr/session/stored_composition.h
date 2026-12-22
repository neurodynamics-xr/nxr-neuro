#pragma once
// A STORED COMPOSITION, READ BY THE CORE: a composition (Operators applied to Fields, describe.h) kept as a DEFINITION in a package (a model package's field of
// JSON text, one UTF-8 byte a cell, on a volume of that many cells) and made again from it, so a client holding only the core (a browser's session, a notebook)
// runs a released network by its name with no code of its own.
//
//   THE DEFINITION (version 1): {kind: "composition", version: 1, inputs: [names of the fields a run gives], operators: {key: spec}, steps: [{operator: key,
//   inputs: {role: ref}, output: label}], held: [labels], constants: {...}}
//     spec  {stored: name} (an operator of the package, by name) or {form, from, to, params, arrays, name}: an operator of a declared form made when it is read,
//           its manifolds `from` and `to` each {stored: name}, {input: name} (the manifold of a field the run gives) or {points: [[x, y, z], ...]}. A number or an
//           array of it may be {"$bind": name}: given by the run.
//     ref   "field:NAME" (a field of the package), "input:NAME" (a field the run gives), "step:LABEL" (an earlier step's output)
//
//   read_definition       the definition stored as the field `name` of the subject.
//   stored_composition    the Composition a definition describes, made from the subject's objects, the fields the run gives and its bindings (name -> number, list
//                         or nested list). std::invalid_argument names what is missing.
//   registered_bindings   THE PLACEMENT ARITHMETIC: from the registration's transition (its 12 numbers, row-major 3 x 4, the moving volume's mm to the template's mm)
//                         and the definition's `constants` ({patch, normalised_to_voxel}), the bindings `affine` (the 4 x 4 from the moving volume's voxels to the
//                         patch's voxels, 16 numbers), `placement_weights` (3 x 3) and `placement_bias` (3) of a run.
//   run_stored_composition  the whole run: read the definition, register the input volume on the package's registration target when the run gives none,
//                         make the bindings, check_fits, execute. Returns the held outputs by label.
//   stored_run_roles / stored_run_ids  the session's `run_stored_composition`: one role a held output (`outputs` in order, else held_0 ... of `count`), each made
//                         under the id its derivation gives (the transition, the inputs, the subject, the composition and the moving input), the same in every copy
//   describe_stored_composition  the same steps without executing: read the definition, make the bindings (the registration's when `moving_input` is named), check_fits,
//                         describe. THE ONE ENTRY an engine that is not the C++ engine (the page's) takes: the document it runs, the operators' arrays by id and the
//                         values of the fields the run reads (the inputs given and the package's), each read once.
#include <map>
#include <memory>
#include <string>
#include <vector>

#include "nxr/io/classes/classes.h"
#include "nxr/io/json_text.h"
#include "nxr/session/describe.h"

namespace nxr::session {

/** the field on a volume stored in a subject, as a made field on a made volume of the same lattice (an operator's manifolds lie in one subject: a run reads the image of
 *  another subject as made); any other field is returned as it is */
std::shared_ptr<io::classes::Field> detached_field(const std::shared_ptr<io::classes::Field>& field);
/** lane route-inputs-2: a lattice stored in a subject, as a made lattice of the same attributes and id (no longer held); any other manifold is returned as it is */
std::shared_ptr<io::classes::Manifold> detached_lattice(const std::shared_ptr<io::classes::Manifold>& volume);

io::Json read_definition(const std::shared_ptr<io::classes::Subject>& subject, const std::string& name = "composition");

Composition stored_composition(const std::shared_ptr<io::classes::Subject>& subject, const io::Json& definition,
                               const std::map<std::string, std::shared_ptr<io::classes::Field>>& inputs, const std::map<std::string, io::Json>& bindings = {});

std::map<std::string, io::Json> registered_bindings(const std::shared_ptr<io::classes::Subject>& subject, const io::Json& definition,
                                                    const std::shared_ptr<io::classes::Manifold>& moving, const std::vector<double>& transition);

struct StoredRun {
  io::Json definition;
  Composition composition;
  std::map<std::string, std::shared_ptr<io::classes::Instance>> outputs;   // by field id
  std::map<std::string, std::string> held;                                   // label -> field id
  io::Json record;                                                           // what the run measured (execute's record)
};

/** run the stored composition `name` of `subject` on `inputs` with the registration `transition` (12 numbers) of the input named `moving_input` */
StoredRun run_stored_composition(const std::shared_ptr<io::classes::Subject>& subject, const std::string& name,
                                 const std::map<std::string, std::shared_ptr<io::classes::Field>>& inputs, const std::string& moving_input,
                                 const std::vector<double>& transition);

std::vector<std::string> stored_run_roles(const io::Json& arguments);
io::Json stored_run_ids(const io::Json& arguments);

/** what an engine needs to run a stored composition: the description, and the values of the fields it reads that no step makes (by field id) */
struct StoredDescription {
  io::Json definition;
  Composition composition;
  Description description;   // the document ($defs.description) and the Operators' arrays by id
  std::map<std::string, std::shared_ptr<const io::classes::ArraySource>> inputs;   // the values of the fields read, by field id
};

/** the stored composition `name` of `subject`, checked and described (not run). When `moving_input` is not empty the registration `transition` (12 numbers) of that
 *  input gives the placement bindings; `bindings` (name -> number, list or nested list) are added over them. std::invalid_argument names what is missing. */
StoredDescription describe_stored_composition(const std::shared_ptr<io::classes::Subject>& subject, const std::string& name,
                                              const std::map<std::string, std::shared_ptr<io::classes::Field>>& inputs, const std::string& moving_input,
                                              const std::vector<double>& transition, const std::map<std::string, io::Json>& bindings = {});

}  // namespace nxr::session
