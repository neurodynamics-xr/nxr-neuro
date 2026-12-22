#pragma once
// THE GENERIC DISPATCH (session-internal): runs a composition whose steps give objects of any class, on the C++ engine.
//   gives_objects     a composition with a step that runs an implementation (Step::operation), names an Operator by id or a form on a manifold, or with
//                     objects given beside its fields: described and checked by the plan (description.cpp), run here
//   run_operation     ONE implementation run as a step, from its entry of the description's `operations`: the arrays it reads (each read in place when it is
//                     in memory), its parameters as stated (with the attributes the plan stated), the library's callable (an ArrayCallable bound by the
//                     toolbox that holds the maths), and the objects it gives built from its arrays, by the ids and attributes the plan gave them.
//                     No operation is named here: what is read and made comes from the entry alone.
//   execute_staged    the composition in order: each implementation by run_operation; each run of field steps between them as ONE composition of Operators
//                     on fields (describe, compose first, the C++ engine), its outputs that later steps read or that are held kept
//   gives_object      whether a step makes a made object of its signature: always, but an optional one, made when the step names its id or when the read
//                     object of the same role is left out
//   stated_parameters a step's parameters as the plan states them (each stated or its fallback, of its kind; formulas canonical), refused with the reason
//   made_roles        the roles a step makes, in the signature's order: a list's roles role_0 .. role_{n-1}, its count a formula of the stated whole
//                     parameters and the read lists' lengths (`<role>_count`), so the roles are known from the step alone
//   made_ids          THE ONE DERIVATION OF MADE IDS: the made objects' ids from the library row, the objects read (a list in its order), the stated parameters but
//                     labels and the implementation: the same step gives the same ids in every copy and every run. A made manifold io derives from the
//                     attributes of what the step reads (a volume's slice, a product's factor) keeps io's own id: the same object wherever it is made
//   THE FACES' NAMES  the names the faces (command line, Python, WebAssembly, a pipeline) apply an implementation by, read from the library rows
//                     (OperationSignature::faces; no table here): face_step turns a face's arguments into a step (the arguments that name objects become its
//                     reads by role, a list of ids a list role's entries, the others its parameters; a name with a selector picks the row by the selector's one
//                     key and takes its entries as parameters); face_ids gives its made objects' ids (made_ids); run_face runs it as a one-step composition
//                     and gives the made objects, and its answer when the signature declares one.
//   answer_of         a run's answers by step, from execute_staged's record
#include <functional>
#include <map>
#include <memory>
#include <stdexcept>
#include <string>

#include "nxr/core/operation.h"
#include "nxr/io/classes/classes.h"
#include "nxr/session/describe.h"

namespace nxr::session {

bool gives_objects(const Composition& composition);

namespace dispatch {

/** every toolbox's implementations run as steps, bound into the library (once; again does nothing) */
void bind_implementations();
/** lane loop-wiring-2: THE BYTES THE ROUTE HAS READ from arrays not held in memory (a store, a file), and from every region read (OperationObject::regions), since
 *  the process started: a step's own count is in its record ("bytes_read") */
std::int64_t bytes_read();
/** lane loop-wiring-2: RESUMING A STOPPED RUN (the grid loop's design, item 7). `request_stop` asks the step over pieces that is running (or the next one to
 *  run) to stop at its next batch boundary: what it holds then (the gathered `cells` / `each` rows of the batches done, the running `sum`s, what it keeps
 *  between batches and the next batch's first piece) is kept under the step's entry, and the run is refused with `Stopped`. The same composition run
 *  again resumes there: pieces are independent and summed in batch order, so the result is the uninterrupted run's. The stage record states the batches
 *  done before the run resumed ("resumed_after"). `discard_stopped` drops every kept state (a run that is not to be resumed). */
struct Stopped : std::runtime_error {
  using std::runtime_error::runtime_error;
};
void request_stop();
void discard_stopped();
/** the steps whose state is kept to be resumed */
std::size_t stopped_runs();

/** returns the step's answer (null when its signature declares none) */
/** `pieces_record`: for a step over pieces, {partition, pieces, batch, batches, piece_bytes, memory} (left untouched otherwise) */
io::Json run_operation(const io::Json& entry, std::map<std::string, std::shared_ptr<io::classes::Instance>>& objects, io::Json* pieces_record = nullptr);

std::map<std::string, std::shared_ptr<io::classes::Instance>> execute_staged(const Composition& composition, io::Json* record);

bool gives_object(const operators::OperationSignature& signature, const operators::OperationObject& made, const Step& step);

io::Json stated_parameters(const operators::OperationSignature& signature, const io::Json& params, const std::string& where);

std::vector<std::pair<const operators::OperationObject*, std::string>> made_roles(const operators::OperationSignature& signature, const Step& step);

/** an object found by id (the session's, a composition's); null when there is none */
using ObjectLookup = std::function<std::shared_ptr<io::classes::Instance>(const std::string& id)>;

/** `object`: how the objects the step reads are found, for a made object whose id io derives from them (io_derived_manifolds); not needed otherwise */
io::Json made_ids(const operators::OperationSignature& signature, const Step& step, const ObjectLookup& object);
io::Json made_ids(const operators::OperationSignature& signature, const Step& step);

// ── lane route-products: MADE MANIFOLDS IO DERIVES ──
/** whether a made object is one io derives from the attributes of the objects the step reads (OperationObject kind "slice" or "factor"): its id is io's */
bool io_derived(const operators::OperationObject& made);
/** the made manifolds io derives, by role, in the signature's order: kind "slice" (io's Manifold::slice of the read lattice `on` at the stated text parameter
 *  `axis` and whole parameter `index`), kind "factor" (`on` "role.N": the factor N of a product read or made before it by the step). `reads` the step's read
 *  objects' ids by role, `params` its stated parameters, `object` finds the read objects. std::invalid_argument with the reason (io's refusals included). */
std::map<std::string, std::shared_ptr<io::classes::Manifold>> io_derived_manifolds(const operators::OperationSignature& signature, const io::Json& reads,
                                                                                     const io::Json& params, const ObjectLookup& object);

// ── lane route-products-2: A LINE'S COORDINATES AS AN ARRAY ──
/** the array "coordinates" a manifold read offers (float64 [n]): a closed-form line's origin + k spacing, or the positions of points of one coordinate ([n] or
 *  [n x 1]); null, with `why` set, for any other manifold */
std::shared_ptr<const io::classes::ArraySource> line_coordinates(const io::classes::Manifold& manifold, std::string& why);

/** the signature of the implementation a step names: its function; the row's one signature; or, with several and none named, the one alone whose every read that is
 *  neither optional nor derived the step names. Null when none or several fit */
const operators::OperationSignature* signature_named(const Step& step);
/** the signature of the implementation a step names (signature_named); std::invalid_argument naming the step otherwise */
const operators::OperationSignature& signature_of(const Step& step);

bool is_face_name(const std::string& name);
/** every face name the library rows declare */
std::vector<std::string> face_names();
Step face_step(const std::string& name, const io::Json& arguments);
io::Json face_ids(const std::string& name, const io::Json& arguments, const ObjectLookup& object = {});
/** the made objects' roles of a face's call (list roles expanded) */
std::vector<std::string> face_roles(const std::string& name, const io::Json& arguments);
struct FaceRun {
  std::vector<std::shared_ptr<io::classes::Instance>> made;
  io::Json answer;   // null when the signature declares none
};
FaceRun run_face(const std::string& name, const io::Json& arguments, const std::function<std::shared_ptr<io::classes::Instance>(const std::string&)>& object);
/** lane route-inputs-2: WHAT A STEP KEEPS (OperationSignature::keeps): the read object, the attribute and its value; the session keeps it on the object's rows */
using Keeper = std::function<void(const std::shared_ptr<io::classes::Instance>& object, const std::string& attribute, const io::Json& value)>;
/** run_face, answering from the reads' attributes when they state them (answered_by), running on a product's factors first (by_factors), and handing what it
 *  keeps to `keep` (keeps; nothing is kept when `keep` is empty) */
FaceRun run_face(const std::string& name, const io::Json& arguments, const std::function<std::shared_ptr<io::classes::Instance>(const std::string&)>& object, const Keeper& keep);

}  // namespace dispatch
}  // namespace nxr::session
