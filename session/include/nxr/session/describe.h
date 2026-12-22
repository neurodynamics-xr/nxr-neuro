#pragma once
// THE DESCRIPTION: the ONE way a computation reaches an engine (C++, PyTorch, TSL, WGSL), linear or not. Its input is the session's own objects; its output
// is the document an engine runs (io/schema/nxr.types.schema.json, $defs.description, version 1). JSON is never its input.
//
//   A COMPOSITION is Operators (io::classes::Operator, THE ONE OPERATOR CLASS: stored, made, or a function of a declared form) applied to Fields, by id: its
//   input Fields, and its steps, each an Operator, the fields it reads by role ("x"; and "y", "points", "add" where a form reads a second field) and the id
//   of the field it makes, which lies on the Operator's `to` manifold.
//   check_fits   ATTRIBUTES ONLY (no array is read): every Operator has a declared form; its `x` is a field given or made before it and lies on the
//                Operator's `from` manifold; the form's shape rules; its output on the `to` manifold (a convolution's lattice must be the `to` volume's
//                shape). Returns the fields' attributes, the inputs then each output in order. std::invalid_argument naming the operator:
//                "operator 'ID' (form, L-...): why".
//   describe     COMPOSE FIRST: a dense step whose output only the next dense step reads (not held), both over the same axis and their matrices in
//                memory, is composed with it into ONE Operator (`compose`), recorded in `composed`. Then the document {kind: "description", version: 1,
//                arrays [{id, dtype, shape}] (each Operator's arrays as "<operator id>/<role>"), fields [{id, name, manifold {id, kind lattice | points |
//                line | surface, shape [D, H, W] | count}, channels, value_type}] (a field's values [cells x channels], channels fastest, as io holds
//                them), operators [{id, name, form, library, linear, stored, from, to, inputs {role: field or array id}, params, output}], composed
//                [{operator, of, rules}], held, bytes {arrays, inputs, held, workspace, peak}}, with every array's and input field's source by id.
//   compose      outer ∘ inner as ONE Operator: only when both are declared LINEAR. Dense after dense is the matrices' product, or, when the product would
//                hold more numbers than the two factors (a map through fewer coordinates than either end has: an analysis then a synthesis), the two kept
//                apart as one `low_rank` Operator (left [out x rank], right [rank x in]): the smallest size; any other pair of matrices (sparse) through the
//                C++ engine (nxr::session::linear). Refused (std::invalid_argument): a nonlinear Operator, ends that do not meet, a form whose
//                composition has no declared form yet.
//   STEPS THAT GIVE OBJECTS OF ANY CLASS: a step may run an implementation (Step::operation) that gives manifolds, fields and operators; later steps read or apply them by
//                id. check_fits plans them from attributes (their signatures, nxr/core/operation.h), describe lists them under `operations` (each: the
//                operation, the function, its stated parameters, the ids it reads and gives) with every object's attributes under `objects`, their arrays
//                among `arrays` (shape null where only the run knows it), and records the chains of linear matrices it will compose when they are made
//                (`composed`, rule "planned"). The C++ engine runs each implementation by the library's callable (session/src/dispatch.cpp) and the
//                field steps between them as before.
#include <functional>
#include <map>
#include <memory>
#include <string>
#include <vector>

#include "nxr/io/classes/classes.h"
#include "nxr/io/json_text.h"

namespace nxr::session {

/** ONE STEP: an operation of the library applied to objects by id. Three ways to name it, one each:
 *    op                  an Operator object, applied to the fields it reads (`inputs`, role -> field id), making the field `output` (empty: a new UUIDv7) on its
 *                        `to` manifold (the form it is run by: its declared form)
 *    operator_id         the same, the Operator named by id: one given (Composition.objects) or made by an earlier step
 *    form + on           the same, the Operator of the library's named form `form` (expression, add, multiply, maximum, threshold) with `params`, from and to the
 *                        manifold `on` (given or made by an earlier step): built when that manifold exists
 *    operation           an IMPLEMENTATION RUN AS A STEP: the library row `operation` (L-...) and its C++ implementation `function` (empty: the row's one
 *                        signature), applied to the objects of any class `inputs` names by role, with `params`, making the objects of any class its signature
 *                        declares, each under `outputs[role]` (absent or empty: a new UUIDv7). check_fits knows each made object's attributes from the
 *                        signature and the inputs' attributes before anything runs.
 *  `name`: the output field's name, or the stem of the names of an implementation's made objects (empty: its id / the function's name).
 *  `over`: an implementation whose signature runs over pieces (OperationSignature::pieces) is run over the pieces of this partition Selection (an
 *  io classes::Selection::pieces of a line, given in Composition.objects), in batches the memory plan sizes from `memory` (the device bytes available to
 *  the step; 0: the engine's own statement, Engine::memory). */
struct Step {
  std::shared_ptr<io::classes::Operator> op;
  std::map<std::string, std::string> inputs;
  std::string output;
  std::string name;
  std::string operator_id;
  std::string form;
  std::string on;
  std::string operation;
  std::string function;
  io::Json params = io::Json::object();
  std::map<std::string, std::string> outputs;
  std::string over;
  std::int64_t memory = 0;
};

struct Composition {
  std::vector<std::shared_ptr<io::classes::Field>> fields;   // the input fields
  std::vector<Step> steps;
  std::vector<std::string> held;                              // what outlives the run: fields, or objects an implementation made (empty: the last step's output, or every object it made)
  std::vector<std::shared_ptr<io::classes::Instance>> objects;   // the other objects given (manifolds, operators, partition selections) that steps read, apply or run over by id
};

struct Description {
  io::Json document;                                                                  // $defs.description
  std::map<std::string, std::shared_ptr<const io::classes::ArraySource>> arrays;     // by id: the Operators' arrays and the input fields' values
};

/** the composition checked on attributes only; its fields' attributes (inputs, then each output in order) */
io::Json check_fits(const Composition& composition);

/** the composition, composed first, as the document an engine runs, with its arrays' sources by id */
Description describe(const Composition& composition);

/** THE C++ ENGINE (CPU): the composition described (composed first), then planned and run here on the process's threads. Values are held in the input
 *  fields' precision (float32 inputs: float32; any float64 input: double). THE PLAN (the same rules as the TSL engine's plan; a value joins a step only when
 *  it has one reader, is not held, and the step reads nothing made after its place): STACK, a channel_map whose added field is made by a channel_map without the
 *  rectifier or by an add of two fields runs with it as ONE matrix product over the stacked inputs, the biases summed; GATHER, an added field made by a
 *  neighbour_sum only that map reads is summed in the map's epilogue from the neighbour sum's input; EPILOGUE, an add, multiply, maximum or threshold whose
 *  running value only it reads runs in the epilogue of the step that makes that value.
 *  Returns the held outputs by id: a Field ([cells x channels], in memory, in the data_type the description states for it: the run's precision), or for a threshold a Selection of the cells it keeps (its binary field's
 *  1s). An expression's formulas read the manifold's coordinates and the step's input fields, each bound to the variable of its role's name (read at each cell, or
 *  broadcast when its manifold has one cell). Forms run here: expression, threshold, laplacian, add, multiply, maximum, dense (over channels, or over the cells into as many cells), sparse,
 *  neighbour_sum, restriction, convolution (with its epilogue), sample_at_points, channel_map, reduce (minimum, maximum), barrier_flow (L-M29: the start
 *  positions `x` flowed toward `target` under the non-crossing barrier on the from surface's faces, by flowToward in double; its measures in the record's
 *  `barrier_flows`); any other is refused naming it
 *  (std::invalid_argument) before anything runs. Every parameter of a form is stated in the document: check_fits refuses a missing one with no default (a
 *  convolution's kernel, a sample's outside, a reduction's rule) and the document writes the defaults the others take (stride, pad, transpose, relu).
 *  Each field's values are freed after the last step that reads them unless held, so the engine's memory follows the description's workspace.
 *  `record` (optional): what the run measured, {steps [one a planned step: {id, form, output, cells, channels, parts (the stacked channel maps),
 *  absorbed (the operators it took in), gathered (the neighbour sums), epilogue (the pointwise forms), seconds}], operators, seconds, peak_bytes (the most bytes
 *  of values, arrays and freed buffers kept for reuse the engine held at once), value_bytes (4 or 8), threads}. */
std::map<std::string, std::shared_ptr<io::classes::Instance>> execute(const Composition& composition, io::Json* record = nullptr);

/** THE ENGINES the session hands a description to: each states the forms it runs and runs a description (the composition and its description in; the held
 *  results, by id, out). The C++ engine registers itself first; `execute` gives a description to the first registered engine that runs every one of its forms.
 *  engine_for: that engine; std::invalid_argument naming the first operator whose form no engine runs ("operator 'ID' (form): not realised on the C++ engine yet"). */
struct Engine {
  std::string name;
  std::function<bool(const std::string& form)> runs;
  std::function<std::map<std::string, std::shared_ptr<io::classes::Instance>>(const Composition& composition, const Description& description, io::Json* record)> run;
  std::function<std::int64_t()> memory;   // the bytes its device holds for a run (the memory plan of a step over pieces); null: not stated
};
void register_engine(Engine engine);
const std::vector<Engine>& engines();
const Engine& engine_for(const io::Json& description);
/** THE OUTPUT VOLUME OF A CONVOLUTION (form `convolution`, L-F02): the lattice a kernel of `kernel` voxels a side, stepping `stride` voxels, with `pad` zero voxels
 *  on every side, makes from `input` (a volume), or, `transpose`d, from the lattice it is the adjoint of. Its shape follows torch's conv3d / conv_transpose3d
 *  (forward (n + 2 pad - kernel) / stride + 1 with the division floored; transposed (n - 1) stride - 2 pad + kernel). It is PLACED so that each output voxel
 *  sits where the window it reads is centred: forward, output voxel o is at the input's voxel index `stride o + (kernel - 1) / 2 - pad` along each axis; transposed,
 *  the input's index is `(o + pad - (kernel - 1) / 2) / stride`; the output's voxel-to-mm is the input's composed with that map, its axes and frame the input's.
 *  check_fits refuses a convolution whose to volume is placed otherwise. Error(std::invalid_argument) for a manifold that is no volume or a lattice smaller than
 *  the kernel. */
std::shared_ptr<io::classes::Manifold> convolution_grid(const std::shared_ptr<io::classes::Manifold>& input, std::int64_t kernel, std::int64_t stride, std::int64_t pad,
                                                        bool transpose, const std::string& name = "", const std::string& id = "");

/** outer ∘ inner as one Operator (made: not stored, `id` or a new UUIDv7); refused unless both are linear */
std::shared_ptr<io::classes::Operator> compose(const std::shared_ptr<io::classes::Operator>& outer, const std::shared_ptr<io::classes::Operator>& inner,
                                               const std::string& name = "", const std::string& id = "");

}  // namespace nxr::session
