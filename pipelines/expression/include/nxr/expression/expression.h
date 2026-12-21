// DEPRECATED (2026-12-16): the expression checker and executor are no longer the route for computation. Computation is the session's
// (session/): its operations on the four classes, checked from the objects' attributes, their arrays held where they live (the GPU source).
// Kept until the session's operations replace what calls it; nothing new is built on it.
// nxr-expression — AN EXPRESSION OF NODES AND ITS CHECK. The spec: docs/specs/2026-11-17-compute-and-run.md, section 3.3.
//
// A `Expression` is the steps of a pipeline definition without the inputs' finding and the outputs' storing: named inputs, parameters, uses of registered nodes in
// three sections (`before` once, on arrays · `chunks` on every block · `after` once, on what the blocks reduced), named outputs. An expression is a pure function.
//
// `check` is the executor's whole plan, made on TYPES alone before any data flows (ARCHITECTURE.md, part 2): it refuses a bad arrow with the use, the port and the
// reason, and gives back what the executor needs, composed from the nodes' own declarations:
//   - the arrows: each node's `plan` on its inputs' types (value type, rows, manifolds, units); D106 (a linear map after a non-linear node is refused);
//   - the kinds by section (a chunk or accumulate node only in `chunks`; a `before` node takes no streamed value; an `after` node takes no block);
//   - the traits (every node declares them; a `stateful` node is refused where blocks may come out of order);
//   - the OVERLAP, composed backwards over the chunk nodes: with h(n) the overlap node n needs and keep(n) the overlap it must leave for its consumers,
//       keep(n) = max over the chunk nodes c reading n of (h(c) + keep(c)),   0 for a node read only by accumulate nodes or outputs;
//       the loop's overlap = max over the nodes reading a streamed input of (h(n) + keep(n));
//   - the retiming (the frame tiling): the nodes after it run on frames, and none of them may need an overlap.
#pragma once
#include <memory>
#include <optional>
#include <string>
#include <vector>

#include "nxr/expression/dispatch.h"
#include "nxr/expression/node.h"

namespace nxr::expression {

/** one use of a node: `in` maps the node's input ports to value names, `with` its parameters to a value or "$name" (an expression parameter), `out` names its outputs in the node's order */
struct Use {
  std::string node;
  std::map<std::string, std::string> in;
  Json with = Json::object();
  std::vector<std::string> out;
};

struct Expression {
  std::string name;
  int version = 1;
  std::string text;                                  // its canonical text; sha256(text) goes into the provenance (the runner's job)
  std::vector<std::string> inputs, outputs;          // value names
  Json parameters = Json::object();                  // name -> default, or {default, meaning, unit}
  std::vector<Use> before, chunks, after;
};
/** an expression from its JSON form {name, version, inputs: [..], outputs: [..], parameters: {..}, before|chunks|after: [{node, in: {..}, with: {..}, out: name | [names]}]}; faults refused naming where */
Expression expression_from_json(const Json& doc);

enum class Section { before, chunks, after };
const char* to_string(Section s);

/** one node as checked: where it sits, its resolved parameters, its inputs' types, what it makes, and the overlap it needs and must keep */
struct CheckedNode {
  std::shared_ptr<const NodeSpec> spec;
  Section section = Section::chunks;
  std::string label;                                 // "chunks[2] spectral.psd", for messages
  Json params;                                       // every parameter resolved (default, then `with`, $names replaced)
  std::map<std::string, std::string> in;             // input port -> value name
  std::map<std::string, std::string> out;            // output port -> value name
  Types in_types;                                    // the types of the inputs present, by port
  Planned planned;
  std::int64_t keep = 0;                             // the overlap it leaves on each side for the chunk nodes after it
  bool uses_step() const { return spec->kind == Kind::accumulate || spec->traits.time == TimeBehaviour::stateful; }
};

/** an expression checked on types: immutable once returned, read by `Execution`. It holds copies of its nodes' specs, so it does not depend on the registry afterwards. */
struct Checked {
  std::string name;
  Json parameters;                                   // the expression's parameters, resolved
  std::vector<CheckedNode> nodes;                    // flat: before, then chunks, then after
  Types values;                                      // every value's type: the inputs and what the nodes make
  std::vector<std::string> inputs, outputs;
  std::int64_t overlap = 0;                             // what each block handed to the executor must carry on each side
  std::int64_t align = 0;                            // the grid (samples) the run's span snaps to: the largest a node asks (Planned::align); 0: none
  std::vector<std::size_t> loop;                     // the indices (into `nodes`) of the chunks section, in order
  std::size_t tail = 0;                              // loop positions [0, tail) run on the whole block; the pointwise rest on sub-blocks (after the last node that needs an overlap)
  std::optional<std::size_t> retime;                 // the loop position of the retiming node, if any: the nodes after it run on blocks of frames
  std::map<std::string, std::size_t> last_use;       // value -> the loop position of its last reader (an expression output is never released)
  bool has_state = false;                            // a stateful or accumulate node: blocks must meet in time order

  /** the plan as a person reads it (`--dry-run`): each use with its parameters and what it makes, the overlap, the outputs */
  std::string text() const;
};

/** every arrow checked before any data: refuses (invalid_argument) with the use, the port and the reason.
 *  `inputs` types every expression input (streamed ones with axis samples); `params` sets the expression's parameters (unknown names refused). */
Checked check(const Expression& g, const Types& inputs, const Json& params = Json::object(), const Registry& registry = nxr::expression::registry(), const DispatchContext& ctx = {});

}  // namespace nxr::expression
