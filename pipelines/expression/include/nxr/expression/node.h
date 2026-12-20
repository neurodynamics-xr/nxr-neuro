// DEPRECATED (2026-12-16): the expression checker and executor are no longer the route for computation. Computation is the session's
// (session/): its operations on the four classes, checked from the objects' attributes, their arrays held where they live (the GPU source).
// Kept until the session's operations replace what calls it; nothing new is built on it.
// nxr-expression — A NODE: one pure function of matrices with typed ports, parameters with defaults, declared traits, and the reference it is held equal to.
// The spec: docs/specs/2026-11-17-compute-and-run.md, sections 2 and 3.2. A node's functions are called only through `dispatch` (dispatch.h).
//
//   kind   array        once, on whole arrays (a node in `before`, or in `after`)
//          chunk        on every block: pointwise or windowed (`chunk`), or stateful (`start` + `step`)
//          accumulate   `start`, `step` over the blocks in time order, `finish`: a reduction over a time partition (a measurement over a partition, never a
//                       bespoke accumulator: the cardinal rule of ARCHITECTURE.md)
//
// `NodeTraits` is the declaration every node makes where it is registered (ARCHITECTURE.md, "Backends and node traits"). pipelines/registry.h holds the same
// declaration for the runner's steps; the two are one when the runner is split (spec step C5).
#pragma once
#include <any>
#include <functional>
#include <map>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "nxr/expression/signature.h"
#include "nxr/expression/types.h"

namespace nxr::expression {

/** How a node depends on time. A node must DECLARE one. */
enum class TimeBehaviour {
  undeclared,   // not yet declared: refused
  pointwise,    // each timestep is computed on its own: any block split or order gives the same values
  windowed,     // each timestep needs a halo or window around it: the rule is stated in `window_rule`
  stateful      // carries state forward in time: blocks must meet in time order
};
enum class Precision { undeclared, float32, float64 };
enum class OutputPrecision {
  undeclared,
  follows_input,   // the output has the precision of the node's input (stored precision follows the input)
  float64          // the output is double whatever the input is (an accumulated statistic, a table of events)
};
struct NodeTraits {
  TimeBehaviour time = TimeBehaviour::undeclared;
  std::string window_rule;                              // windowed: the halo or window, in words and units; empty otherwise
  Precision computes_in = Precision::undeclared;        // the precision its arithmetic runs in
  OutputPrecision output = OutputPrecision::undeclared;
  bool uncertain = false;                               // the classification is a judgement the maintainers should confirm
  std::string note;                                     // why, in a sentence
  /** TYPED AXES (opt in): every output this node's plan gives is `typed`, and each factor of its domain (an operator's target too) is a stored manifold (Form::id), the members of a
   *  stored selection or of one the run makes (Form::members), a restriction of such a manifold by such a selection or one of its members (`<selection>#<member>`, Form::restricted), or a line
   *  the node makes FROM a stored line by a transform, which io stores by key (Form::made with made_from). The runner refuses any other axis at preparation, before data flows, and writes the
   *  axes' links when it stores the output. A selection the run makes is named `<node>.<port>`. */
  bool typed_axes = false;
  bool declared() const { return time != TimeBehaviour::undeclared && computes_in != Precision::undeclared && output != OutputPrecision::undeclared && (time != TimeBehaviour::windowed || !window_rule.empty()); }
};
inline NodeTraits node_traits(TimeBehaviour time, Precision computes_in, OutputPrecision output, std::string note, std::string window_rule = {}, bool uncertain = false) {
  NodeTraits t;
  t.time = time; t.computes_in = computes_in; t.output = output; t.note = std::move(note); t.window_rule = std::move(window_rule); t.uncertain = uncertain;
  return t;
}
const char* to_string(TimeBehaviour t);
const char* to_string(Precision p);
const char* to_string(OutputPrecision p);

enum class Kind { array, chunk, accumulate };
const char* to_string(Kind k);

/** an input port. `many`: the port takes a LIST of values, in order: a definition wires `<port>.0`, `<port>.1`, ... (written `in: {<port>: {for: {band: $bands}, each: "x_{band}"}}`), and the node reads
 *  them in that order (`many_inputs`); one at least unless `optional`. */
struct PortSpec { std::string name, meaning; bool optional = false; bool many = false; };
/** the wired values of a `many` port, in order: the keys `<port>.0`, `<port>.1`, ... of a node's inputs (a missing index ends the list) */
template <class Map> std::vector<typename Map::const_iterator> many_inputs(const Map& in, const std::string& port) {
  std::vector<typename Map::const_iterator> out;
  for (std::size_t i = 0;; ++i) {
    const auto it = in.find(port + "." + std::to_string(i));
    if (it == in.end()) break;
    out.push_back(it);
  }
  return out;
}
/** the port a wired key names: `<port>` itself, or the `many` port `<port>` of a key `<port>.<index>` */
std::string port_of_key(const std::string& key);
/** a parameter: its default (null: the caller must set it, unless `optional`), meaning and unit; the command line's help is made from these. `optional`: null is a value, "not given": the node decides what that means (a pipeline's optional bound) */
struct ParamSpec { std::string name; Json def; std::string meaning, unit; std::vector<std::string> choices; bool optional = false; };

/** what a node's plan gives back: the outputs' types (by output port name) and the halo it needs on each side (a chunk node), or to the RIGHT only (an accumulate node that forms segments longer than a block: a segment family's n - 1; the node reads own + right columns, `Place` says where the span ends); 0 otherwise */
struct Planned {
  Types out;
  std::int64_t halo = 0;
  std::int64_t align = 0;   // samples: the grid the run's span must snap to (a power of two on the line's tiles; 0: none). `check` takes the largest over the expression (Checked::align)
};
/** node-held constants shared between nodes that ask for the same key (a bound operator built once: the Studio's "uploaded once") */
using Shared = std::map<std::string, std::any>;

struct NodeSpec {
  std::string name;                       // grouped: "spectral.psd"
  Kind kind = Kind::chunk;
  std::vector<PortSpec> inputs, outputs;
  std::vector<ParamSpec> parameters;
  NodeTraits traits;
  /** the node's SIGNATURE (signature.h): its move and its ports' types with manifold variables. The checker runs it beside `plan` when every input is typed (types.h `typed`); a node
   *  without one is checked by its `plan` alone. `Registry::add` gives a node the built-in signature of its name (signatures.cpp) when the ports match. */
  std::optional<Signature> signature;
  bool linear_map = false;                // a linear map (a kernel, a form's operator): refused after a non-linear node (D106)
  /** the node reads a Hodge-Dirac package's FULL forms: the runner, which binds a package input (an operator of kind eigenvectors) as its basis, also reads the package's 2-form parts
   *  (`<stem>_forms2`) and the options its intrinsic complex was built with into the same constant (meta `forms2`, `forms2_shape`, `complex`). Preparation only: no port, no type. */
  bool reads_package_forms = false;
  /** the node applies the channels' projectors the CALLER chose to a stored chunk FFT it reads (the runner hands them with it, `meta.projectors`, and keys the result on them): a projector
   *  is a linear map of the channels, so on the coefficients, bin by bin, it equals applying it before the transform. Preparation only: no port, no type. */
  bool applies_projectors = false;
  /** the node's outputs are constants of its inputs (a composition made once a run, as a kernel written in a cortex's eigenmode coordinates): the runner keys a use on what it reads
   *  (found inputs by their ids and the values handed, made values by the steps that made them with their parameters), STORES its outputs together under that key as operators of
   *  this kind (one part an output), and on a later run that finds every part hands them in place of running the node and the steps only it read. Empty: not stored. The node
   *  itself stays a pure function of arrays; preparation only: no port, no type. */
  std::string stored_by_key;
  std::string matches, description;       // the reference it is held equal to; one sentence

  /** PLAN: the arrows, on types only. `in` holds the types of the inputs that are present; `params` every parameter resolved. Refuses with refuse("...") naming the port and the reason. */
  /** the outputs a use with these parameters makes, a subset of `outputs` (a node whose parameter chooses a part, each part making its own: `selection.events.spans` rule detect makes the spans, rule stages three
   *  more); null: every output. `out` of a use names exactly these, in the order of `outputs`. */
  std::function<std::vector<std::string>(const Json& params)> outputs_for;
  std::function<Planned(const Types& in, const Json& params)> plan;
  /** PREPARE (optional): once, before any block: the constants bound (taps designed, a matrix built), from the parameters and the inputs that are not streamed. Immutable for the run. */
  std::function<std::any(const Types& in, const Arrays& constants, const Json& params, Shared& shared)> prepare;
  /** chunk, pointwise or windowed: blocks in (the streamed inputs), blocks out, `keep` samples of halo left on each side for the nodes after it */
  std::function<Blocks(const std::any& prepared, const Blocks& in, std::int64_t keep, const Place& at)> chunk;
  /** stateful chunk and accumulate: (block, state) -> (output, state). State is a value, moved in and moved out; the executor owns it. An accumulate node returns no blocks. */
  std::function<std::any(const std::any& prepared)> start;
  std::function<std::pair<Blocks, std::any>(const std::any& prepared, std::any state, const Blocks& in, std::int64_t keep, const Place& at)> step;
  /** accumulate: the state's reduction as arrays */
  std::function<Arrays(const std::any& prepared, std::any state)> finish;
  /** array: arrays in, arrays out */
  std::function<Arrays(const std::any& prepared, const Arrays& in)> run;
  /** a RETIMING chunk node (the frame tiling): where a block's own columns fall as frames; its outputs carry axis `frames` */
  std::function<FramePlace(const std::any& prepared, const Place& samples)> frame_place;
  /** what preparation resolved that the parameters leave open: into the provenance */
  std::function<Json(const std::any& prepared)> record;
};

/** refuses (invalid_argument) a node whose traits are not fully declared, naming it */
void check_traits(const NodeSpec& node);

/** the nodes an expression may use, by name. A name is refused when empty or already taken. */
class Registry {
 public:
  void add(NodeSpec node);
  const NodeSpec* find(const std::string& name) const;
  /** a node by name; an unknown name is refused with the near names */
  const NodeSpec& at(const std::string& name) const;
  std::vector<std::string> names() const;
  /** the registered names nearest to `name` (the same group first, then the closest spelling) */
  std::vector<std::string> near(const std::string& name, std::size_t limit = 5) const;
  /** the nodes whose built-in signature was NOT attached because its ports are not the node's (a node's ports changed): empty when every signature fits */
  const std::vector<std::string>& unmatched_signatures() const { return unmatched_; }
 private:
  std::map<std::string, NodeSpec> nodes_;
  std::vector<std::string> unmatched_;
};
/** the built-in nodes. Empty until the runner's steps are registered as nodes (spec steps C5, C6). */
Registry& registry();

}  // namespace nxr::expression
