// DEPRECATED (2026-12-16): the expression checker and executor are no longer the route for computation. Computation is the session's
// (session/): its operations on the four classes, checked from the objects' attributes, their arrays held where they live (the GPU source).
// Kept until the session's operations replace what calls it; nothing new is built on it.
// nxr-expression — RUNNING A CHECKED EXPRESSION. The spec: docs/specs/2026-11-17-compute-and-run.md, section 3.4.
//
// The execution is the function (block_k, S_k) -> (output_k, S_k+1), S the states of the stateful and accumulate nodes; `Execution` holds S between calls so a
// caller need not. A block's values never depend on how the input was cut into blocks (tested).
//
// THE EXECUTOR DOES NOT LOOP OVER A RECORDING. It is handed blocks one at a time: in `run`, io's chunk service calls it once per chunk (spec step C5); in `compute`
// a caller hands whole arrays (`apply`) or streams blocks it read itself. Inside ONE block it cuts the pointwise tail into sub-blocks (`Blocking::samples`, and
// `frames` after a retiming node), as the runner does: a memory bound, never a result.
//
// Every node call goes through `dispatch` (dispatch.h). The executor knows nothing of files, subjects or storage.
#pragma once
#include <vector>

#include "nxr/expression/expression.h"

namespace nxr::expression {

/** the widths (columns) of the sub-blocks the pointwise tail runs on; 0: the whole block. The result does not depend on them (to the rounding of the folds' sums); only memory does. */
struct Blocking {
  std::int64_t samples = 1024;
  std::int64_t frames = 256;
};

class Execution {
 public:
  /** prepares every node and runs `before`. `constants` holds the expression's inputs that are not streamed (a kernel, a surface); `checked` must outlive the execution. */
  Execution(const Checked& checked, const Arrays& constants, const DispatchContext& ctx = {}, const Blocking& blocking = {});
  /** what each block handed must carry on each side */
  std::int64_t overlap() const { return checked_.overlap; }
  /** ONE BLOCK: the streamed inputs on [first - left, first + n + right), `at` the own columns' place. Runs the chunk nodes and steps the stateful and accumulate
   *  nodes. Blocks must come in time order when the expression has state (refused otherwise). Returns the streamed outputs' own columns (no overlap). */
  Blocks block(const Blocks& in, const Place& at);
  /** finishes the accumulate nodes, runs `after`, and gives the array outputs. No block may follow. */
  Arrays finish();
  /** every node's resolved parameters and what its preparation resolved, for the provenance */
  Json record() const;
  /** the input arrays of array nodes the run had to copy (a value copied only when read, a second port reading the same value); every other input is handed without a copy */
  std::size_t copied_inputs() const { return input_copies_; }

 private:
  const Checked& checked_;
  DispatchContext ctx_;
  Blocking blocking_;
  Shared shared_;
  Arrays data_;                       // the values outside the loop: the constants, and what the array nodes and finished accumulate nodes made
  std::vector<std::any> prepared_, states_;
  std::optional<std::int64_t> next_;  // the first column the next block must start at, when the expression has state
  bool finished_ = false;
  std::size_t input_copies_ = 0;
  void run_arrays(std::size_t node_index);
};

/** whole arrays handed as ONE block (no overlap: the nodes treat the ends as at a recording's ends): the streamed outputs and the array outputs, as arrays. The same as `block` then `finish`.
 *  A streamed array is [rows x samples x comps]; a complex one has comps 2 (re, im). */
Arrays apply(const Checked& checked, const Arrays& inputs, const DispatchContext& ctx = {}, const Blocking& blocking = {});

}  // namespace nxr::expression
