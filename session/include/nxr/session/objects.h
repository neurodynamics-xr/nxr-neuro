// nxr::session — the maths on the classes' objects, where io's classes and compute meet (ARCHITECTURE.md, the dependency table): the selection algebra on
// made or stored selections, an operator's LinearOperator (made from its sources, read from its row, or the mode forms of stored eigenmodes) and its
// application to a field. Each returns a MADE object (nxr/io/classes/classes.h): not stored, a new UUIDv7 id, memory sources; the session stores it.
#pragma once
#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <vector>

#include <Eigen/Dense>

#include "nxr/io/classes/classes.h"
#include "nxr/linear_algebra/linear_operator.h"

namespace nxr::session {

// THE CELLS A CELL KEY NAMES (a selection's or a field's `cell`): a rank ("2"), or a product's bidegree ("3,1": one rank a factor, `rank` their sum, above 3 possible).
// `bidegree` is empty for a rank. std::invalid_argument for text that is no list of integers.
struct CellKey {
  int rank = 0;
  std::vector<int> bidegree;
};
CellKey parse_cell_key(const std::string& key);

// THE SELECTION ALGEBRA (compute's nxr/grids/combine.h): two selections of one manifold, both cells (indices) or both spans on a line; the result a made
// selection of the same kind on the same manifold. `toggle` flips the cells (or the stretches) of `b` in `a`: (a − b) ∪ (b − a). A labelling is refused (pick
// its members as cells first). `name` empty: one written from the operands' names.
std::shared_ptr<io::classes::Selection> union_of(const std::shared_ptr<io::classes::Selection>& a, const std::shared_ptr<io::classes::Selection>& b, const std::string& name = "");
std::shared_ptr<io::classes::Selection> intersection_of(const std::shared_ptr<io::classes::Selection>& a, const std::shared_ptr<io::classes::Selection>& b, const std::string& name = "");
std::shared_ptr<io::classes::Selection> difference_of(const std::shared_ptr<io::classes::Selection>& a, const std::shared_ptr<io::classes::Selection>& b, const std::string& name = "");
std::shared_ptr<io::classes::Selection> toggle(const std::shared_ptr<io::classes::Selection>& a, const std::shared_ptr<io::classes::Selection>& b, const std::string& name = "");

// AN OPERATOR AS AN OPERATOR OF COMPUTE: a made one from its memory sources (dense or CSR), a stored one from its row (pipelines' face::linear), the
// synthesis or analysis of stored eigenmodes as compute's mode form (the solve's 0-form parts and its vertex mass ⋆0, read once; nothing solved).
nxr::operators::LinearOperator linear(const io::classes::Operator& op);

// DEPRECATED (2026-12-16): computes on the CPU outside the description (describe.h); the bindings warn. A computation is the operator checked on attributes
// (check_fits), described (describe) and run by an engine. Kept until its callers move.
// THE OPERATOR APPLIED TO A FIELD on its source manifold: a made field on its target manifold, [target cells] or [target cells x columns] (a field's
// components or samples are the columns), real when the operator and the field are real, else complex128. Error(invalid_argument) when the field does not
// lie on the operator's source or its count of values does not match.
std::shared_ptr<io::classes::Field> apply(const io::classes::Operator& op, const io::classes::Field& field, const std::string& name = "");

// THE OPERATOR APPLIED TO A TIME-RESOLVED FIELD, CHUNK BY CHUNK: `apply` for a recording (a field on channels × time), compiled once from the objects'
// attributes and run over the time line's chunks. With an inverse kernel it is source mapping; nothing here is specific to one operator.
//
//   the graph   field (channels × time) → restricted to `channels` (a selection of the channels, cells) → restricted to a chunk of the time line's grid
//               (2^n samples) → the operator applied (its source: the field's channels) → a field on (target × the chunk's time) → its norm per target cell
//               (a vector3 output; a scalar output is its own norm)
//   compiled    every check reads attributes only: the field is time-resolved; the operator maps FROM the field's channels manifold (the same id: another
//               recording's kernel is refused naming both ends); the selection lies on those channels; cells 0 and real values at both ends. The selection's
//               cells and the operator's own channels (its `from_selection`) are values: they must be the same channels (in any order; labels checked when both
//               the operator's producer and the channels manifold name them).
//   composed    the restriction to the selection is composed into the operator ONCE (the node operators.compose: second ∘ first, first the selection's matching
//               [operator columns × selected channels]); each chunk is then ONE product, [chunk samples × selected] · [selected × target rows], in double.
//   memory      the bytes a chunk (every array alive at once: the samples read, the product in double, the made fields in float32) against `budget_bytes`
//               give the chunks a batch; a batch is one read and one product; the loop over batches is the only serialisation. One chunk over the budget is
//               refused before anything runs.
//   outputs     made fields (not stored, a new UUIDv7 id each), on the made product (target × the chunk's line: `samples_a_chunk` points 1 / rate apart from the
//               chunk's first sample): the operator's output (its to_value_type; values [points × components], the target fastest) and its norm. Their unit is
//               the operator's producer `units` when it names one.
class ApplyOverTime {
 public:
  struct Chunk {
    std::int64_t index = 0, first_sample = 0, samples = 0;
    std::shared_ptr<io::classes::Field> output, norm;
  };
  ApplyOverTime(std::shared_ptr<io::classes::Operator> op, std::shared_ptr<io::classes::Field> field, std::shared_ptr<io::classes::Selection> channels,
                std::int64_t samples_a_chunk = 1024, std::int64_t budget_bytes = std::int64_t(1) << 30);
  /** the compiled graph as data: its nodes (each with the attributes of what it makes), the composition's record, the memory plan and the cost a chunk */
  const io::Json& plan() const { return plan_; }
  std::int64_t chunks() const { return chunks_; }
  std::int64_t samples_a_chunk() const { return samples_a_chunk_; }
  std::int64_t chunks_a_batch() const { return batch_; }
  /** the chunk holding sample `sample` of the field's time line */
  std::int64_t chunk_at(std::int64_t sample) const;
  /** the chunks [first, first + count): ONE read of their samples, ONE product; count is at most chunks_a_batch() */
  std::vector<Chunk> batch(std::int64_t first, std::int64_t count) const;
  /** every chunk of [first, stop) in batches of chunks_a_batch(), in order; `each` gets each chunk (nothing is kept here) */
  void walk(std::int64_t first, std::int64_t stop, const std::function<void(const Chunk&)>& each) const;

 private:
  std::shared_ptr<io::classes::Operator> op_;
  std::shared_ptr<io::classes::Field> field_;
  std::shared_ptr<io::classes::Manifold> target_;
  std::vector<std::int64_t> rows_;          // the field's rows the selection reads, in the selection's order
  Eigen::MatrixXd composed_t_;               // the composed operator, transposed: [selected channels × target rows]
  std::int64_t samples_ = 0, samples_a_chunk_ = 0, chunks_ = 0, batch_ = 1, components_ = 1;
  double rate_ = 0, origin_ = 0;
  std::string unit_, value_type_;
  io::Json plan_;
};

}  // namespace nxr::session
