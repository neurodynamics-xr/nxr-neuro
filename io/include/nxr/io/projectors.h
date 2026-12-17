// nxr-io — THE PROJECTORS OF A CHANNELS MANIFOLD: each stored as an Operator of kind `projector` on the channels (an SSP's removed vectors kept in its
// parameters, or its matrix), and how a reference composes the selected ones into one operator. The chunk service applies a recording's status-1
// projectors to every block it loads; the inverse applies them to the gain and the noise covariance. Reading a file's projectors (a Brainstorm channel
// file) is the Brainstorm layer's (nxr/bst/projectors.h).
#pragma once
#include <cstddef>
#include <string>
#include <vector>

#include "nxr/io/database.h"
#include "nxr/io/store.h"

namespace nxr::io {

// A projector as stored: an Operator of kind `projector` on a channels manifold. `vectors`: an SSP's removed vectors (each [m]); empty for an ICA projector or one stored
// without them, which is then applied as its matrix [m x m].
struct StoredProjector {
  std::string name, kind, method;
  int order = 0, status = 0;
  std::size_t m = 0;
  std::vector<std::vector<double>> vectors;
  std::vector<double> matrix;
};
// The projector operators on a channels manifold, in the file's order (empty when it has none).
std::vector<StoredProjector> stored_projectors(const nxr::io::Database& db, const nxr::io::Store& store, const std::string& channels_manifold_id);
// How the selected projectors are composed into one [n x n] operator, the rule of each reference:
//   statuses     the entries used (Brainstorm: {1} when data are read (in_fread), {1, 2} for the inverse; MNE-Python: every projector of the info)
//   channels     the channels the operator acts on (empty: all m); each SSP vector is cut to them
//   renormalise  each cut vector rescaled to unit norm before the stacking (MNE-Python _make_projector); Brainstorm uses the vectors as they are
//   zero_tiny    entries of the orthonormal basis below 1e-15 set to zero (Brainstorm BuildProjector); MNE-Python keeps them
// The selected SSP vectors are stacked [n x k] and re-orthogonalised by their singular value decomposition; the vectors whose singular value is below 1% of the
// largest are dropped (both references), and the SSP operator I - U U^T takes the place of the first SSP entry; the others (ICA, or a projector stored as a matrix
// only) are applied as their matrices, the product taken in the file's order (the first applied first). Empty when nothing is selected or the result is I.
struct ProjectorRule {
  std::vector<int> statuses{1};
  std::vector<std::size_t> channels;
  bool renormalise = false;
  bool zero_tiny = true;
};
std::vector<double> joint_projector(const std::vector<StoredProjector>& projectors, const ProjectorRule& rule, std::vector<std::string>* used = nullptr);


}  // namespace nxr::io
