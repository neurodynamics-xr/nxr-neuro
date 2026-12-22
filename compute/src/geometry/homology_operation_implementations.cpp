// nxr::geometry — L-ME19, the Betti numbers, run as steps (lane route-inputs-2; nxr/geometry/operation_implementations.h): a manifold's from the arrays its kind
// stores (bettiOfTopology), and a mask's (the voxels of a field on a lattice above a threshold: bettiOfVoxelMask). Each answers the numbers by rank and the Euler
// characteristic; the route keeps a manifold's on its rows and answers from them after (OperationSignature::keeps, answered_by), so nothing here stores.
#include <array>
#include <cmath>
#include <cstdint>
#include <functional>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <vector>

#include "nxr/core/operation.h"
#include "nxr/geometry/homology.h"
#include "nxr/geometry/operation_implementations.h"

namespace nxr::geometry {

namespace {

namespace ops = nxr::operators;
namespace hm = homology;

std::vector<std::int32_t> indicesOf(const ops::OperationArray& array, const std::string& what) {
  std::vector<std::int32_t> out;
  for (const auto i : ops::integersOf(array, what)) out.push_back(static_cast<std::int32_t>(i));
  return out;
}

ops::OperationArrays answerOf(const hm::Betti& betti) {
  ops::OperationArrays out;
  out["answer/betti"] = ops::OperationArray::of(std::vector<std::int64_t>(betti), {static_cast<std::int64_t>(betti.size())});
  out["answer/euler_characteristic"] = ops::OperationArray::of(std::vector<std::int64_t>{hm::eulerCharacteristicOf(betti)}, {1});
  return out;
}

// the count of cells of rank `rank` the route states (`manifold_cells`), -1 when it states none
std::int64_t cellsOf(const ops::OperationParameters& parameters, std::size_t rank) {
  if (!ops::hasParameter(parameters, "manifold_cells")) return -1;
  const auto& cells = ops::numbersOf(parameters, "manifold_cells");
  return rank < cells.size() && std::isfinite(cells[rank]) ? static_cast<std::int64_t>(cells[rank]) : -1;
}

// L-ME19 on a manifold: its kind, its counts and the arrays its kind stores (a surface's faces and named edges with the boundary operator of cells 1 to 2; a
// tetrahedral mesh's volumes; a graph's edges); a lattice is a lattice of paths. A product never reaches here: the route answers it from its factors'.
ops::OperationArrays bettiOfManifold(const ops::OperationArrays& reads, const ops::OperationParameters& parameters) {
  const std::string who = "homology: '" + (ops::hasParameter(parameters, "manifold_name") ? ops::textOf(parameters, "manifold_name") : std::string("manifold")) + "'";
  hm::TopologyArrays topology;
  topology.kind = ops::textOf(parameters, "manifold_kind");
  if (topology.kind == "lattice") topology.kind = "volume", topology.regularLattice = true;
  topology.nVertices = cellsOf(parameters, 0);
  if (topology.nVertices < 0) throw std::invalid_argument(who + " does not record its count of vertices");
  topology.faceCount = cellsOf(parameters, 2);
  topology.intrinsic = ops::hasParameter(parameters, "manifold_intrinsic") && ops::flagOf(parameters, "manifold_intrinsic");
  if (reads.count("manifold/faces")) topology.faces = indicesOf(reads.at("manifold/faces"), "faces");
  if (reads.count("manifold/edges")) topology.edges = indicesOf(reads.at("manifold/edges"), "edges");
  if (reads.count("manifold/volumes")) topology.volumes = indicesOf(reads.at("manifold/volumes"), "volumes");
  if (reads.count("boundary/indptr")) {
    hm::TopologyArrays::Boundary boundary;
    boundary.pointer = ops::integersOf(reads.at("boundary/indptr"), "boundary's indptr");
    boundary.indices = indicesOf(reads.at("boundary/indices"), "boundary's indices");
    boundary.rows = ops::hasParameter(parameters, "boundary_rows") ? static_cast<std::int64_t>(ops::numberOf(parameters, "boundary_rows")) : -1;
    boundary.columns = ops::hasParameter(parameters, "boundary_columns") ? static_cast<std::int64_t>(ops::numberOf(parameters, "boundary_columns")) : -1;
    topology.boundary = std::move(boundary);
  }
  return answerOf(hm::bettiOfTopology(topology, who));
}

// L-ME19 on a mask: a voxel of the field's lattice is in when its value is above `threshold` (one byte a voxel); 26-connected set, 6-connected complement.
// Given as a record (a manifold of one point) with its numbers b0, b1, b2 as fields, and answered.
ops::OperationArrays bettiOfMaskAbove(const ops::OperationArrays& reads, const ops::OperationParameters& parameters) {
  if (!ops::hasParameter(parameters, "field_shape"))
    throw std::invalid_argument("homology: `field` lies on no volume (a lattice): the mask is a set of its voxels");
  const auto& shape = ops::numbersOf(parameters, "field_shape");
  if (shape.size() != 3) throw std::invalid_argument("homology: the volume `field` lies on states no shape of three axes");
  const std::array<std::int64_t, 3> counts{static_cast<std::int64_t>(shape[0]), static_cast<std::int64_t>(shape[1]), static_cast<std::int64_t>(shape[2])};
  const std::vector<double> values = ops::realsOf(reads.at("field/values"), "field's values");
  if (static_cast<std::int64_t>(values.size()) != counts[0] * counts[1] * counts[2])
    throw std::invalid_argument("homology: `field` holds " + std::to_string(values.size()) + " values, not one a voxel of its volume (one channel)");
  std::vector<std::uint8_t> mask;
  mask.reserve(values.size());
  hm::appendMaskAbove(values.data(), static_cast<std::int64_t>(values.size()), ops::numberOf(parameters, "threshold"), mask);
  const hm::Betti betti = hm::bettiOfVoxelMask(mask, counts);
  ops::OperationArrays out = answerOf(betti);
  out["record/positions"] = ops::OperationArray::of(std::vector<double>{0, 0, 0}, {1, 3});
  for (std::size_t rank = 0; rank < 3; ++rank)
    out["b" + std::to_string(rank) + "/values"] = ops::OperationArray::of(std::vector<double>{rank < betti.size() ? static_cast<double>(betti[rank]) : 0.0}, {1});
  return out;
}

}  // namespace

void bindHomologyImplementations() {
  static std::once_flag once;
  std::call_once(once, [] {
    const auto bind = [](const char* function, std::function<ops::OperationArrays(const ops::OperationArrays&, const ops::OperationParameters&)> call) {
      auto callable = std::make_shared<ops::ArrayCallable>();
      callable->call = std::move(call);
      ops::bindOperationCallable("L-ME19", "C++", function, std::move(callable));
    };
    bind("bettiOfManifold", bettiOfManifold);
    bind("bettiOfMaskAbove", bettiOfMaskAbove);
  });
}

}  // namespace nxr::geometry
