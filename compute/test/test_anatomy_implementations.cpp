// The structural connectome's implementations run as steps (nxr/anatomy/operation_implementations.h), each on a case with a known answer: the first and last point
// of fibers, the distance gate, a vertex's nearest vertex, the carry of ends through a match, one-hot memberships, the counts over a partition, the vertex matrix,
// its connection weights (no smoothing: the counts without the diagonal), the pruning, and the connected components.
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <string>
#include <vector>

#include "nxr/anatomy/operation_implementations.h"
#include "nxr/core/operation.h"
#include "nxr/spectral_geometry/operation_implementations.h"

namespace ops = nxr::operators;

static int failures = 0;
#define CHECK(c) do { if (!(c)) { std::printf("  CHECK failed: %s @ %s:%d\n", #c, __FILE__, __LINE__); ++failures; } } while (0)

namespace {

ops::OperationArrays run(const char* id, const char* function, const ops::OperationArrays& reads, const ops::OperationParameters& parameters) {
  const auto* declaration = ops::findOperation(id);
  for (const auto& r : declaration->realisations)
    if (r.engine == "C++" && r.function == function && r.callable) return dynamic_cast<const ops::ArrayCallable&>(*r.callable).call(reads, parameters);
  throw std::invalid_argument(std::string(id) + " " + function + ": no callable");
}

template <class T>
std::vector<T> out(const ops::OperationArray& a) {
  const auto* v = static_cast<const T*>(a.data);
  return std::vector<T>(v, v + a.size());
}

// a CSR operator's matrix, dense [rows x columns]
std::vector<std::vector<double>> dense(const ops::OperationArrays& a, const std::string& role, std::size_t columns) {
  const auto data = out<double>(a.at(role + "/data"));
  const auto indices = out<std::int64_t>(a.at(role + "/indices")), indptr = out<std::int64_t>(a.at(role + "/indptr"));
  std::vector<std::vector<double>> m(indptr.size() - 1, std::vector<double>(columns, 0.0));
  for (std::size_t r = 0; r + 1 < indptr.size(); ++r)
    for (auto k = indptr[r]; k < indptr[r + 1]; ++k) m[r][static_cast<std::size_t>(indices[static_cast<std::size_t>(k)])] += data[static_cast<std::size_t>(k)];
  return m;
}

// a CSR operator of the given dense rows
void give(ops::OperationArrays& reads, const std::string& role, const std::vector<std::vector<double>>& rows) {
  std::vector<double> data;
  std::vector<std::int64_t> indices, indptr{0};
  for (const auto& row : rows) {
    for (std::size_t c = 0; c < row.size(); ++c)
      if (row[c] != 0) {
        data.push_back(row[c]);
        indices.push_back(static_cast<std::int64_t>(c));
      }
    indptr.push_back(static_cast<std::int64_t>(data.size()));
  }
  const auto n = static_cast<std::int64_t>(data.size()), r = static_cast<std::int64_t>(rows.size());
  reads[role + "/data"] = ops::OperationArray::of(std::move(data), {n});
  reads[role + "/indices"] = ops::OperationArray::of(std::move(indices), {n});
  reads[role + "/indptr"] = ops::OperationArray::of(std::move(indptr), {r + 1});
}

}  // namespace

int main() {
  nxr::geometry::bindAnatomyImplementations();
  nxr::spectral::bindSpectralGeometryImplementations();
  // the first and last point of two fibers of three points: block order (first ends, then last ends)
  {
    ops::OperationArrays reads;
    reads["fibers/values"] = ops::OperationArray::of(std::vector<double>{0, 0, 0, 1, 1, 1, 2, 2, 2, 10, 0, 0, 11, 0, 0, 12, 0, 0}, {6, 3});
    const auto r = run("L-ME11", "fiberEnds", reads, {{"points_per_fiber", 3.0}, {"precision", std::string("stored")}});
    const auto e = out<double>(r.at("ends/positions"));
    CHECK(r.at("ends/positions").shape == std::vector<std::int64_t>({4, 3}));
    CHECK(e == std::vector<double>({0, 0, 0, 10, 0, 0, 2, 2, 2, 12, 0, 0}));
  }
  // the gate: distances in metres of the ends of two fibers (block order); 5 mm keeps the first fiber only; not stated keeps both
  {
    ops::OperationArrays reads;
    reads["distance/values"] = ops::OperationArray::of(std::vector<double>{0.001, 0.004, 0.002, 0.006}, {4});
    const auto gated = run("L-ME11", "withinGate", reads, {{"max_end_distance_mm", 5.0}});
    CHECK(out<std::int32_t>(gated.at("keep/values")) == std::vector<std::int32_t>({1, 0}));
    CHECK(out<double>(gated.at("answer/n_left_out"))[0] == 1 && out<double>(gated.at("answer/n_fibers"))[0] == 2);
    const auto all = run("L-ME11", "withinGate", reads, {});
    CHECK(out<std::int32_t>(all.at("keep/values")) == std::vector<std::int32_t>({1, 1}));
  }
  // the nearest vertex of points among four vertices, and the distance
  {
    ops::OperationArrays reads;
    reads["positions/positions"] = ops::OperationArray::of(std::vector<double>{0, 0, 0, 10, 0, 0, 0, 10, 0, 0, 0, 10}, {4, 3});
    reads["points/positions"] = ops::OperationArray::of(std::vector<double>{9, 0, 0, 0, 0, 12}, {2, 3});
    const auto r = run("L-M19", "nearestVertices", reads, {});
    CHECK(out<std::int32_t>(r.at("vertex/values")) == std::vector<std::int32_t>({1, 3}));
    const auto d = out<double>(r.at("distance/values"));
    CHECK(std::abs(d[0] - 1) < 1e-12 && std::abs(d[1] - 2) < 1e-12);
  }
  // the ends carried through a match
  {
    ops::OperationArrays reads;
    reads["end_vertex/values"] = ops::OperationArray::of(std::vector<std::int32_t>{0, 2, 1}, {3});
    reads["match/values"] = ops::OperationArray::of(std::vector<std::int32_t>{5, 6, 7}, {3});
    CHECK(out<std::int32_t>(run("L-M19", "carryEnds", reads, {}).at("carried/values")) == std::vector<std::int32_t>({5, 7, 6}));
  }
  // four vertices in regions 0, 0, 1 and none; fibers 0-1 and 2-3 (block order of ends: 0, 2, 1, 3)
  const std::vector<std::int32_t> faces{0, 1, 2, 1, 2, 3};
  {
    ops::OperationArrays reads;
    reads["surface/positions"] = ops::OperationArray::of(std::vector<double>(12, 0.0), {4, 3});
    reads["surface/faces"] = ops::OperationArray::of(faces, {2, 3});
    reads["label/values"] = ops::OperationArray::of(std::vector<std::int32_t>{0, 0, 1, -1}, {4});
    const auto memberships = run("L-ME11", "smoothMemberships", reads, {{"hops", 0.0}});
    const auto m = dense(memberships, "memberships", 2);
    CHECK(m == std::vector<std::vector<double>>({{1, 0}, {1, 0}, {0, 1}, {0, 0}}));
    CHECK(memberships.at("regions/positions").shape == std::vector<std::int64_t>({2}));
    // the counts over the partition: the fiber 0-1 lies in region 0 (2 at its diagonal), the fiber 2-3 has an end in no region (nothing)
    ops::OperationArrays counted;
    counted["end_vertex/values"] = ops::OperationArray::of(std::vector<std::int32_t>{0, 2, 1, 3}, {4});
    for (const char* part : {"data", "indices", "indptr"}) counted[std::string("memberships/") + part] = memberships.at(std::string("memberships/") + part);
    const auto counts = dense(run("L-ME11", "partitionCounts", counted, {{"memberships_columns", 2.0}}), "counts", 2);
    CHECK(counts == std::vector<std::vector<double>>({{2, 0}, {0, 0}}));
    // the vertex matrix: 0-1 and 2-3 in both orders; without smoothing the weights are the counts, and no entry is on the diagonal
    ops::OperationArrays vertex;
    vertex["end_vertex/values"] = ops::OperationArray::of(std::vector<std::int32_t>{0, 2, 1, 3}, {4});
    vertex["surface/positions"] = reads.at("surface/positions");
    const auto connectome = run("L-ME11", "endConnectome", vertex, {{"surface_cells", std::vector<double>{4, 0, 0, 0}}});
    const auto fiber_counts = dense(connectome, "fiber_counts", 4);
    CHECK(fiber_counts == std::vector<std::vector<double>>({{0, 1, 0, 0}, {1, 0, 0, 0}, {0, 0, 0, 1}, {0, 0, 1, 0}}));
    ops::OperationArrays weights;
    weights["surface/faces"] = reads.at("surface/faces");
    for (const char* part : {"data", "indices", "indptr"}) weights[std::string("fiber_counts/") + part] = connectome.at(std::string("fiber_counts/") + part);
    const auto w = run("L-ME11", "connectionWeights", weights, {{"smooth_hops", 0.0}, {"fiber_counts_columns", 4.0}});
    CHECK(dense(w, "connection_weights", 4) == fiber_counts);
  }
  // the pruning: a fraction 0.1 of the strongest weight (10) removes the entry 0.5 and keeps 1 and 10
  {
    ops::OperationArrays reads;
    give(reads, "weights", {{0, 10, 0.5}, {10, 0, 1}, {0.5, 1, 0}});
    const auto pruned = dense(run("L-ME11", "pruneBelow", reads, {{"prune_below", 0.1}, {"weights_columns", 3.0}}), "pruned", 3);
    CHECK(pruned == std::vector<std::vector<double>>({{0, 10, 0}, {10, 0, 1}, {0, 1, 0}}));
  }
  // the components of five vertices joined 0-1, 1-2 and 3-4: two components, the biggest 0, 1, 2
  {
    ops::OperationArrays reads;
    give(reads, "weights", {{0, 1, 0, 0, 0}, {1, 0, 1, 0, 0}, {0, 1, 0, 0, 0}, {0, 0, 0, 0, 1}, {0, 0, 0, 1, 0}});
    const auto r = run("L-ME11", "largestComponent", reads, {{"weights_columns", 5.0}});
    CHECK(out<std::int32_t>(r.at("component/values")) == std::vector<std::int32_t>({0, 0, 0, 1, 1}));
    CHECK(out<std::int32_t>(r.at("largest/values")) == std::vector<std::int32_t>({1, 1, 1, 0, 0}));
    CHECK(out<double>(r.at("answer/component_sizes")) == std::vector<double>({3, 2}));
  }
  // the fibers' lengths: (0,0,0) (3,4,0) (3,4,12) is 5 + 12 = 17; (0,0,0) (1,0,0) (1,1,0) is 2
  {
    ops::OperationArrays reads;
    reads["fibers/values"] = ops::OperationArray::of(std::vector<double>{0, 0, 0, 3, 4, 0, 3, 4, 12, 0, 0, 0, 1, 0, 0, 1, 1, 0}, {6, 3});
    const auto r = run("L-ME11", "fiberLengths", reads, {{"points_per_fiber", 3.0}});
    const auto lengths = out<double>(r.at("lengths/values"));
    CHECK(lengths.size() == 2 && std::abs(lengths[0] - 17) < 1e-12 && std::abs(lengths[1] - 2) < 1e-12);
  }
  // the modes of a path of three vertices and two edges, unit weights: B^T B is the path's Laplacian, eigenvalues 0 (the constant, out), 1 and 3: two exact modes, mu = 1 and sqrt 3,
  // no cycle; each mode's mixed form has unit norm under the stars (the vertex rows psi / sqrt 2 and the edge rows B psi / (mu sqrt 2))
  {
    ops::OperationArrays reads;
    reads["graph/edges"] = ops::OperationArray::of(std::vector<std::int32_t>{0, 1, 1, 2}, {2, 2});
    reads["area/values"] = ops::OperationArray::of(std::vector<double>{1, 1, 1}, {3});
    reads["conductance/values"] = ops::OperationArray::of(std::vector<double>{1, 1}, {2});
    const auto r = run("L-M01", "graphHodgeDirac", reads, {{"null_tolerance", 1e-9}, {"graph_cells", std::vector<double>{3, 2, 0, 0}}});
    const auto mu = out<double>(r.at("line/positions"));
    CHECK(mu.size() == 2 && std::abs(mu[0] - 1) < 1e-9 && std::abs(mu[1] - std::sqrt(3.0)) < 1e-9);
    CHECK(out<std::int32_t>(r.at("kinds/values")) == std::vector<std::int32_t>({0, 0}));
    const auto forms = out<double>(r.at("eigenvectors/values"));
    CHECK(r.at("eigenvectors/values").shape == std::vector<std::int64_t>({5, 2}));
    for (std::size_t k = 0; k < 2; ++k) {
      double norm = 0;
      for (std::size_t row = 0; row < 5; ++row) norm += forms[row * 2 + k] * forms[row * 2 + k];
      CHECK(std::abs(norm - 1) < 1e-9);
    }
  }
  if (failures == 0) std::printf("PASS test_anatomy_implementations\n");
  else std::printf("FAIL test_anatomy_implementations (%d)\n", failures);
  return failures == 0 ? 0 : 1;
}
