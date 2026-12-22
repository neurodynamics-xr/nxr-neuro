// nxr::geometry (anatomy) — the structural connectome's implementations run as steps (nxr/anatomy/operation_implementations.h). Each wraps a function of
// nxr/anatomy/connectome.h between the arrays its signature declares. Precision follows the input: float32 reads give float32, float64 float64, never a silent cast.
#include "nxr/anatomy/operation_implementations.h"

#include <cmath>
#include <functional>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <vector>

#include <Eigen/Sparse>

#include "nxr/anatomy/connectome.h"
#include "nxr/core/operation.h"
#include "nxr/geometry/surface_maps.h"

namespace nxr::geometry {

namespace {

namespace ops = nxr::operators;

[[noreturn]] void refuse(const std::string& operation, const std::string& why) { throw std::invalid_argument(operation + ": " + why); }

bool isSingle(const ops::OperationArray& a) { return a.dtype == "float32"; }

// the values of an array as Scalar: a real or an integer dtype
template <class Scalar>
std::vector<Scalar> valuesAs(const ops::OperationArray& a, const std::string& what) {
  if (a.dtype == "float32") {
    const auto* v = static_cast<const float*>(a.data);
    return std::vector<Scalar>(v, v + a.size());
  }
  if (a.dtype == "int32" || a.dtype == "int64") {
    const auto v = ops::integersOf(a, what);
    return std::vector<Scalar>(v.begin(), v.end());
  }
  const auto v = ops::realsOf(a, what);
  return std::vector<Scalar>(v.begin(), v.end());
}

std::vector<std::int32_t> indicesOf(const ops::OperationArray& a, const std::string& what) {
  if (a.dtype != "int32" && a.dtype != "int64") throw std::invalid_argument(what + " holds " + a.dtype + " values, not indices");
  const auto v = ops::integersOf(a, what);
  return std::vector<std::int32_t>(v.begin(), v.end());
}

ops::OperationArray indexArray(const std::vector<std::int32_t>& v) { return ops::OperationArray::of(v, {static_cast<std::int64_t>(v.size())}); }

template <class Scalar>
ops::OperationArray scalarArray(std::vector<Scalar> v) {
  const auto n = static_cast<std::int64_t>(v.size());
  return ops::OperationArray::of(std::move(v), {n});
}

// a sparse matrix [to x from] as the three CSR arrays of `role` (data, indices, indptr)
template <class Scalar>
void csrOf(const Sparse<Scalar>& matrix, const std::string& role, ops::OperationArrays& out) {
  Eigen::SparseMatrix<Scalar, Eigen::RowMajor> rows = matrix;
  rows.makeCompressed();
  const auto nonzeros = static_cast<std::int64_t>(rows.nonZeros()), count = static_cast<std::int64_t>(rows.rows());
  out[role + "/data"] = ops::OperationArray::of(std::vector<Scalar>(rows.valuePtr(), rows.valuePtr() + nonzeros), {nonzeros});
  out[role + "/indices"] = ops::OperationArray::of(std::vector<std::int64_t>(rows.innerIndexPtr(), rows.innerIndexPtr() + nonzeros), {nonzeros});
  out[role + "/indptr"] = ops::OperationArray::of(std::vector<std::int64_t>(rows.outerIndexPtr(), rows.outerIndexPtr() + count + 1), {count + 1});
}

// the sparse matrix [rows x columns] of an operator read: its columns are the count of its from cells the session states (`<role>_columns`), else the largest index + 1
template <class Scalar>
Sparse<Scalar> sparseOf(const ops::OperationArrays& reads, const ops::OperationParameters& parameters, const std::string& role) {
  const auto data = valuesAs<Scalar>(reads.at(role + "/data"), "`" + role + "` data");
  const auto indices = ops::integersOf(reads.at(role + "/indices"), "`" + role + "` indices");
  const auto indptr = ops::integersOf(reads.at(role + "/indptr"), "`" + role + "` indptr");
  if (indptr.empty()) throw std::invalid_argument("`" + role + "` holds no row pointers");
  const auto rows = static_cast<int>(indptr.size()) - 1;
  std::int64_t columns = 0;
  if (ops::hasParameter(parameters, role + "_columns")) columns = static_cast<std::int64_t>(ops::numberOf(parameters, role + "_columns"));
  else
    for (const auto c : indices) columns = std::max<std::int64_t>(columns, c + 1);
  std::vector<Eigen::Triplet<Scalar>> triplets;
  triplets.reserve(data.size());
  for (int r = 0; r < rows; ++r)
    for (auto k = indptr[static_cast<std::size_t>(r)]; k < indptr[static_cast<std::size_t>(r) + 1]; ++k)
      triplets.emplace_back(r, static_cast<int>(indices[static_cast<std::size_t>(k)]), data[static_cast<std::size_t>(k)]);
  Sparse<Scalar> m(rows, static_cast<int>(columns));
  m.setFromTriplets(triplets.begin(), triplets.end());
  return m;
}

// a keep per fiber: the read field `keep` when given (non-zero keeps), else every fiber
std::vector<std::uint8_t> keepOf(const ops::OperationArrays& reads) {
  std::vector<std::uint8_t> keep;
  if (const auto k = reads.find("keep/values"); k != reads.end())
    for (const double v : valuesAs<double>(k->second, "`keep`")) keep.push_back(v != 0 ? 1 : 0);
  return keep;
}

// L-ME11 fiberEnds: the first and the last point of each fiber, [2 nF x 3] (block order), as a points manifold
ops::OperationArrays fiberEndsOf(const ops::OperationArrays& reads, const ops::OperationParameters& parameters) {
  const std::string op = "fiber_ends";
  const auto& fibers = reads.at("fibers/values");
  const auto perFiber = static_cast<std::int64_t>(ops::numberOf(parameters, "points_per_fiber"));
  if (perFiber < 2) refuse(op, "points_per_fiber is the points of each fiber, a whole number of at least 2");
  if (fibers.shape.size() != 2 || fibers.shape[1] != 3 || fibers.shape[0] % perFiber != 0) refuse(op, "`fibers` is [nF * " + std::to_string(perFiber) + " x 3]");
  const std::string precision = ops::textOf(parameters, "precision");
  if (precision != "stored" && precision != "float64" && precision != "float32") refuse(op, "precision is stored, float64 or float32, not " + precision);
  const bool single = precision == "stored" ? isSingle(fibers) : precision == "float32";
  const std::int64_t ends = 2 * fibers.shape[0] / perFiber;
  ops::OperationArrays out;
  if (single) out["ends/positions"] = ops::OperationArray::of(fiberEnds<float>(valuesAs<float>(fibers, "`fibers`"), perFiber), {ends, 3});
  else out["ends/positions"] = ops::OperationArray::of(fiberEnds<double>(valuesAs<double>(fibers, "`fibers`"), perFiber), {ends, 3});
  return out;
}

// L-M19 nearestVertices: the vertex of `positions` nearest each point (lowest index on a tie) and its distance
ops::OperationArrays nearestVertexOf(const ops::OperationArrays& reads, const ops::OperationParameters&) {
  const std::string op = "nearest_vertex";
  const auto &points = reads.at("points/positions"), &positions = reads.at("positions/positions");
  if (isSingle(points) != isSingle(positions)) refuse(op, "the inputs are in different precision (" + points.dtype + " and " + positions.dtype + "): convert one explicitly");
  if (points.shape.size() != 2 || points.shape[1] != 3 || positions.shape.size() != 2 || positions.shape[1] != 3) refuse(op, "points and positions are [n x 3]");
  ops::OperationArrays out;
  if (isSingle(points)) {
    const auto r = nearest::nearestVertices<float>(valuesAs<float>(positions, "`positions`"), valuesAs<float>(points, "`points`"));
    out["vertex/values"] = indexArray(r.vertex);
    out["distance/values"] = scalarArray(r.distance);
  } else {
    const auto r = nearest::nearestVertices<double>(valuesAs<double>(positions, "`positions`"), valuesAs<double>(points, "`points`"));
    out["vertex/values"] = indexArray(r.vertex);
    out["distance/values"] = scalarArray(r.distance);
  }
  return out;
}

// L-ME11 withinGate: per fiber, 1 when both ends lie within the stated distance (millimetres) of the end surface, else 0; not stated: every fiber
ops::OperationArrays withinGateOf(const ops::OperationArrays& reads, const ops::OperationParameters& parameters) {
  const std::string op = "end_gate";
  const auto& distance = reads.at("distance/values");
  if (distance.size() % 2 != 0) refuse(op, "the ends of a bundle are two a fiber");
  std::vector<std::uint8_t> keep;
  if (!ops::hasParameter(parameters, "max_end_distance_mm")) keep = keepAll(distance.size() / 2);
  else {
    const double gate = ops::numberOf(parameters, "max_end_distance_mm");
    if (!(gate >= 0)) refuse(op, "max_end_distance_mm is a distance in millimetres of at least 0");
    keep = isSingle(distance) ? withinGate<float>(valuesAs<float>(distance, "`distance`"), static_cast<float>(gate * 1e-3)) : withinGate<double>(valuesAs<double>(distance, "`distance`"), gate * 1e-3);
  }
  std::vector<std::int32_t> flags(keep.begin(), keep.end());
  std::int64_t left_out = 0;
  for (const auto f : flags) left_out += f == 0;
  const auto fibers = static_cast<std::int64_t>(flags.size());
  ops::OperationArrays out;
  out["fibers/positions"] = ops::OperationArray::of([&] { std::vector<double> ordinal(flags.size()); for (std::size_t i = 0; i < ordinal.size(); ++i) ordinal[i] = static_cast<double>(i); return ordinal; }(), {fibers});
  out["keep/values"] = indexArray(flags);
  out["answer/n_fibers"] = ops::OperationArray::of(std::vector<double>{static_cast<double>(fibers)}, {1});
  out["answer/n_left_out"] = ops::OperationArray::of(std::vector<double>{static_cast<double>(left_out)}, {1});
  return out;
}

// the pieces of a sphere as the runs of vertices a numbers parameter lists: [first vertex, count] pairs
std::vector<registration::Piece> piecesOf(const ops::OperationParameters& parameters, const std::string& name) {
  const auto& v = ops::numbersOf(parameters, name);
  if (v.empty() || v.size() % 2 != 0) refuse("registration_match", "`" + name + "` is [first vertex, count] for each piece, in order");
  std::vector<registration::Piece> pieces;
  for (std::size_t i = 0; i < v.size(); i += 2) pieces.push_back({static_cast<std::int64_t>(std::llround(v[i])), static_cast<std::int64_t>(std::llround(v[i + 1]))});
  return pieces;
}

// L-M19 registrationMatch: each template vertex's subject vertex through the registered spheres, piece by piece
ops::OperationArrays registrationMatchOf(const ops::OperationArrays& reads, const ops::OperationParameters& parameters) {
  const std::string op = "registration_match";
  const auto &t = reads.at("template_sphere/positions"), &s = reads.at("subject_sphere/positions");
  if (isSingle(t) != isSingle(s)) refuse(op, "the inputs are in different precision (" + t.dtype + " and " + s.dtype + "): convert one explicitly");
  const auto neighbours = static_cast<int>(ops::numberOf(parameters, "neighbours"));
  if (neighbours < 2) refuse(op, "neighbours is a whole number of at least 2");
  const auto tp = piecesOf(parameters, "template_pieces"), sp = piecesOf(parameters, "subject_pieces");
  MatchReport report;
  const auto match = isSingle(t) ? registrationMatch<float>(valuesAs<float>(t, "`template_sphere`"), tp, valuesAs<float>(s, "`subject_sphere`"), sp, neighbours, &report)
                                 : registrationMatch<double>(valuesAs<double>(t, "`template_sphere`"), tp, valuesAs<double>(s, "`subject_sphere`"), sp, neighbours, &report);
  ops::OperationArrays out;
  out["match/values"] = indexArray(match);
  out["answer/empty_columns"] = ops::OperationArray::of(std::vector<double>{static_cast<double>(report.empty_columns)}, {1});
  return out;
}

// L-M19 carryEnds: the subject vertex of each end of a template's fibers, match[end vertex]
ops::OperationArrays carryEndsOf(const ops::OperationArrays& reads, const ops::OperationParameters&) {
  ops::OperationArrays out;
  out["carried/values"] = indexArray(carryEnds(indicesOf(reads.at("end_vertex/values"), "`end_vertex`"), indicesOf(reads.at("match/values"), "`match`")));
  return out;
}

// L-ME11 smoothMemberships: the one-hot memberships of a labelling smoothed over the mesh `hops` times, an operator [vertices x regions]
ops::OperationArrays smoothMembershipsOf(const ops::OperationArrays& reads, const ops::OperationParameters& parameters) {
  const std::string op = "smooth_memberships";
  const auto hops = static_cast<int>(ops::numberOf(parameters, "hops"));
  if (hops < 0) refuse(op, "hops is a whole number of at least 0 (0: no smoothing)");
  const auto label = indicesOf(reads.at("label/values"), "`label`");
  const auto faces = indicesOf(reads.at("surface/faces"), "`faces`");
  std::int64_t regions = 0;
  if (ops::hasParameter(parameters, "regions")) {
    regions = static_cast<std::int64_t>(ops::numberOf(parameters, "regions"));
    if (regions < 1) refuse(op, "regions is the number of regions, a whole number of at least 1");
  } else {
    for (const auto l : label) regions = std::max<std::int64_t>(regions, l + 1);
  }
  const auto vertices = static_cast<std::int64_t>(label.size());
  ops::OperationArrays out;
  try {
    if (isSingle(reads.at("surface/positions")))
      csrOf<float>(smoothMemberships<float>(smoothingStep<float>(faces, vertices), memberships<float>(label, regions), hops), "memberships", out);
    else
      csrOf<double>(smoothMemberships<double>(smoothingStep<double>(faces, vertices), memberships<double>(label, regions), hops), "memberships", out);
  } catch (const std::invalid_argument& e) {
    refuse(op, e.what());
  }
  std::vector<double> ordinal(static_cast<std::size_t>(regions));
  for (std::size_t i = 0; i < ordinal.size(); ++i) ordinal[i] = static_cast<double>(i);
  out["regions/positions"] = ops::OperationArray::of(std::move(ordinal), {regions});
  return out;
}

// L-ME11 partitionCounts: the fiber counts over a partition [regions x regions]
ops::OperationArrays partitionCountsOf(const ops::OperationArrays& reads, const ops::OperationParameters& parameters) {
  const auto ends = indicesOf(reads.at("end_vertex/values"), "`end_vertex`");
  const auto keep = keepOf(reads);
  ops::OperationArrays out;
  if (isSingle(reads.at("memberships/data"))) csrOf<float>(partitionCounts<float>(ends, keep, sparseOf<float>(reads, parameters, "memberships")), "counts", out);
  else csrOf<double>(partitionCounts<double>(ends, keep, sparseOf<double>(reads, parameters, "memberships")), "counts", out);
  return out;
}

// L-ME11 endConnectome: the vertex matrix of fiber counts [vertices x vertices], on the cells of the end surface
ops::OperationArrays endConnectomeOf(const ops::OperationArrays& reads, const ops::OperationParameters& parameters) {
  const auto vertices = static_cast<std::int64_t>(ops::numbersOf(parameters, "surface_cells")[0]);
  if (vertices < 1) refuse("end_connectome", "the end surface has no vertices");
  const auto ends = indicesOf(reads.at("end_vertex/values"), "`end_vertex`");
  const auto keep = keepOf(reads);
  ops::OperationArrays out;
  if (isSingle(reads.at("surface/positions"))) csrOf<float>(endConnectome<float>(ends, keep, vertices), "fiber_counts", out);
  else csrOf<double>(endConnectome<double>(ends, keep, vertices), "fiber_counts", out);
  return out;
}

// L-ME11 connectionWeights: smoothing . counts . smoothing^T over the mesh's hops, the diagonal removed
ops::OperationArrays connectionWeightsOf(const ops::OperationArrays& reads, const ops::OperationParameters& parameters) {
  const auto hops = static_cast<int>(ops::numberOf(parameters, "smooth_hops"));
  if (hops < 0) refuse("connection_weights", "smooth_hops is a whole number of at least 0");
  const auto faces = indicesOf(reads.at("surface/faces"), "`faces`");
  ops::OperationArrays out;
  if (isSingle(reads.at("fiber_counts/data"))) csrOf<float>(connectionWeights<float>(sparseOf<float>(reads, parameters, "fiber_counts"), faces, hops), "connection_weights", out);
  else csrOf<double>(connectionWeights<double>(sparseOf<double>(reads, parameters, "fiber_counts"), faces, hops), "connection_weights", out);
  return out;
}

// L-ME11 pruneBelow: the entries below a fraction of the strongest removed from the pattern
ops::OperationArrays pruneBelowOf(const ops::OperationArrays& reads, const ops::OperationParameters& parameters) {
  const double fraction = ops::numberOf(parameters, "prune_below");
  if (!(fraction >= 0)) refuse("prune_below", "prune_below is a fraction of the strongest weight, at least 0");
  ops::OperationArrays out;
  if (isSingle(reads.at("weights/data"))) csrOf<float>(pruneBelow<float>(sparseOf<float>(reads, parameters, "weights"), static_cast<float>(fraction)), "pruned", out);
  else csrOf<double>(pruneBelow<double>(sparseOf<double>(reads, parameters, "weights"), fraction), "pruned", out);
  return out;
}

// L-ME11 componentsOf and largestComponent: the connected components of the graph of the non-zero weights, and the biggest one's vertices
ops::OperationArrays largestComponentOf(const ops::OperationArrays& reads, const ops::OperationParameters& parameters) {
  const auto label = isSingle(reads.at("weights/data")) ? componentsOf<float>(sparseOf<float>(reads, parameters, "weights")) : componentsOf<double>(sparseOf<double>(reads, parameters, "weights"));
  std::vector<std::int64_t> sizes;
  const auto biggest = largestComponent(label, &sizes);
  std::vector<std::int32_t> in(label.size(), 0);
  for (const auto v : biggest) in[static_cast<std::size_t>(v)] = 1;
  ops::OperationArrays out;
  out["component/values"] = indexArray(label);
  out["largest/values"] = indexArray(in);
  const auto components = static_cast<std::int64_t>(sizes.size());
  out["answer/component_sizes"] = ops::OperationArray::of(std::vector<double>(sizes.begin(), sizes.end()), {components});
  return out;
}

void bindFunction(const char* id, const char* function, std::function<ops::OperationArrays(const ops::OperationArrays&, const ops::OperationParameters&)> call) {
  auto callable = std::make_shared<ops::ArrayCallable>();
  callable->call = std::move(call);
  ops::bindOperationCallable(id, "C++", function, std::move(callable));
}

}  // namespace

void bindAnatomyImplementations() {
  static std::once_flag once;
  std::call_once(once, [] {
    bindFunction("L-ME11", "fiberEnds", fiberEndsOf);
    bindFunction("L-M19", "nearestVertices", nearestVertexOf);
    bindFunction("L-ME11", "withinGate", withinGateOf);
    bindFunction("L-M19", "registrationMatch", registrationMatchOf);
    bindFunction("L-M19", "carryEnds", carryEndsOf);
    bindFunction("L-ME11", "smoothMemberships", smoothMembershipsOf);
    bindFunction("L-ME11", "partitionCounts", partitionCountsOf);
    bindFunction("L-ME11", "endConnectome", endConnectomeOf);
    bindFunction("L-ME11", "connectionWeights", connectionWeightsOf);
    bindFunction("L-ME11", "pruneBelow", pruneBelowOf);
    bindFunction("L-ME11", "largestComponent", largestComponentOf);
  });
}

}  // namespace nxr::geometry
